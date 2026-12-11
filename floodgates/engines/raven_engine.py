# Modified from Floodgates (https://github.com/MisakiTaro0414/floodgates), licensed under the Apache License 2.0.
import math, os, time
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from floodgates.models.raven_min import rotate_half, rope_interleaved, rope_half_f32


def _rms(x, w, eps: float):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).type_as(x) * w


def prep(res, dn, n_res, n_h, eps: float, sandwich: bool):
    if dn is None:
        x = res
    elif sandwich:
        x = _rms(res + dn, n_res, eps)
    else:
        x = res + dn
    return x, _rms(x, n_h, eps)


def finish(res, dn, n_res, eps: float, sandwich: bool):
    return _rms(res + dn, n_res, eps) if sandwich else res + dn


def rope_write(y, cos, sin, qk_bias, Kb, Vb, pos, H: int, KV: int, D: int, interleaved: bool):
    T = y.shape[0]
    q, k, v = y.split([H * D, KV * D, KV * D], dim=-1)
    q = q.view(1, T, H, D); k = k.view(1, T, KV, D); v = v.view(1, T, KV, D)
    if qk_bias is not None:
        qb, kb = qk_bias.split(1, dim=0)
        q, k = (q + qb).to(q.dtype), (k + kb).to(q.dtype)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if interleaved:
        q, k = rope_interleaved(q, cos, sin), rope_interleaved(k, cos, sin)
    else:
        q = q * cos[:, None] + rotate_half(q) * sin[:, None]
        k = k * cos[:, None] + rotate_half(k) * sin[:, None]
    Kb[:, :, pos] = k
    Vb[:, :, pos] = v
    return q


def silu_mul(gu):
    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u


def post_mid(x, o, n2, n3, eps: float, sandwich: bool):
    if sandwich:
        x1 = _rms(o + x, n2, eps)
        return x1, _rms(x1, n3, eps)
    x1 = x + o
    return x1, _rms(x1, n2, eps)


def add_rms(res, br, w, eps: float):
    return _rms(br, w, eps) + res


def rope_write_olmo(y, cos, sin, qn, kn, qk_bias, Kb, Vb, pos, H: int, KV: int, D: int, eps: float):
    T = y.shape[0]
    q, k, v = y.split([H * D, KV * D, KV * D], dim=-1)
    q, k = _rms(q, qn, eps), _rms(k, kn, eps)
    q = q.view(1, T, H, D); k = k.view(1, T, KV, D); v = v.view(1, T, KV, D)
    if qk_bias is not None:
        qb, kb = qk_bias.split(1, dim=0)
        q, k = (q + qb).to(q.dtype), (k + kb).to(q.dtype)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    q, k = rope_half_f32(q, cos, sin), rope_half_f32(k, cos, sin)
    Kb[:, :, pos] = k
    Vb[:, :, pos] = v
    return q


GEMM_CFG = {(16, 3072, 2048): (64, 256, 4), (16, 2048, 2048): (32, 512, 4), (16, 8192, 2048): (32, 64, 4),
            (16, 2048, 8192): (32, 512, 4), (16, 2048, 4096): (32, 512, 4),
            (16, 15840, 5280): (32, 256, 4), (16, 5280, 5280): (64, 256, 4), (16, 17920, 5280): (64, 256, 4),
            (16, 5280, 17920): (64, 256, 4), (16, 5280, 10560): (64, 256, 4),
            (16, 128256, 2048): (128, 128, 4), (16, 65536, 5280): (128, 256, 4),
            (16, 100352, 2048): (128, 128, 4)}


ATT_CH, ATT_BT = 256, 64


@triton.jit
def _att_split(Q, KC, VC, POS0, OP, MP, LP, sqh, sqt, skh, skt, svh, svt, soph, sops, sopt, smh, sms, sm_scale,
               NQ: tl.constexpr, NQP: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, G: tl.constexpr,
               CH: tl.constexpr, BT: tl.constexpr, FULL: tl.constexpr):
    h = tl.program_id(0)
    s = tl.program_id(1)
    kvh = h // G
    pos0 = tl.load(POS0).to(tl.int32)
    L = pos0 + NQ
    rq = tl.arange(0, NQP)
    rd = tl.arange(0, DP)
    qm = rq < NQ
    dm = rd < D
    q = tl.load(Q + h * sqh + rq[:, None] * sqt + rd[None, :], mask=qm[:, None] & dm[None, :], other=0.0)
    m_i = tl.full([NQP], float("-inf"), tl.float32)
    l_i = tl.zeros([NQP], tl.float32)
    acc = tl.zeros([NQP, DP], tl.float32)
    start = s * CH
    end = tl.minimum(start + CH, L)
    for n0 in range(start, end, BT):
        rn = n0 + tl.arange(0, BT)
        km = rn < end
        k = tl.load(KC + kvh * skh + rn[:, None] * skt + rd[None, :], mask=km[:, None] & dm[None, :], other=0.0)
        v = tl.load(VC + kvh * svh + rn[:, None] * svt + rd[None, :], mask=km[:, None] & dm[None, :], other=0.0)
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        if FULL:
            allowed = km[None, :] & (rq[:, None] < NQP)
        else:
            allowed = km[None, :] & (rn[None, :] <= pos0 + rq[:, None])
        qk = tl.where(allowed, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(qk - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    tl.store(OP + h * soph + s * sops + rq[:, None] * sopt + rd[None, :], acc, mask=qm[:, None] & dm[None, :])
    tl.store(MP + h * smh + s * sms + rq, m_i, mask=qm)
    tl.store(LP + h * smh + s * sms + rq, l_i, mask=qm)


@triton.jit
def _att_combine(OP, MP, LP, O, soph, sops, sopt, smh, sms, sot, NS: tl.constexpr, NSP: tl.constexpr, D: tl.constexpr,
                 DP: tl.constexpr):
    h = tl.program_id(0)
    t = tl.program_id(1)
    rs = tl.arange(0, NSP)
    sm = rs < NS
    m = tl.load(MP + h * smh + rs * sms + t, mask=sm, other=float("-inf"))
    l = tl.load(LP + h * smh + rs * sms + t, mask=sm, other=0.0)
    mx = tl.max(m, 0)
    w = tl.exp(m - mx)
    den = tl.sum(w * l, 0)
    rd = tl.arange(0, DP)
    dm = rd < D
    o = tl.load(OP + h * soph + rs[:, None] * sops + t * sopt + rd[None, :], mask=sm[:, None] & dm[None, :], other=0.0)
    out = tl.sum(o * w[:, None], 0) / den
    tl.store(O + t * sot + h * D + rd, out.to(tl.bfloat16), mask=dm)


class DecodeAttention:
    def __init__(self, H, KV, D, tmax, QM, device):
        self.H, self.KV, self.D, self.G = H, KV, D, H // KV
        self.DP = triton.next_power_of_2(D); self.scale = 1.0 / math.sqrt(D)
        NS = math.ceil(tmax / ATT_CH)
        self.op = torch.empty(H, NS, QM, self.DP, device=device, dtype=torch.float32)
        self.mp = torch.empty(H, NS, QM, device=device, dtype=torch.float32)
        self.lp = torch.empty(H, NS, QM, device=device, dtype=torch.float32)

    def __call__(self, q, kc, vc, pos0, Lb, full):
        H, NQ, D = q.shape[1], q.shape[2], q.shape[3]
        NS = math.ceil(Lb / ATT_CH); NQP = max(16, triton.next_power_of_2(NQ))
        out = torch.empty(NQ, H * D, device=q.device, dtype=q.dtype)
        op, mp, lp = self.op, self.mp, self.lp
        _att_split[(H, NS)](q, kc, vc, pos0, op, mp, lp, q.stride(1), q.stride(2), kc.stride(1), kc.stride(2), vc.stride(1),
                            vc.stride(2), op.stride(0), op.stride(1), op.stride(2), mp.stride(0), mp.stride(1), self.scale,
                            NQ=NQ, NQP=NQP, D=D, DP=self.DP, G=self.G, CH=ATT_CH, BT=ATT_BT, FULL=full,
                            num_warps=4, num_stages=2)
        _att_combine[(H, NQ)](op, mp, lp, out, op.stride(0), op.stride(1), op.stride(2), mp.stride(0), mp.stride(1),
                              out.stride(0), NS=NS, NSP=triton.next_power_of_2(NS), D=D, DP=self.DP, num_warps=4)
        return out


@triton.jit
def _gemm_lora_kernel(H, W, U, Bm, Y, N, K, T, swn, syt, sbn, TP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                      RP: tl.constexpr):
    pid = tl.program_id(0)
    rn = pid * BN + tl.arange(0, BN)
    rt = tl.arange(0, TP)
    rr = tl.arange(0, RP)
    acc = tl.zeros([TP, BN], tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        h = tl.load(H + rt[:, None] * K + rk[None, :], mask=(rt[:, None] < T) & (rk[None, :] < K), other=0.0)
        w = tl.load(W + rn[:, None] * swn + rk[None, :], mask=(rn[:, None] < N) & (rk[None, :] < K), other=0.0)
        acc += tl.dot(h, tl.trans(w))
    u = tl.load(U + rt[:, None] * RP + rr[None, :], mask=rt[:, None] < T, other=0.0)
    b = tl.load(Bm + rn[:, None] * sbn + rr[None, :], mask=rn[:, None] < N, other=0.0)
    delta = tl.dot(u, tl.trans(b), input_precision="ieee")
    out = acc.to(tl.bfloat16).to(tl.float32) + delta.to(tl.bfloat16).to(tl.float32)
    tl.store(Y + rt[:, None] * syt + rn[None, :], out.to(tl.bfloat16), mask=(rt[:, None] < T) & (rn[None, :] < N))


def gemm_lora(h, W, u, B, cfg):
    T, K = h.shape; N = W.shape[0]; R = u.shape[1]
    TP = max(16, triton.next_power_of_2(T))
    BN, BK, nw = cfg or (32, 256, 4)
    y = torch.empty(T, N, device=h.device, dtype=h.dtype)
    _gemm_lora_kernel[(triton.cdiv(N, BN),)](h, W, u, B, y, N, K, T, W.stride(0), y.stride(0), B.stride(0),
                                             TP=TP, BN=BN, BK=BK, RP=R, num_warps=nw)
    return y


class _Graphs:
    def __init__(self):
        self.g, self.pool = {}, None

    def run(self, key, body, use_graphs=True, state=()):
        if not use_graphs:
            return body()
        g = self.g.get(key)
        if g is None:
            snap = [t.clone() for t in state]
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    body()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                body()
            self.pool = g.pool(); self.g[key] = g
            for t, v in zip(state, snap):
                t.copy_(v)
        g.replay()


class RavenEngine:
    def _pre(self, s):
        if not self.pre_coda_norm: return s
        return self.c_rms(s, self.m.ln_f.weight, self.eps) if hasattr(self, "c_rms") else self.m.ln_f(s)

    def __init__(self, m, dr=None, n_rounds=1, tmax=4096, bucket=256, graphs=True, fused=None, attn=None, gemm=None, das=None):
        self.m, self.dr, self.n, self.das = m, dr, n_rounds, das
        c = m.c; dev, dt = m.device, m.dtype
        self.dev, self.tmax, self.bucket, self.use_graphs = dev, tmax, bucket, graphs
        self.H, self.KV = c["n_heads"], c["num_key_value_heads"]; self.D = c["n_embd"] // self.H; self.G = self.H // self.KV
        self.d, self.eps = c["n_embd"], c["norm_eps"]
        self.pre_coda_norm = bool(getattr(m, "pre_coda_norm", False))
        self.fused = (os.environ.get("FUSED", "1") == "1") if fused is None else fused
        self.attn_kind = attn or os.environ.get("ATTN", "triton")
        self.gemm_kind = gemm or os.environ.get("GEMM", "triton")
        self.lm_triton = os.environ.get("LMHEAD", "triton") == "triton" and self.gemm_kind == "triton"
        self.sandwich, self.interleaved = m.core[0].sandwich, m.core[0].interleaved
        self.olmo = bool(getattr(m.core[0], "olmo", False))
        assert m.adapter.bias is None
        self.keys_p = [("p", i) for i in range(len(m.prelude))]
        self.keys_c = [[("c", it, i) for i in range(len(m.core))] for it in range(m.R)]
        self.keys_o = [("o", i) for i in range(len(m.coda))]
        self.keys = self.keys_p + [k for ks in self.keys_c for k in ks] + self.keys_o
        self.K = {k: torch.zeros(1, self.KV, tmax, self.D, device=dev, dtype=dt) for k in self.keys}
        self.V = {k: torch.zeros(1, self.KV, tmax, self.D, device=dev, dtype=dt) for k in self.keys}
        self.ctx_iter = -1
        self.nd_dr = (dr.k + (1 if dr.shift else 0)) if dr is not None else 0
        self.k1_dr = (dr.k + 1) if dr is not None else 1
        if das is not None:
            self.nd = das["gamma"]; self.k1 = das["gamma"] + 1 if das["mode"] == "wave" else 1
        else:
            self.nd, self.k1 = self.nd_dr, self.k1_dr
        QM = self.nd + 1
        self.ids = torch.zeros(1, QM, dtype=torch.long, device=dev)
        self.pos0 = torch.zeros(1, dtype=torch.long, device=dev)
        self.pred = torch.zeros(QM, dtype=torch.long, device=dev)
        self.res = torch.zeros(1 + QM, dtype=torch.long, device=dev)
        self.hres = torch.zeros(1 + QM, dtype=torch.long).pin_memory()
        self.ev = torch.cuda.Event()
        self.state = [self.pos0, self.ids, self.pred, self.res]
        if dr is not None or das is not None:
            self.sid = torch.zeros(1, self.k1, dtype=torch.long, device=dev)
            self.is_clean = torch.zeros(1, self.k1, dtype=torch.bool, device=dev); self.is_clean[0, 0] = True
            self.state.append(self.sid)
            self.sid_dr = torch.zeros(1, self.k1_dr, dtype=torch.long, device=dev)
            self.is_clean_dr = torch.zeros(1, self.k1_dr, dtype=torch.bool, device=dev); self.is_clean_dr[0, 0] = True
            self.state.append(self.sid_dr)
        self.dr_state = None
        if das is not None and das.get("init") == "drafter" and das.get("carry"):
            self.dr_state = torch.zeros(self.k1_dr, c["n_embd"], device=dev, dtype=dt)
            self.state.append(self.dr_state)
        m.init_table(tmax)
        self.G_ = _Graphs()
        self.att = DecodeAttention(self.H, self.KV, self.D, tmax, max(QM, self.k1, self.k1_dr), dev) if self.attn_kind == "triton" else None
        if self.fused:
            import torch._inductor.config as icfg
            icfg.emulate_precision_casts = True
            self.c_prep = torch.compile(prep, dynamic=False)
            self.c_finish = torch.compile(finish, dynamic=False)
            self.c_rope = torch.compile(rope_write, dynamic=False)
            self.c_mid = torch.compile(post_mid, dynamic=False)
            self.c_rms = torch.compile(_rms, dynamic=False)
            self.c_silu = torch.compile(silu_mul, dynamic=False)
            if self.olmo:
                self.c_add_rms = torch.compile(add_rms, dynamic=False)
                self.c_rope_olmo = torch.compile(rope_write_olmo, dynamic=False)
            if self.gemm_kind == "triton":
                from floodgates.engines import fused_gemm
                self.fg = fused_gemm

    def _mm(self, h, W, silu=False):
        if self.gemm_kind == "triton":
            T, K = h.shape; N = W.shape[0] // 2 if silu else W.shape[0]
            cfg = GEMM_CFG.get((max(16, 1 << (T - 1).bit_length()), N, K))
            return self.fg.gemm(h, W, silu, cfg)
        y = F.linear(h, W)
        if silu:
            g, u = y.chunk(2, dim=-1)
            return F.silu(g) * u
        return y

    def _lm(self, h):
        return self._mm(h, self.m.lm_head.weight) if self.lm_triton else self.m.lm_head(h)

    @staticmethod
    def _lora(x, l):
        return (x.float() @ l.A.t() @ l.B.t()).to(x.dtype)

    def _mm_lora(self, h, W, l):
        if self.gemm_kind != "triton" or (l.A.shape[0] & (l.A.shape[0] - 1)):
            return self._mm(h, W) + self._lora(h, l)
        T, K = h.shape
        u = (h.float() @ l.A.t()).contiguous()
        return gemm_lora(h, W, u, l.B, GEMM_CFG.get((max(16, 1 << (T - 1).bit_length()), W.shape[0], K)))

    def _attend(self, q, Kb, Vb, Lb, mask, full, base=None):
        if self.att is not None:
            return self.att(q, Kb, Vb, self.pos0 if base is None else base, Lb, full)
        o = F.scaled_dot_product_attention(q, Kb[:, :, :Lb], Vb[:, :, :Lb], attn_mask=mask, enable_gqa=True)
        return o.transpose(1, 2).reshape(o.shape[2], self.d)

    def _stack(self, blocks, keys, x, dn, cos, sin, pos, Lb, mask, lora=None, full=False, base=None):
        if self.olmo:
            return self._stack_olmo(blocks, keys, x, dn, cos, sin, pos, Lb, mask, lora, full, base)
        sw = self.sandwich; n4 = None
        for i, (b, key) in enumerate(zip(blocks, keys)):
            lo = lora[i] if lora is not None else None
            Kb, Vb = self.K[key], self.V[key]
            x, h = self.c_prep(x, dn, n4, b.norm_1.weight, self.eps, sw)
            y = self._mm(h, b.Wqkv.weight) if lo is None else self._mm_lora(h, b.Wqkv.weight, lo["Wqkv"])
            q = self.c_rope(y, cos, sin, b.qk_bias, Kb, Vb, pos, b.H, b.KV, b.D, b.interleaved)
            a = self._attend(q, Kb, Vb, Lb, mask, full, base)
            o = self._mm(a, b.proj.weight) if lo is None else self._mm_lora(a, b.proj.weight, lo["proj"])
            x, h2 = self.c_mid(x, o, b.norm_2.weight, b.norm_3.weight if sw else None, self.eps, sw)
            if lo is None:
                mm = self._mm(h2, b.fc.weight, silu=True)
                dn = self._mm(mm, b.mlp_proj.weight)
            else:
                mm = self.c_silu(self._mm_lora(h2, b.fc.weight, lo["fc"]))
                dn = self._mm_lora(mm, b.mlp_proj.weight, lo["mlp_proj"])
            n4 = b.norm_4.weight if sw else None
        return x, dn

    def _fin(self, blocks, x, dn):
        if self.olmo:
            return self.c_add_rms(x, dn, blocks[-1].norm_2.weight, self.eps)
        return self.c_finish(x, dn, blocks[-1].norm_4.weight if self.sandwich else None, self.eps, self.sandwich)

    def _stack_olmo(self, blocks, keys, x, dn, cos, sin, pos, Lb, mask, lora=None, full=False, base=None):
        n2 = None
        x = x.contiguous()
        for i, (b, key) in enumerate(zip(blocks, keys)):
            lo = lora[i] if lora is not None else None
            Kb, Vb = self.K[key], self.V[key]
            if dn is not None:
                x = self.c_add_rms(x, dn, n2, self.eps)
            y = self._mm(x, b.Wqkv.weight) if lo is None else self._mm_lora(x, b.Wqkv.weight, lo["Wqkv"])
            q = self.c_rope_olmo(y, cos, sin, b.q_norm.weight, b.k_norm.weight, b.qk_bias, Kb, Vb, pos, b.H, b.KV, b.D, self.eps)
            assert q.stride(3) == 1
            a = self._attend(q, Kb, Vb, Lb, mask, full, base)
            o = self._mm(a, b.proj.weight) if lo is None else self._mm_lora(a, b.proj.weight, lo["proj"])
            x = self.c_add_rms(x, o, b.norm_1.weight, self.eps)
            if lo is None:
                dn = self._mm(self._mm(x, b.fc.weight, silu=True), b.mlp_proj.weight)
            else:
                dn = self._mm_lora(self.c_silu(self._mm_lora(x, b.fc.weight, lo["fc"])), b.mlp_proj.weight, lo["mlp_proj"])
            n2 = b.norm_2.weight
        return x, dn

    def _mask(self, Q, Lb, allowed_fn):
        if self.att is not None:
            return None
        j = torch.arange(Lb, device=self.dev)[None, :]; t = torch.arange(Q, device=self.dev)[:, None]
        return allowed_fn(j, t)[None, None]

    def _target(self, Q, Lb, mode):
        m = self.m
        pos = self.pos0 + torch.arange(Q, device=self.dev)
        cos, sin = m.rope(pos[None])
        mask = self._mask(Q, Lb, lambda j, t: j <= self.pos0 + t)
        e = m.wte(self.ids[0, :Q]) * m.emb_scale
        e = self._fin(m.prelude, *self._stack(m.prelude, self.keys_p, e, None, cos, sin, pos, Lb, mask))
        s = m.init_table(self.tmax)[pos]
        for it in range(m.R):
            s = self._mm(torch.cat([s, e], -1), m.adapter.weight)
            s = self._fin(m.core, *self._stack(m.core, self.keys_c[it], s, None, cos, sin, pos, Lb, mask))
        s = self._fin(m.coda, *self._stack(m.coda, self.keys_o, self._pre(s), None, cos, sin, pos, Lb, mask))
        logits = self._lm(self.c_rms(s, m.ln_f.weight, self.eps))
        self.pred[:Q] = logits.argmax(-1)
        if mode == "plain":
            p = self.pred[:1]
            self.res[:1].fill_(1); self.res[1:2].copy_(p); self.ids[0, :1].copy_(p); self.pos0 += 1
        else:
            self._accept()

    def _accept(self):
        nd = self.nd; Q = nd + 1
        P = self.pred[:Q]
        acc = (self.ids[0, 1:Q] == P[:nd]).long().cumprod(0).sum()
        y = P.gather(0, acc[None])
        self.res[:1].copy_(acc[None] + 1); self.res[1:Q + 1].copy_(P)
        self.ids[0, :1].copy_(y); self.sid[0, :1].copy_(y); self.sid_dr[0, :1].copy_(y)
        self.pos0 += acc + 1

    def _draft(self, Lb):
        dr, m, k1 = self.dr, self.m, self.k1_dr
        pos = self.pos0 + torch.arange(k1, device=self.dev)
        cos, sin = m.rope(pos[None])
        mask = (self._mask(k1, Lb, lambda j, t: j <= self.pos0 + t) if getattr(dr, "causal", False)
                else self._mask(k1, Lb, lambda j, t: j < self.pos0 + k1))
        e_in = dr.slot_inputs(self.sid_dr, self.is_clean_dr)[0]
        s0 = m.init_table(self.tmax)[pos]
        nP, nC = dr.nP, dr.nC
        state = None
        fb = getattr(dr, "feedback", False)
        for r_ in range(self.n):
            if fb and r_ > 0:
                pred = logits.argmax(-1)
                toks = torch.cat([self.sid_dr[0, :1], pred[:k1 - 1]]) if dr.shift else torch.cat([self.sid_dr[0, :1], pred[1:]])
                e_in = m.wte(toks) * m.emb_scale
                e_in = torch.cat([e_in[:1], e_in[1:] + dr.draft_emb.to(e_in.dtype)])
            x = self._fin(m.prelude, *self._stack(m.prelude, self.keys_p, e_in, None, cos, sin, pos, Lb, mask, dr.lora[:nP], True))
            if state is not None:
                x = x + dr.state_proj(m.ln_f(state).float()).to(x.dtype)
            s = state if (getattr(dr, "carry", False) and state is not None) else s0
            for _ in range(getattr(dr, "iters", 1)):
                ae = torch.cat([s, x], -1)
                s = self._mm(ae, m.adapter.weight) + dr.lora_adapter(ae)
                s = self._fin(m.core, *self._stack(m.core, self.keys_c[self.ctx_iter], s, None, cos, sin, pos, Lb, mask, dr.lora[nP:nP + nC], True))
            h = self._fin(m.coda, *self._stack(m.coda, self.keys_o, self._pre(s), None, cos, sin, pos, Lb, mask, dr.lora[nP + nC:], True))
            logits = self._lm(self.c_rms(h, m.ln_f.weight, self.eps)).float()
            state = s
        d = logits[(0 if dr.shift else 1):].argmax(-1)
        self.ids[0, 1:1 + self.nd_dr].copy_(d); self.ids[0, :1].copy_(self.sid_dr[0, :1])
        if self.dr_state is not None:
            self.dr_state.copy_(state)

    def _wave_begin(self, k1):
        pass

    def _wave_feedback(self, lg, j):
        return lg.argmax(-1)

    def _draft_wave(self, Lb):
        m, k1, J, kc = self.m, self.k1, self.das["J"], self.das["k"]
        pos = self.pos0 + torch.arange(k1, device=self.dev)
        cos, sin = m.rope(pos[None])
        mask = self._mask(k1, Lb, lambda j, t: j <= self.pos0 + t)
        s_init = m.init_table(self.tmax)[pos]
        if self.das.get("init") == "drafter":
            self._draft(Lb)
            nd = self.nd_dr
            tok = torch.cat([self.ids[0, :1 + nd], self.ids[0, nd:1 + nd].expand(k1 - 1 - nd)]) if k1 - 1 > nd else self.ids[0, :k1]
            state = s_init
            if self.dr_state is not None:
                n_ = min(k1, self.k1_dr)
                state = torch.cat([self.dr_state[:n_], s_init[n_:]]) if n_ < k1 else self.dr_state[:k1]
        else:
            tok = self.sid[0, :1].expand(k1).clone(); state = s_init
        grow = self.das.get("init") != "drafter"
        act = (torch.arange(k1, device=self.dev) - 1) if grow else torch.zeros(k1, dtype=torch.long, device=self.dev)
        self._wave_begin(k1)
        for j in range(J):
            e = m.wte(tok) * m.emb_scale
            e = self._fin(m.prelude, *self._stack(m.prelude, self.keys_p, e, None, cos, sin, pos, Lb, mask))
            s = torch.where((act <= j)[:, None], state, s_init)
            for _ in range(kc):
                s = self._mm(torch.cat([s, e], -1), m.adapter.weight)
                s = self._fin(m.core, *self._stack(m.core, self.keys_c[-1], s, None, cos, sin, pos, Lb, mask))
            state = s
            h = self._fin(m.coda, *self._stack(m.coda, self.keys_o, self._pre(s), None, cos, sin, pos, Lb, mask))
            hn = self.c_rms(h, m.ln_f.weight, self.eps)
            lg = self._lm(hn)
            z = self._wave_feedback(lg, j)
            tok = torch.cat([tok[:1], z[:-1]])
        self.ids[0, 1:1 + self.nd].copy_(tok[1:1 + self.nd]); self.ids[0, :1].copy_(self.sid[0, :1])

    def _run(self, kind, need_len):
        Lb = min(self.tmax, self.bucket * math.ceil(need_len / self.bucket))
        if kind == "plain":
            body = lambda: self._target(1, Lb, "plain")
        elif kind == "spec":
            body = lambda: self._target(self.nd + 1, Lb, "spec")
        else:
            body = lambda: self._draft_wave(Lb)
        self.G_.run((kind, Lb), body, self.use_graphs, self.state)

    def warmup(self, max_len):
        for Lb in range(self.bucket, min(self.tmax, self.bucket * math.ceil(max_len / self.bucket)) + 1, self.bucket):
            self.pos0.fill_(Lb // 2)
            self._run("plain", Lb)
            if self.dr is not None or self.das is not None:
                self._run("draft", Lb); self._run("spec", Lb)
        torch.cuda.synchronize()

    def _result(self):
        self.hres.copy_(self.res, non_blocking=True); self.ev.record(); self.ev.synchronize()
        r = self.hres.tolist()
        return r[0], r[1:1 + r[0]]

    @torch.no_grad()
    def prefill(self, prompt):
        m = self.m; P = len(prompt)
        assert P + 1 < self.tmax
        ids = torch.tensor([prompt], device=self.dev)
        pos = torch.arange(P, device=self.dev)[None]
        cos, sin = m.rope(pos)

        def attn_for(key):
            def attn(q, k, v):
                self.K[key][:, :, :P] = k; self.V[key][:, :, :P] = v
                return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            return attn
        e = m.wte(ids) * m.emb_scale
        for li, b in enumerate(m.prelude):
            e = b(e, cos, sin, attn_for(("p", li)))
        s = m.init_table(self.tmax)[pos[0]][None]
        for it in range(m.R):
            s = m.adapter(torch.cat([s, e], -1))
            for li, b in enumerate(m.core):
                s = b(s, cos, sin, attn_for(("c", it, li)))
        s = m.ln_f(s) if self.pre_coda_norm else s
        for li, b in enumerate(m.coda):
            s = b(s, cos, sin, attn_for(("o", li)))
        return int(m.lm_head(m.ln_f(s[0, -1:])).argmax(-1))

    @torch.no_grad()
    def generate_plain(self, prompt, max_new, stop=lambda out: False):
        y = self.prefill(prompt); out = [y]; cur = len(prompt)
        self.ids[0, 0] = y; self.pos0.fill_(cur)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        while len(out) < max_new and not stop(out):
            self._run("plain", cur + 1)
            n, new = self._result(); out += new; cur += n
        torch.cuda.synchronize()
        return out, time.perf_counter() - t0

    @torch.no_grad()
    def generate_spec(self, prompt, max_new, stop=lambda out: False):
        y = self.prefill(prompt); out = [y]; cur = len(prompt); taus = []
        self.ids[0, 0] = y; self.sid[0, 0] = y; self.sid_dr[0, 0] = y; self.pos0.fill_(cur)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        while len(out) < max_new and not stop(out):
            need = cur + self.nd + 1
            self._run("draft", need); self._run("spec", need)
            n, new = self._result(); out += new; taus.append(n); cur += n
        torch.cuda.synchronize()
        return out, taus, time.perf_counter() - t0
