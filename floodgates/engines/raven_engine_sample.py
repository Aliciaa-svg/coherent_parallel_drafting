# Modified from Floodgates (https://github.com/MisakiTaro0414/floodgates), licensed under the Apache License 2.0.
import os
import torch
import torch.nn.functional as F
from floodgates.engines.raven_engine import RavenEngine


def one_hot_argmax(logits):
    return torch.zeros(logits.shape, dtype=torch.float32, device=logits.device).scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)


def nucleus_tie(p, top_p, K=0):
    sp = p.topk(min(K, p.shape[-1]), -1).values if K else p.sort(-1, descending=True).values
    cs = sp.cumsum(-1)
    m = ((cs - sp) < top_p).sum(-1, keepdim=True)
    t = sp.gather(-1, m - 1)
    q = p * (p >= t)
    return q / q.sum(-1, keepdim=True), ((cs[..., -1] < top_p) if K else None)


def probs_cand(logits, temp, top_p, K):
    if temp == 0:
        return one_hot_argmax(logits), None
    p = (logits.float() / temp).softmax(-1)
    if top_p >= 1.0:
        return p, None
    return nucleus_tie(p, top_p, K)


def sample(p):
    e = -torch.log(torch.rand(p.shape, device=p.device, dtype=torch.float32).clamp_(min=1e-30))
    return (p / e).argmax(-1)


def verify(p, d, q=None, u=None):
    n = d.shape[0]
    pd = p[:n].gather(1, d[:, None])[:, 0]
    qd = torch.ones_like(pd) if q is None else q.gather(1, d[:, None])[:, 0]
    ratio = (pd / qd.clamp(min=1e-20)).clamp(max=1.0)
    if u is None:
        u = torch.rand(n, device=p.device, dtype=torch.float32)
    acc = (u < ratio).long().cumprod(0).sum()
    pa = p.index_select(0, acc[None])[0]
    ia = acc.clamp(max=n - 1)[None]
    qa = torch.zeros_like(pa).scatter_(0, d.index_select(0, ia), 1.0) if q is None else q.index_select(0, ia)[0]
    qa = qa * (acc < n)
    resid = (pa - qa).clamp(min=0); rs = resid.sum()
    dist = torch.where(rs > 0, resid / rs.clamp(min=1e-30), pa)
    return acc, sample(dist[None])[0]


def verify_bv(p, d, q=None, u=None):
    n = d.shape[0]
    pd = p[:n].gather(1, d[:, None])[:, 0]
    if q is None:
        q = torch.zeros_like(p[:n]).scatter_(1, d[:, None], 1.0)
    qd = q.gather(1, d[:, None])[:, 0]
    lr = torch.log(pd.clamp(min=1e-30)) - torch.log(qd.clamp(min=1e-30))
    c = torch.cat([torch.zeros(1, device=p.device, dtype=lr.dtype), lr.cumsum(0)])
    w = torch.exp(c - c.cummax(0).values)
    resid = (w[:n, None] * p[:n] - q).clamp(min=0)
    S = resid.sum(-1)
    h = torch.where(w[1:n] >= 1, torch.ones_like(S[1:]), S[1:] / (S[1:] + 1 - w[1:n]).clamp(min=1e-30))
    h = torch.cat([h, w[n:n + 1]])
    if u is None:
        u = torch.rand(n, device=p.device, dtype=torch.float32)
    idx = torch.arange(1, n + 1, device=p.device)
    acc = torch.where(u <= h, idx, torch.zeros_like(idx)).max()
    resid = torch.where(S[:, None] > 0, resid, p[:n])
    dist = torch.cat([resid, p[n:n + 1]]).index_select(0, acc[None])[0]
    dist = dist / dist.sum().clamp(min=1e-30)
    return acc, sample(dist[None])[0]


class RavenSampleEngine(RavenEngine):
    def __init__(self, m, dr=None, n_rounds=1, temp=1.0, top_p=0.7, q_topp=True, k_cand=None, **kw):
        das = kw.get("das")
        assert das is None or das["mode"] == "wave", "only DAS-Wave and the drafter-seeded window are supported"
        super().__init__(m, dr, n_rounds, **kw)
        assert self.fused, "the sampling engine needs FUSED=1 (logits are taken from RavenEngine._lm)"
        self.temp, self.top_p, self.q_topp = float(temp), float(top_p), bool(q_topp)
        self.q_mode = das.get("q", "argmax") if das is not None else "sample"
        V = m.lm_head.weight.shape[0]; self.vocab = V
        self.off = (0 if dr.shift else 1) if (dr is not None and das is None) else 0
        self.spec = dr is not None or das is not None
        if self.spec and self.q_mode == "sample":
            self.dlogits = torch.zeros(self.nd, V, device=self.dev, dtype=torch.float32)
            self.state.append(self.dlogits)
        self._alloc_frozen(das, V)
        self._tmode = "plain"
        self.k_cand = int(os.environ.get("TOPP_CAND", 4096)) if k_cand is None else int(k_cand)
        self.uncov = torch.zeros(3, dtype=torch.long, device=self.dev)
        self.state.append(self.uncov)

    def _probs(self, logits, top_p, which):
        p, unc = probs_cand(logits, self.temp, top_p, self.k_cand)
        if unc is not None:
            self.uncov[which] += unc.sum()
        return p

    def _lm(self, h):
        out = super()._lm(h)
        self._last_lm = out
        return out

    def _store_draft_logits(self):
        if self.q_mode == "sample":
            self.dlogits.copy_(self._last_lm[self.off:self.off + self.nd])
        elif self.q_mode == "frozen" and getattr(self, "_wave_q", None) is not None:
            self.qbuf.copy_(self._wave_q[self.off:self.off + self.nd])

    def _alloc_frozen(self, das, V):
        if self.q_mode != "frozen":
            return
        assert das is not None and das["mode"] == "wave"
        self.Ebuf = torch.ones(self.k1, V, device=self.dev, dtype=torch.float32)
        self.qbuf = torch.zeros(self.nd, V, device=self.dev, dtype=torch.float32)
        self.state += [self.Ebuf, self.qbuf]

    def _wave_begin(self, k1):
        if self.q_mode == "frozen":
            self.Ebuf.copy_(-torch.log(torch.rand(self.Ebuf.shape, device=self.dev, dtype=torch.float32).clamp_(min=1e-30)))

    def _wave_feedback(self, lg, j):
        if self.q_mode != "frozen":
            return lg.argmax(-1)
        q = self._probs(lg, self.top_p if self.q_topp else 1.0, 2)
        self._wave_q = q
        return (q / self.Ebuf).argmax(-1)

    def _draft_wave(self, Lb):
        super()._draft_wave(Lb); self._store_draft_logits()

    def _target(self, Q, Lb, mode):
        if mode == "spec" and self.q_mode == "sample":
            self._q = self._probs(self.dlogits, self.top_p if self.q_topp else 1.0, 2)
            self.ids[0, 1:Q].copy_(sample(self._q))
        elif mode == "spec" and self.q_mode == "frozen":
            self._q = self.qbuf
        self._tmode = mode
        super()._target(Q, Lb, "spec")

    def _accept(self):
        logits = self._last_lm
        if self._tmode == "plain":
            p = self._probs(logits[:1], self.top_p, 0)
            t = sample(p)
            self.res[:1].fill_(1); self.res[1:2].copy_(t); self.ids[0, :1].copy_(t); self.pos0 += 1
            return
        nd = self.nd; Q = nd + 1
        p = self._probs(logits[:Q], self.top_p, 1)
        d = self.ids[0, 1:Q]
        vf = verify_bv if (self.das or {}).get("verify") == "bv" else verify
        acc, e = vf(p, d, self._q if self.q_mode in ("sample", "frozen") else None)
        out = torch.cat([d, d[:1]]).scatter_(0, acc[None], e[None])
        self.res[:1].copy_(acc[None] + 1); self.res[1:Q + 1].copy_(out)
        e1 = e[None]
        self.ids[0, :1].copy_(e1); self.sid[0, :1].copy_(e1); self.sid_dr[0, :1].copy_(e1)
        self.pos0 += acc + 1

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
        s = m.ln_f(s) if getattr(m, "pre_coda_norm", False) else s
        for li, b in enumerate(m.coda):
            s = b(s, cos, sin, attn_for(("o", li)))
        return int(sample(self._probs(m.lm_head(m.ln_f(s[0, -1:])), self.top_p, 0))[0])
