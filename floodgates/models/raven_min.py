# Modified from Floodgates (https://github.com/MisakiTaro0414/floodgates), licensed under the Apache License 2.0.
import json, math, os
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def llama3_inv_freq(c):
    hd = c["n_embd"] // c["n_heads"]
    base = c.get("rope_theta", c.get("rope_base"))
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    rs = c.get("rope_scaling")
    if not rs or rs.get("rope_type") != "llama3":
        return inv
    factor, lo, hi, old = rs["factor"], rs["low_freq_factor"], rs["high_freq_factor"], rs["original_max_position_embeddings"]
    lo_wl, hi_wl = old / lo, old / hi
    wl = 2 * math.pi / inv
    inv_l = torch.where(wl > lo_wl, inv / factor, inv)
    smooth = (old / wl - lo) / (hi - lo)
    smoothed = (1 - smooth) * inv_l / factor + smooth * inv_l
    medium = ~(wl < hi_wl) & ~(wl > lo_wl)
    return torch.where(medium, smoothed, inv_l)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def rope_interleaved(x, cos, sin):
    xf = x.float().unflatten(-1, (-1, 2))
    c, s_ = cos.float()[:, None], sin.float()[:, None]
    out = torch.stack([xf[..., 0] * c - xf[..., 1] * s_, xf[..., 1] * c + xf[..., 0] * s_], -1).flatten(-2)
    return out.type_as(x)


def rope_half_f32(x, cos, sin):
    return (x * cos[:, None] + rotate_half(x) * sin[:, None]).to(x.dtype)


class Block(nn.Module):
    def __init__(self, c, sandwich=False, interleaved=False, olmo=False):
        super().__init__()
        self.sandwich, self.interleaved, self.olmo = sandwich, interleaved, olmo
        d = c["n_embd"]
        self.H, self.KV = c["n_heads"], c["num_key_value_heads"]
        self.D = d // self.H
        self.norm_1 = RMSNorm(d, c["norm_eps"]); self.norm_2 = RMSNorm(d, c["norm_eps"])
        self.Wqkv = nn.Linear(d, (self.H + 2 * self.KV) * self.D, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc = nn.Linear(d, 2 * c["intermediate_size"], bias=False)
        self.mlp_proj = nn.Linear(c["intermediate_size"], d, bias=False)
        self.qk_bias = nn.Parameter(torch.zeros(2, 1, self.H, self.D)) if c.get("qk_bias") else None
        if sandwich:
            self.norm_3 = RMSNorm(d, c["norm_eps"]); self.norm_4 = RMSNorm(d, c["norm_eps"])
        if olmo:
            self.q_norm = RMSNorm(self.H * self.D, c["norm_eps"]); self.k_norm = RMSNorm(self.KV * self.D, c["norm_eps"])

    def forward_olmo(self, x, cos, sin, attn_fn):
        B, T, d = x.shape
        q, k, v = self.Wqkv(x).split([self.H * self.D, self.KV * self.D, self.KV * self.D], dim=-1)
        q, k = self.q_norm(q), self.k_norm(k)
        q = q.view(B, T, self.H, self.D); k = k.view(B, T, self.KV, self.D); v = v.view(B, T, self.KV, self.D)
        if self.qk_bias is not None:
            qb, kb = self.qk_bias.split(1, dim=0)
            q, k = (q + qb).to(q.dtype), (k + kb).to(q.dtype)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = rope_half_f32(q, cos, sin), rope_half_f32(k, cos, sin)
        a = attn_fn(q, k, v).transpose(1, 2).reshape(B, T, d)
        x = self.norm_1(self.proj(a)) + x
        g, u = self.fc(x).chunk(2, dim=-1)
        return self.norm_2(self.mlp_proj(F.silu(g) * u)) + x

    def forward(self, x, cos, sin, attn_fn):
        if self.olmo:
            return self.forward_olmo(x, cos, sin, attn_fn)
        B, T, d = x.shape
        h = self.norm_1(x)
        q, k, v = self.Wqkv(h).split([self.H * self.D, self.KV * self.D, self.KV * self.D], dim=-1)
        q = q.view(B, T, self.H, self.D); k = k.view(B, T, self.KV, self.D); v = v.view(B, T, self.KV, self.D)
        if self.qk_bias is not None:
            qb, kb = self.qk_bias.split(1, dim=0)
            q, k = (q + qb).to(q.dtype), (k + kb).to(q.dtype)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if self.interleaved:
            q, k = rope_interleaved(q, cos, sin), rope_interleaved(k, cos, sin)
        else:
            q = q * cos[:, None] + rotate_half(q) * sin[:, None]
            k = k * cos[:, None] + rotate_half(k) * sin[:, None]
        a = attn_fn(q, k, v).transpose(1, 2).reshape(B, T, d)
        if self.sandwich:
            x = self.norm_2(self.proj(a) + x)
            g, u = self.fc(self.norm_3(x)).chunk(2, dim=-1)
            return self.norm_4(self.mlp_proj(F.silu(g) * u) + x)
        x = x + self.proj(a)
        g, u = self.fc(self.norm_2(x)).chunk(2, dim=-1)
        return x + self.mlp_proj(F.silu(g) * u)


def _single_file_keys(model_dir):
    f = os.path.join(model_dir, "model.safetensors")
    if not os.path.exists(f):
        return []
    with safe_open(f, "pt") as h:
        return list(h.keys())


class RavenMin(nn.Module):
    def __init__(self, model_dir, device="cuda", dtype=torch.bfloat16):
        super().__init__()
        c = json.load(open(os.path.join(model_dir, "config.json")))
        self.c, self.R = c, int(os.environ.get("RAVEN_R", c["mean_recurrence"]))
        d, V = c["n_embd"], c["padded_vocab_size"]
        idx = os.path.join(model_dir, "model.safetensors.index.json")
        names = json.load(open(idx))["weight_map"] if os.path.exists(idx) else {}
        sandwich = any(".norm_3." in k for k in names)
        self.interleaved = not (c.get("rope_scaling") or {}).get("rope_type") == "llama3" and sandwich
        self.olmo = not sandwich and any(".attn.q_norm." in k for k in (names or _single_file_keys(model_dir)))
        if self.olmo:
            assert c.get("head_dim", d // c["n_heads"]) == d // c["n_heads"], "OLMo layout: head_dim must be n_embd / n_heads"
            assert (c.get("rope_scaling") or {}).get("rope_type") in (None, "default"), "OLMo layout: plain (default) RoPE only"
            Blk = lambda: Block(c, sandwich, self.interleaved, True)
        else:
            Blk = lambda: Block(c, sandwich, self.interleaved)
        self.wte = nn.Embedding(V, d)
        self.prelude = nn.ModuleList([Blk() for _ in range(c["n_layers_in_prelude"])])
        self.adapter = nn.Linear(2 * d, d, bias=c.get("bias", False))
        self.core = nn.ModuleList([Blk() for _ in range(c["n_layers_in_recurrent_block"])])
        self.coda = nn.ModuleList([Blk() for _ in range(c["n_layers_in_coda"])])
        self.ln_f = RMSNorm(d, c["norm_eps"])
        mf = os.path.join(model_dir, "raven_modeling_minimal.py")
        pcn = os.environ.get("RAVEN_PRE_CODA_NORM", "auto")
        self.pre_coda_norm = (os.path.exists(mf) and "return self.transformer.ln_f(x), num_steps_no_grad" in open(mf).read()) if pcn == "auto" else pcn == "1"
        self.lm_head = nn.Linear(d, V, bias=False)
        sd = {}
        files = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.exists(idx) else ["model.safetensors"]
        for f in files:
            sd.update(load_file(os.path.join(model_dir, f)))
        own = {}
        for k, v in sd.items():
            if k == "freqs_cis":
                continue
            k = k.replace("transformer.core_block.", "core.").replace("transformer.", "")
            k = k.replace(".attn.Wqkv.", ".Wqkv.").replace(".attn.proj.", ".proj.").replace(".attn.qk_bias", ".qk_bias")
            k = k.replace(".mlp.fc.", ".fc.").replace(".mlp.proj.", ".mlp_proj.")
            if self.olmo:
                k = k.replace(".attn.q_norm.", ".q_norm.").replace(".attn.k_norm.", ".k_norm.")
            own[k] = v
        if c.get("tie_embeddings") and "lm_head.weight" not in own:
            own["lm_head.weight"] = own["wte.weight"]
        missing, unexpected = self.load_state_dict(own, strict=False)
        assert not missing and not unexpected, (missing, unexpected)
        self.to(device=device, dtype=dtype).eval().requires_grad_(False)
        self.device, self.dtype = device, dtype
        self.inv_freq = llama3_inv_freq(c).to(device)
        self.emb_scale = c["init_values"]["embed_scale"]; self.init_std = c["init_values"]["std"]

    def rope(self, pos):
        f = pos.float()[..., None] * self.inv_freq
        if self.interleaved:
            return f.cos(), f.sin()
        emb = torch.cat([f, f], dim=-1)
        if self.olmo:
            return emb.cos(), emb.sin()
        return emb.cos().to(self.dtype), emb.sin().to(self.dtype)

    def init_state(self, shape, gen=None):
        x = torch.randn(*shape, device=self.device, generator=gen) * self.init_std
        x = x.clamp(-3 * self.init_std, 3 * self.init_std)
        return (x * self.emb_scale).to(self.dtype)

    def init_table(self, n, seed=0):
        tab = getattr(self, "_init_tab", None)
        if tab is None or tab[0] != seed or tab[1].shape[0] < n:
            d = self.c["n_embd"]; n = max(n, 4096)
            rows = [self.init_state((1, d), torch.Generator(device=self.device).manual_seed(seed * 1_000_003 + j))
                    for j in range(n)]
            self._init_tab = (seed, torch.cat(rows, 0))
        return self._init_tab[1]
