# Modified from Floodgates (https://github.com/MisakiTaro0414/floodgates), licensed under the Apache License 2.0.
import math
import torch
import torch.nn as nn
from floodgates.models.raven_min import RavenMin

LORA_TARGETS = ("Wqkv", "proj", "fc", "mlp_proj")


class LoRA(nn.Module):
    def __init__(self, din, dout, r):
        super().__init__()
        self.A = nn.Parameter(torch.randn(r, din) / math.sqrt(din))
        self.B = nn.Parameter(torch.zeros(dout, r))

    def forward(self, x):
        return (x.float() @ self.A.t() @ self.B.t()).to(x.dtype)


class RavenSelfDrafter(nn.Module):
    def __init__(self, m: RavenMin, k=8, rank=32, shift=False, feedback=False, iters=1, carry=False, causal=False):
        super().__init__()
        self.causal = causal
        self.carry = carry
        self.iters = iters
        self.shift = shift
        self.feedback = feedback
        self.m, self.k = m, k
        c = m.c
        d, f, V = c["n_embd"], c["intermediate_size"], c["padded_vocab_size"]
        H, KV = c["n_heads"], c["num_key_value_heads"]; D = d // H
        self.d, self.V = d, V
        self.nP, self.nC, self.nO = len(m.prelude), len(m.core), len(m.coda)
        dims = {"Wqkv": (d, (H + 2 * KV) * D), "proj": (d, d), "fc": (d, 2 * f), "mlp_proj": (f, d)}
        self.lora = nn.ModuleList([nn.ModuleDict({n: LoRA(*dims[n], rank) for n in LORA_TARGETS})
                                   for _ in range(self.nP + self.nC + self.nO)])
        self.lora_adapter = LoRA(2 * d, d, rank)
        self.mask_emb = nn.Parameter(torch.zeros(d))
        self.state_proj = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.state_proj.weight)
        self.draft_emb = nn.Parameter(torch.zeros(d))
        self.to(m.device)

    def slot_inputs(self, sid, is_clean):
        clean = self.m.wte(sid) * self.m.emb_scale
        return torch.where(is_clean[..., None], clean, self.mask_emb.to(clean.dtype).expand_as(clean))
