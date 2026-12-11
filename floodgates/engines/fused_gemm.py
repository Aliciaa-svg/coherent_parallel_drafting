# Modified from Floodgates (https://github.com/MisakiTaro0414/floodgates), licensed under the Apache License 2.0.
import torch
import triton
import triton.language as tl


@triton.jit
def _gemm_kernel(H, W, W2, Y, N, K, T, swn, syt,
                 TP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SILU: tl.constexpr):
    pid = tl.program_id(0)
    rn = pid * BN + tl.arange(0, BN)
    rt = tl.arange(0, TP)
    acc = tl.zeros([TP, BN], tl.float32)
    acc2 = tl.zeros([TP, BN], tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        h = tl.load(H + rt[:, None] * K + rk[None, :], mask=(rt[:, None] < T) & (rk[None, :] < K), other=0.0)
        w = tl.load(W + rn[:, None] * swn + rk[None, :], mask=(rn[:, None] < N) & (rk[None, :] < K), other=0.0)
        acc += tl.dot(h, tl.trans(w))
        if SILU:
            w2 = tl.load(W2 + rn[:, None] * swn + rk[None, :], mask=(rn[:, None] < N) & (rk[None, :] < K), other=0.0)
            acc2 += tl.dot(h, tl.trans(w2))
    if SILU:
        g = acc.to(tl.bfloat16).to(tl.float32)
        u = acc2.to(tl.bfloat16).to(tl.float32)
        s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
        out = (s * u).to(tl.bfloat16)
    else:
        out = acc.to(tl.bfloat16)
    tl.store(Y + rt[:, None] * syt + rn[None, :], out, mask=(rt[:, None] < T) & (rn[None, :] < N))


CFG_A100 = {(16, 6144, 2048): (32, 128, 4), (16, 2048, 2048): (32, 512, 4), (16, 5632, 2048): (64, 128, 4), (16, 2048, 5632): (32, 512, 4),
            (64, 6144, 2048): (64, 256, 4), (64, 2048, 2048): (32, 256, 4), (64, 5632, 2048): (64, 128, 4), (64, 2048, 5632): (32, 256, 4)}
CFG_H100 = {(16, 6144, 2048): (64, 256, 4), (16, 2048, 2048): (16, 512, 4), (16, 5632, 2048): (64, 128, 4), (16, 2048, 5632): (16, 512, 4),
            (64, 6144, 2048): (64, 256, 4), (64, 2048, 2048): (16, 256, 4), (64, 5632, 2048): (32, 128, 4), (64, 2048, 5632): (16, 256, 4)}
CFG = CFG_H100 if "H100" in torch.cuda.get_device_name() else CFG_A100


def gemm(h, W, silu=False, cfg=None):
    T, K = h.shape
    N = W.shape[0] // 2 if silu else W.shape[0]
    TP = max(16, triton.next_power_of_2(T))
    BN, BK, nw = cfg or CFG.get((TP, N, K), (32, 256, 4))
    y = torch.empty(T, N, device=h.device, dtype=h.dtype)
    _gemm_kernel[(triton.cdiv(N, BN),)](h, W, W[N:] if silu else W, y, N, K, T, W.stride(0), y.stride(0),
                                        TP=TP, BN=BN, BK=BK, SILU=silu, num_warps=nw)
    return y
