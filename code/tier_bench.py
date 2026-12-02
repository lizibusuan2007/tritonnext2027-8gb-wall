#!/usr/bin/env python3
"""
同一套 kernel 在两个 CUDA 档位上跑一遍，看性能差多少。

固定三个代表配置（带宽型 / 计算型 / 注意力），
每个都用 do_bench + L2 冲刷，预热到稳定时钟后再测。
"""

import json
import sys
import time
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.testing import do_bench


@triton.jit
def _add_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(x_ptr + offs, mask=mask)
    b = tl.load(y_ptr + offs, mask=mask)
    tl.store(o_ptr + offs, a + b, mask=mask)


@triton.jit
def _mm(a_ptr, b_ptr, c_ptr, M, N, K,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptr + rm[:, None] * K + (rk[None, :] + k))
        b = tl.load(b_ptr + (rk[:, None] + k) * N + rn[None, :])
        acc += tl.dot(a, b)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc)


@triton.jit
def _attn(q_ptr, k_ptr, v_ptr, o_ptr, seq,
          D: tl.constexpr, SCALE: tl.constexpr,
          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    start_m = tl.program_id(0)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + offs_m[:, None] * D + offs_d[None, :])
    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    for start_n in range(0, seq, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(k_ptr + offs_n[None, :] * D + offs_d[:, None])
        qk = tl.dot(q, k) * SCALE
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(v_ptr + offs_n[:, None] * D + offs_d[None, :])
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new
    tl.store(o_ptr + offs_m[:, None] * D + offs_d[None, :], acc / l_i[:, None])


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "unlabeled"
    print(f"tier: {label}  torch {torch.__version__} cuda {torch.version.cuda} "
          f"triton {triton.__version__}")

    # 预热到稳定时钟：反复跑一个中等 kernel
    warm = torch.randn(1 << 24, device="cuda")
    warm_o = torch.empty_like(warm)
    for _ in range(30):
        _add_kernel[(triton.cdiv(1 << 24, 4096),)](warm, warm, warm_o, 1 << 24,
                                                   BLOCK=4096, num_warps=8)
    torch.cuda.synchronize()

    out = []

    # 带宽型
    n = 1 << 26
    x = torch.randn(n, device="cuda"); y = torch.randn(n, device="cuda")
    o = torch.empty_like(x)
    grid = (triton.cdiv(n, 4096),)
    ms = do_bench(lambda: _add_kernel[grid](x, y, o, n, BLOCK=4096, num_warps=8),
                  warmup=25, rep=100, return_mode="median")
    gbs = 3 * n * 4 / 1e9 / (ms / 1e3)
    out.append({"case": "vec_add", "n": n, "ms": round(ms, 4), "gbs": round(gbs, 1)})
    print(f"  vec_add 2^26      {ms:7.3f} ms  {gbs:6.1f} GB/s")
    del x, y, o
    torch.cuda.empty_cache()

    # 计算型
    M = 4096
    a = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, M, device="cuda", dtype=torch.float32)
    g2 = (M // 128, M // 128)
    ms = do_bench(lambda: _mm[g2](a, b, c, M, M, M, BLOCK_M=128, BLOCK_N=128,
                                  BLOCK_K=64, num_stages=3, num_warps=8),
                  warmup=25, rep=100, return_mode="median")
    tf = 2 * M**3 / 1e12 / (ms / 1e3)
    out.append({"case": "matmul4096", "ms": round(ms, 3), "tflops": round(tf, 2)})
    print(f"  matmul 4096^3     {ms:7.3f} ms  {tf:6.1f} TFLOPS")
    del a, b, c
    torch.cuda.empty_cache()

    # attention
    seq, D = 2048, 64
    q = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
    oa = torch.empty(seq, D, device="cuda", dtype=torch.bfloat16)
    ms = do_bench(lambda: _attn[(seq // 64,)](q, k, v, oa, seq, D=D,
                                              SCALE=1.0 / (D ** 0.5),
                                              BLOCK_M=64, BLOCK_N=64,
                                              num_warps=4, num_stages=4),
                  warmup=25, rep=100, return_mode="median")
    tf = 4 * seq * seq * D / 1e12 / (ms / 1e3)
    out.append({"case": "attn2048", "ms": round(ms, 4), "tflops": round(tf, 2)})
    print(f"  attention seq2048 {ms:7.3f} ms  {tf:6.1f} TFLOPS")

    p = Path("data/tier_bench.jsonl")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        for r in out:
            r.update({"label": label, "torch": torch.__version__,
                      "cuda_build": torch.version.cuda, "triton": triton.__version__,
                      "ts": time.strftime("%H:%M:%S")})
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"→ {p.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
