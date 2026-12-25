#!/usr/bin/env python3
"""
可行区验证：公式预测的 smem 是否等于 Triton 实际分配的 smem？

之前的 42/42 只覆盖「被拒绝」的配置——那里 Triton 会把 required 打印在报错里。
但一个系统性高估 30% 的公式，也能让 297 个可行配置全部分类正确。
所以必须在可行区直接比较：
    公式预测值  vs  CompiledKernel.metadata.shared（编译器实际分配）

若逐字节相等，"byte-exact model" 才真正成立；若有系统偏差，
标题里的 Feasibility Model 就必须降级为 rejection predictor。
"""

import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

MIB = 1024**2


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


def clear_cache(kernel_fn):
    """清掉编译缓存，保证接下来只会有当前配置一个产物"""
    caches = getattr(kernel_fn, "device_caches", None)
    if caches is not None:
        try:
            caches.clear()
        except Exception:
            pass


def find_shared(kernel_fn):
    """从编译缓存里取该配置实际分配的 shared bytes（调用前须清缓存）"""
    caches = getattr(kernel_fn, "device_caches", None)
    if not caches:
        return None
    for entry in caches.values():
        d = entry[0] if isinstance(entry, tuple) else entry
        if isinstance(d, dict):
            for compiled in d.values():
                md = getattr(compiled, "metadata", None)
                if md is not None:
                    s = getattr(md, "shared", None)
                    if s is None and isinstance(md, dict):
                        s = md.get("shared")
                    if s is not None:
                        return int(s)
    return None


def main():
    if not torch.cuda.is_available():
        print("CUDA 不可用")
        return 1

    p = torch.cuda.get_device_properties(0)
    print(f"device: {p.name}  cap={torch.cuda.get_device_capability()}  "
          f"triton {triton.__version__}")
    print()

    M = 2048
    a = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, M, device="cuda", dtype=torch.float32)

    rows = []
    print("=== GEMM：可行配置的预测 vs 实际分配 ===")
    print(f"{'config':<22}{'predicted':>10}{'actual':>10}{'diff':>8}")
    for BM in (64, 128, 256):
        for BN in (64, 128):
            for BK in (32, 64):
                for s in (2, 3, 4):
                    for w in (4, 8):
                        if M % BM or M % BN or M % BK:
                            continue
                        pred = (BM * BK + BK * BN) * 2 * (s - 1)
                        if pred > 101376:      # 已知会被拒，跳过
                            continue
                        grid = (M // BM, M // BN)
                        clear_cache(_mm)
                        try:
                            _mm[grid](a, b, c, M, M, M, BLOCK_M=BM, BLOCK_N=BN,
                                      BLOCK_K=BK, num_stages=s, num_warps=w)
                            torch.cuda.synchronize()
                        except Exception as e:  # noqa: BLE001
                            print(f"{BM}x{BN}x{BK}_s{s}_w{w:<6} 运行失败: {type(e).__name__}")
                            continue
                        actual = find_shared(_mm)
                        if actual is None:
                            print(f"{BM}x{BN}x{BK}_s{s}_w{w:<6} 读不到 metadata.shared")
                            continue
                        diff = pred - actual
                        cfg = f"{BM}x{BN}x{BK}_s{s}_w{w}"
                        rows.append({"kernel": "gemm", "config": cfg,
                                     "predicted": pred, "actual": actual, "diff": diff})
                        mark = "" if diff == 0 else "  <-- 不等"
                        print(f"{cfg:<22}{pred:>10}{actual:>10}{diff:>8}{mark}")
    del a, b, c
    torch.cuda.empty_cache()

    # ---- attention ----
    seq, D = 1024, 64
    q = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
    o = torch.empty(seq, D, device="cuda", dtype=torch.bfloat16)
    print()
    print("=== Attention（seq=1024, D=64）：预测 vs 实际 ===")
    for BM in (32, 64):
        for BN in (32, 64):
            for w in (4, 8):
                for s in (2, 4):
                    pred = BM * D * 2 + 2 * BN * D * 2 * (s - 1)
                    if pred > 101376:
                        continue
                    clear_cache(_attn)
                    try:
                        _attn[(seq // BM,)](q, k, v, o, seq, D=D, SCALE=1.0 / (D ** 0.5),
                                            BLOCK_M=BM, BLOCK_N=BN, num_warps=w, num_stages=s)
                        torch.cuda.synchronize()
                    except Exception as e:  # noqa: BLE001
                        print(f"{BM}x{BN}_s{s}_w{w}: 运行失败 {type(e).__name__}")
                        continue
                    actual = find_shared(_attn)
                    if actual is None:
                        print(f"{BM}x{BN}_s{s}_w{w}: 读不到 metadata.shared")
                        continue
                    diff = pred - actual
                    cfg = f"{BM}x{BN}_s{s}_w{w}"
                    rows.append({"kernel": "attention", "config": cfg,
                                 "predicted": pred, "actual": actual, "diff": diff})
                    mark = "" if diff == 0 else "  <-- 不等"
                    print(f"{cfg:<22}{pred:>10}{actual:>10}{diff:>8}{mark}")

    print()
    n = len(rows)
    exact = sum(1 for r in rows if r["diff"] == 0)
    print("=" * 62)
    print(f"可行区样本: {n}   逐字节相等: {exact}   不等: {n - exact}")
    if n:
        mx = max(abs(r["diff"]) for r in rows)
        print(f"最大绝对误差: {mx} B")
        if n - exact:
            worst = max(rows, key=lambda r: abs(r["diff"]))
            print(f"最差: {worst['config']}  pred={worst['predicted']}  actual={worst['actual']}")
    print("=" * 62)

    out = Path("data/feasible_region.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"→ {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
