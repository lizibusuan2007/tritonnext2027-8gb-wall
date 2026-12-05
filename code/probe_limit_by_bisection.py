#!/usr/bin/env python3
"""
不读报错文字，只靠「编得过 / 编不过」这个二值信号，能不能反推出片上上限？

GPU 上 Triton 会把 Hardware limit 印在报错里，所以我们一直用它。
换到别的后端（例如 Triton-Ascend，只报 `ub overflow` 不带数字），
这条便利没了——但只要还能观察"成不成功"，上限就可以被**夹逼**出来。

做法：造一架占用逐渐增大的配置梯子，逐级尝试，记录
  - 能编过的最大占用 F
  - 编不过的最小占用 G
真实上限必然落在 [F, G) 里，全程不读一个数字。
"""

import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

M = 1024
DTYPE_BYTES = 2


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


def footprint(bm, bn, bk, s):
    return (bm * bk + bk * bn) * DTYPE_BYTES * max(s - 1, 0)


def main():
    if not torch.cuda.is_available():
        print("CUDA 不可用"); return 1

    a = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, M, device="cuda", dtype=torch.float32)

    trials = []
    for bm in (32, 64, 128, 256, 512):
        for bn in (32, 64, 128, 256):
            for bk in (16, 32, 64, 128):
                for s in (2, 3, 4, 5, 6, 8):
                    fp = footprint(bm, bn, bk, s)
                    if not (60 * 1024 <= fp <= 200 * 1024):
                        continue
                    if M % bm or M % bn or M % bk:
                        continue
                    trials.append((fp, bm, bn, bk, s))
    trials.sort()

    ok, oor, other = [], [], []
    n = 0
    for fp, bm, bn, bk, s in trials:
        n += 1
        try:
            _mm.device_caches.clear()
            _mm[(M // bm, M // bn)](a, b, c, M, M, M, BLOCK_M=bm, BLOCK_N=bn,
                                    BLOCK_K=bk, num_stages=s, num_warps=4)
            torch.cuda.synchronize()
            ok.append(fp)
        except Exception:
            oor.append(fp)
    del a, b, c
    torch.cuda.empty_cache()

    print(f"尝试配置: {n} 个（占用 60–200 KiB 区间）")
    print(f"  编过: {len(ok)}   编不过: {len(oor)}")
    if not ok or not oor:
        print("样本不足，无法夹逼"); return 1

    F = max(ok)      # 最大的"能过"
    G = min(x for x in oor if x > F)  # 最小的"过不了"

    print()
    print(f"  最大能编过  F = {F:>7} B  ({F/1024:.1f} KiB)")
    print(f"  最小编不过  G = {G:>7} B  ({G/1024:.1f} KiB)")
    print(f"  → 上限必然落在 [{F}, {G}) 内，区间宽 {G-F} B ({(G-F)/F*100:.1f}%)")

    true_limit = 101376
    inside = F <= true_limit < G
    print()
    print(f"  真实上限（我们事先知道，仅用于核对）= {true_limit} B")
    print(f"  是否落在夹逼区间内: {'是 ✓' if inside else '否 ✗'}")
    print(f"  全程没有读取任何报错文字，只用了「成功/失败」二值信号。")

    out = Path("data/limit_probe_by_bisection.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "trials": n, "compiled_ok": len(ok), "compile_failed": len(oor),
        "max_fitting_bytes": F, "min_failing_bytes": G,
        "bracket_width_bytes": G - F,
        "true_limit_bytes_for_check": true_limit,
        "true_limit_inside_bracket": inside,
        "note": "binary signal only; the compiler's printed limit was never read",
    }, indent=2), encoding="utf-8")
    print(f"\n→ {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
