#!/usr/bin/env python3
"""
上限探测：二分版。

上一版把整架梯子全跑了一遍（184 次编译），得到 4.2% 的夹逼区间。
但只要"占用随配置单调"，二分就够了——log2(184) ≈ 8 次。

这个数字才是可移植性的关键：换到一个不打印上限的后端时，
代价是"几次编译"，不是"一次全扫"。
"""

import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

M = 1024
DTYPE = 2
TRUE_LIMIT = 101376      # 仅用于最后核对，搜索过程不读它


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


def build_ladder():
    seen, ladder = set(), []
    for bm in (16, 32, 64, 128, 256, 512):
        for bn in (16, 32, 64, 128, 256):
            for bk in (8, 16, 32, 64, 128):
                for s in (2, 3, 4, 5, 6, 7, 8):
                    if M % bm or M % bn or M % bk:
                        continue
                    fp = (bm * bk + bk * bn) * DTYPE * (s - 1)
                    if not (40 * 1024 <= fp <= 300 * 1024):
                        continue
                    if fp in seen:
                        continue
                    seen.add(fp)
                    ladder.append((fp, bm, bn, bk, s))
    ladder.sort()
    return ladder


def main():
    if not torch.cuda.is_available():
        print("CUDA 不可用"); return 1

    ladder = build_ladder()
    print(f"梯子: {len(ladder)} 个不同的占用值，"
          f"{ladder[0][0]/1024:.0f}–{ladder[-1][0]/1024:.0f} KiB")

    a = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, M, device="cuda", dtype=torch.float32)

    compiles = 0

    def try_one(idx):
        nonlocal compiles
        fp, bm, bn, bk, s = ladder[idx]
        compiles += 1
        try:
            _mm.device_caches.clear()
            _mm[(M // bm, M // bn)](a, b, c, M, M, M, BLOCK_M=bm, BLOCK_N=bn,
                                    BLOCK_K=bk, num_stages=s, num_warps=4)
            torch.cuda.synchronize()
            return True, fp
        except Exception:
            return False, fp

    # 二分：找最大的"能编过"
    lo, hi = 0, len(ladder) - 1
    if not try_one(lo)[0]:
        print("连最小的都编不过，梯子起点太低"); return 1
    if try_one(hi)[0]:
        print("连最大的都能编过，梯子终点太低"); return 1

    while hi - lo > 1:
        mid = (lo + hi) // 2
        ok, _ = try_one(mid)
        if ok:
            lo = mid
        else:
            hi = mid

    F, G = ladder[lo][0], ladder[hi][0]
    print()
    print(f"二分完成，共编译 {compiles} 次")
    print(f"  最大能编过  F = {F:>7} B  ({F/1024:.1f} KiB)")
    print(f"  最小编不过  G = {G:>7} B  ({G/1024:.1f} KiB)")
    print(f"  区间宽 {G-F} B = {(G-F)/F*100:.1f}%")
    print(f"  真实上限 {TRUE_LIMIT} B 落在区间内: "
          f"{'是 ✓' if F <= TRUE_LIMIT < G else '否 ✗'}")
    print(f"  搜索过程中从未读取报错里的任何数字。")

    out = Path("data/limit_probe_bisection.json")
    out.write_text(json.dumps({
        "ladder_size": len(ladder),
        "compiles_used": compiles,
        "max_fitting_bytes": F,
        "min_failing_bytes": G,
        "bracket_width_bytes": G - F,
        "bracket_width_pct": round((G - F) / F * 100, 2),
        "true_limit_bytes_for_check": TRUE_LIMIT,
        "true_limit_inside": F <= TRUE_LIMIT < G,
        "note": "binary compile signal only; no printed limit was read",
    }, indent=2), encoding="utf-8")
    print(f"\n→ {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
