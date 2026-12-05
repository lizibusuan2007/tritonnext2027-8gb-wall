#!/usr/bin/env python3
"""
上限探测 · 过程可见版

目的：证明「不读报错文字，也能把片上上限探出来」。

做法：把配置按片上占用排成一架梯子，二分查找"最大的能编过的"。
每一步都打印：试了哪个配置、占用多少、成功还是失败、区间收到多窄。

关键纪律：异常对象**故意不用**——只取"抛没抛"这一个比特。
如果代码里出现 str(e) 或正则解析，这个演示就不成立了。
"""

import sys
from pathlib import Path

import json
import torch
import triton
import triton.language as tl

M = 1024
DTYPE = 2
TRUE_LIMIT = 101376          # 仅用于最后对账；搜索过程不读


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
    seen, out = set(), []
    for bm in (16, 32, 64, 128, 256, 512):
        for bn in (16, 32, 64, 128, 256):
            for bk in (8, 16, 32, 64, 128):
                for s in range(2, 9):
                    if M % bm or M % bn or M % bk:
                        continue
                    fp = (bm * bk + bk * bn) * DTYPE * (s - 1)
                    if not (40 * 1024 <= fp <= 300 * 1024) or fp in seen:
                        continue
                    seen.add(fp)
                    out.append({"fp": fp, "bm": bm, "bn": bn, "bk": bk, "s": s})
    out.sort(key=lambda x: x["fp"])
    return out


def main():
    if not torch.cuda.is_available():
        print("CUDA 不可用"); return 1

    ladder = build_ladder()
    n = len(ladder)
    print(f"梯子：{n} 个不同占用值，"
          f"{ladder[0]['fp']/1024:.0f}–{ladder[-1]['fp']/1024:.0f} KiB")
    print(f"二分理论步数：ceil(log2({n})) = {(n-1).bit_length()}\n")

    a = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, M, device="cuda", dtype=torch.float32)

    compiles = 0
    log = []

    def attempt(idx):
        """只返回 True/False。异常内容一律丢弃。"""
        nonlocal compiles
        compiles += 1
        e = ladder[idx]
        try:
            _mm.device_caches.clear()
            _mm[(M // e["bm"], M // e["bn"])](
                a, b, c, M, M, M,
                BLOCK_M=e["bm"], BLOCK_N=e["bn"], BLOCK_K=e["bk"],
                num_stages=e["s"], num_warps=4)
            torch.cuda.synchronize()
            ok = True
        except Exception:
            ok = False         # 报错文字在这里被丢掉了
        log.append((compiles, e["fp"], ok))
        return ok

    def show(step, idx, ok, lo, hi):
        e = ladder[idx]
        mark = "OK  " if ok else "FAIL"
        left = ladder[lo]["fp"] / 1024
        right = ladder[hi]["fp"] / 1024
        print(f"  #{step:<2} {mark}  {e['bm']:>3}x{e['bn']:<3}x{e['bk']:<3} s{e['s']:<2}"
              f"  占用 {e['fp']/1024:>6.1f} KiB   → 区间 [{left:.1f}, {right:.1f}) KiB")

    print("开始二分（只看成功/失败，不读报错）")
    lo, hi = 0, n - 1
    ok_lo = attempt(lo)
    show(compiles, lo, ok_lo, lo, hi)
    ok_hi = attempt(hi)
    show(compiles, hi, ok_hi, lo, hi)
    if not ok_lo or ok_hi:
        print("梯子没把上下界包住，换梯子重来"); return 1

    while hi - lo > 1:
        mid = (lo + hi) // 2
        ok = attempt(mid)
        if ok:
            lo = mid
        else:
            hi = mid
        show(compiles, mid, ok, lo, hi)

    del a, b, c
    torch.cuda.empty_cache()

    F, G = ladder[lo]["fp"], ladder[hi]["fp"]
    print()
    print("=" * 62)
    print(f"编译次数        {compiles}")
    print(f"能编过的最大值  F = {F:,} B  ({F/1024:.1f} KiB)")
    print(f"编不过的最小值  G = {G:,} B  ({G/1024:.1f} KiB)")
    print(f"夹逼区间        [{F:,}, {G:,})   宽 {G-F} B = {(G-F)/F*100:.1f}%")
    print(f"真实上限        {TRUE_LIMIT:,} B   （仅用于核对，过程中未读）")
    print(f"是否落在区间内  {'是' if F <= TRUE_LIMIT < G else '否'}")
    print("=" * 62)

    out = Path("data/limit_probe_walkthrough.json")
    out.write_text(json.dumps({
        "ladder_size": n,
        "compiles_used": compiles,
        "steps": [{"n": i, "footprint": fp, "ok": ok} for i, fp, ok in log],
        "max_fitting_bytes": F,
        "min_failing_bytes": G,
        "bracket_width_pct": round((G - F) / F * 100, 2),
        "true_limit_inside": F <= TRUE_LIMIT < G,
    }, indent=2), encoding="utf-8")
    print(f"\n→ {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
