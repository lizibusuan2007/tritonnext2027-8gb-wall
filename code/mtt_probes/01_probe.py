#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AMD 探针：先量 LDS 预算，再验 s−1 系数。

设计要点（重要）：
  在 num_stages = 2 时，我们的式子 (BM·BK + BK·BN)·S·(s−1) 里的 (s−1) = 1，
  也就是「没有系数」。所以先在 s=2 下二分 BK，得到的边界直接就是 LDS 预算，
  不需要预先假设流水线系数。
  再回到 s=4 看同一配置是否失败 —— 这一步才检验「s−1」能不能迁移。

用法：
    python 01_probe.py                 # 默认 BM=BN=128, K=1024, w=4
    python 01_probe.py --s2 64 --dtype bf16
输出：probe_amd.json
"""

import argparse
import json
import math
import re
import sys
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _mm(a_ptr, b_ptr, c_ptr, M, N, K,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr + rm[:, None] * K + (rk[None, :] + k))
        b = tl.load(b_ptr + (rk[:, None] + k) * N + rn[None, :])
        acc += tl.dot(a, b)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc)


def device_info():
    p = torch.cuda.get_device_properties(0)
    info = {
        "name": p.name,
        "total_memory_gib": round(p.total_memory / 1024 ** 3, 2),
        "multi_processor_count": getattr(p, "multi_processor_count", None),
        "gcnArchName": getattr(p, "gcnArchName", None),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "hip": getattr(torch.version, "hip", None),
        "cuda": getattr(torch.version, "cuda", None),
    }
    return info


def try_mm(BM, BN, BK, K, ns, nw, S):
    """跑一次，返回 (ok, 报错文本)"""
    M = N = K
    dt = torch.bfloat16 if S == 2 else torch.float16
    a = torch.randn(M, K, device="cuda", dtype=dt)
    b = torch.randn(K, N, device="cuda", dtype=dt)
    c = torch.empty(M, N, device="cuda", dtype=torch.float32)
    try:
        grid = (M // BM, N // BN)
        _mm[grid](a, b, c, M, N, K, BM=BM, BN=BN, BK=BK,
                  num_stages=ns, num_warps=nw)
        torch.cuda.synchronize()
        return True, ""
    except BaseException as exc:
        return False, f"{type(exc).__name__}: {exc}".replace("\n", " ")[:400]
    finally:
        del a, b, c
        torch.cuda.empty_cache()


def extract_limit(msg):
    """从报错里找 Limit / shared memory 的数字（各后端措辞不同）"""
    nums = [int(x.replace(",", "")) for x in re.findall(r"\b\d[\d,]{4,}\b", msg)]
    return nums[0] if nums else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bm", type=int, default=128)
    ap.add_argument("--bn", type=int, default=128)
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--warps", type=int, default=4)
    ap.add_argument("--out", default="probe_amd.json")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("ROCm/CUDA 不可用")
        return 1

    info = device_info()
    print(json.dumps(info, ensure_ascii=False, indent=2))

    res = {"device": info, "attempts": []}

    # ---------- 第一步：s=2 下二分 BK，直接量 LDS 预算（此处 s−1 = 1）----------
    print("\n=== 第一步：num_stages=2，扫 BK ===")
    best = None
    for BK in (16, 32, 64, 128, 256, 512, 1024):
        if BK > args.k or args.k % BK:
            continue
        t0 = time.time()
        ok, err = try_mm(args.bm, args.bn, BK, args.k, 2, args.warps, 2)
        need = (args.bm * BK + BK * args.bn) * 2 * 1   # s−1 = 1
        res["attempts"].append({"stage": "s2", "BK": BK, "ok": ok,
                                "predicted_bytes": need, "sec": round(time.time() - t0, 2),
                                "error": err})
        print(f"  BK={BK:<5} predicted={need:>8} B   {'OK' if ok else 'FAIL'}  {err[:120]}")
        if ok:
            best = BK
        elif best is not None:
            break

    if best:
        budget_est = (args.bm * best + best * args.bn) * 2
        res["budget_estimate_bytes"] = budget_est
        res["boundary_BK"] = best
        print(f"\n→ 边界 BK={best}，据此估计片上预算 ≈ {budget_est} B "
              f"（= {budget_est / 1024:.0f} KiB）")

    # ---------- 第二步：s=4 验证系数 ----------
    print("\n=== 第二步：num_stages=4，看系数是不是 s−1 ===")
    for BK in (16, 32, 64, 128):
        ok, err = try_mm(args.bm, args.bn, BK, args.k, 4, args.warps, 2)
        need = (args.bm * BK + BK * args.bn) * 2 * 3   # s−1 = 3
        res["attempts"].append({"stage": "s4", "BK": BK, "ok": ok,
                                "predicted_bytes": need, "error": err})
        print(f"  BK={BK:<5} predicted={need:>8} B   {'OK' if ok else 'FAIL'}  {err[:120]}")

    # ---------- 第三步：报错原文 ----------
    print("\n=== 第三步：一个必然超配的分块，抓报错原文 ===")
    ok, err = try_mm(256, 256, 256, args.k, 4, args.warps, 2)
    print("  ok =", ok)
    print("  ", err)
    res["oof_error"] = err
    res["oof_number"] = extract_limit(err)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"\n写出 {args.out}")
    print("请把这个文件发回：里面有预算、s−1 是否成立、以及后端的报错措辞。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
