#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把预算的区间收窄：测 fp32 的 81,920 与 98,304。

fp32 需求 = 4·BK·(BM+BN)，可取的下一档是：
    69,632  (已通过)
    73,728  (八种形状全 invalid argument，测不了)
    81,920  ← 本脚本
    98,304  ← 本脚本
   131,072  (bf16 已拒)

81,920 的拆法：BK·(BM+BN) = 20,480
    BK=64  → BM+BN=320  (256+64)
    BK=32  → BM+BN=640  (512+128)
    BK=16  → BM+BN=1280 (1024+256)

98,304 的拆法：BK·(BM+BN) = 24,576
    BK=64  → BM+BN=384  (256+128)
    BK=32  → BM+BN=768  (512+256)
    BK=16  → BM+BN=1536 (1024+512)
"""

import json
import re

import torch
import triton
import triton.language as tl


@triton.jit
def _mm(a_ptr, b_ptr, c_ptr, M, N, K,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0); pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM); rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr + rm[:, None] * K + (rk[None, :] + k))
        b = tl.load(b_ptr + (rk[:, None] + k) * N + rn[None, :])
        acc += tl.dot(a, b)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc)


def run(BM, BN, BK, nw=8, ns=2, M=1024):
    a = torch.randn(M, M, device="cuda", dtype=torch.float32)
    b = torch.randn(M, M, device="cuda", dtype=torch.float32)
    c = torch.empty(M, M, device="cuda", dtype=torch.float32)
    try:
        _mm[(M // BM, M // BN)](a, b, c, M, M, M, BM=BM, BN=BN, BK=BK,
                                num_stages=ns, num_warps=nw)
        torch.cuda.synchronize()
        return "ok", None, ""
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace("\n", " ")
        r = re.search(r"Required:\s*([\d,]+)", msg)
        return ("OOR" if "resource" in msg else "ERR",
                (int(r.group(1).replace(",", "")) if r else None), msg[:150])
    finally:
        del a, b, c
        torch.cuda.empty_cache()


CFG = [
    (81920, [(256, 64, 64), (512, 128, 32), (1024, 256, 16),
             (64, 256, 64), (128, 512, 32)]),
    (98304, [(256, 128, 64), (512, 256, 32), (1024, 512, 16),
             (128, 256, 64), (256, 512, 32)]),
]

rows = []
for target, cfgs in CFG:
    print(f"\n=== 目标需求 {target} ===")
    for (BM, BN, BK) in cfgs:
        s = (BM * BK + BK * BN) * 4
        assert s == target, (BM, BN, BK, s)
        st, req, msg = run(BM, BN, BK)
        rows.append({"sum": target, "BM": BM, "BN": BN, "BK": BK,
                     "status": st, "required": req, "err": msg})
        print(f"  {BM}x{BN}x{BK}  {st:4}  req={req}  {msg[:110]}")

json.dump(rows, open("mtt_ladder.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n写出 mtt_ladder.json")

# 汇总
for target, _ in CFG:
    sub = [r for r in rows if r["sum"] == target]
    ok = sum(1 for r in sub if r["status"] == "ok")
    err = sum(1 for r in sub if r["status"] == "ERR")
    oor = sum(1 for r in sub if r["status"] == "OOR")
    print(f"  {target}: ok={ok} err={err} oor={oor}")
