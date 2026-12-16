#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""最后一枪：fp32 能不能正好踩到 73,728（BK=16 那条路没试过）。

  1024×128×16  fp32  a=65,536  b=8,192  sum=73,728
   128×1024×16  fp32  a=8,192   b=65,536 sum=73,728
   512×128×16   fp32  a=32,768  b=8,192  sum=40,960   ← 控制组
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


def run(BM, BN, BK, ns=2, nw=8, M=1024):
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
                (int(r.group(1).replace(",", "")) if r else None), msg[:200])
    finally:
        del a, b, c
        torch.cuda.empty_cache()


rows = []
for (BM, BN, BK) in [(1024, 128, 16), (128, 1024, 16), (512, 128, 16),
                     (1024, 64, 16)]:
    st, req, msg = run(BM, BN, BK)
    s = (BM * BK + BK * BN) * 4
    rows.append({"BM": BM, "BN": BN, "BK": BK, "sum": s, "status": st,
                 "required": req, "err": msg})
    print(f"  {BM}x{BN}x{BK}  sum={s:>7}  {st:>4}  req={req}  {msg[:120]}")

json.dump(rows, open("mtt_reach_73728.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n写出 mtt_reach_73728.json")
