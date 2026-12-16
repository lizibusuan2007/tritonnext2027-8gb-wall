#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""追那两条 ERR：打印报错原文；并用 BN≥64 的配置重造同样的需求。

需求落在 (65,536, 73,728] 且 BN≥64 的 fp32 配置：
    512×64×32  → 65,536 + 8,192   = 73,728
   1024×64×16  → 65,536 + 4,096   = 69,632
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


def run(BM, BN, BK, dt="fp32", ns=2, nw=8, M=1024):
    tdt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dt]
    S = 4 if dt == "fp32" else 2
    a = torch.randn(M, M, device="cuda", dtype=tdt)
    b = torch.randn(M, M, device="cuda", dtype=tdt)
    c = torch.empty(M, M, device="cuda", dtype=torch.float32)
    try:
        _mm[(M // BM, M // BN)](a, b, c, M, M, M, BM=BM, BN=BN, BK=BK,
                                num_stages=ns, num_warps=nw)
        torch.cuda.synchronize()
        return "ok", None, (BM * BK + BK * BN) * S, ""
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace("\n", " ")
        r = re.search(r"Required:\s*([\d,]+)", msg)
        kind = "OOR" if "resource" in msg else "ERR"
        return kind, (int(r.group(1).replace(",", "")) if r else None), \
            (BM * BK + BK * BN) * S, msg[:260]
    finally:
        del a, b, c
        torch.cuda.empty_cache()


rows = []
print("=== 复现那两条 ERR（BN=32）===")
for (BM, BN, BK) in [(256, 32, 64), (512, 32, 32)]:
    st, req, base, msg = run(BM, BN, BK)
    print(f"  {BM}x{BN}x{BK} fp32 sum={base}  {st}  {msg[:200]}")
    rows.append({"BM": BM, "BN": BN, "BK": BK, "dtype": "fp32", "sum": base,
                 "status": st, "required": req, "err": msg})

print("\n=== BN≥64 的同一需求 ===")
for (BM, BN, BK, dt) in [(512, 64, 32, "fp32"), (1024, 64, 16, "fp32"),
                         (512, 64, 32, "bf16"), (1024, 64, 16, "bf16")]:
    st, req, base, msg = run(BM, BN, BK, dt)
    S = 4 if dt == "fp32" else 2
    a, b = BM * BK * S, BK * BN * S
    print(f"  {BM}x{BN}x{BK} {dt} a={a} b={b} sum={a+b} → {st} req={req}  {msg[:150]}")
    rows.append({"BM": BM, "BN": BN, "BK": BK, "dtype": dt, "a": a, "b": b,
                 "sum": a + b, "status": st, "required": req, "err": msg})

json.dump(rows, open("mtt_limit_reach2.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n写出 mtt_limit_reach2.json")
