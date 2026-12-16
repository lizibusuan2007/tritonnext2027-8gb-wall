#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fp32 能不能正好踩到印出的 limit 73,728。

bf16 的需求永远是 2 的幂，永远够不着 73,728；
fp32 不取整，可以造出恰好 73,728 的需求。
如果它通过 → 「印出的 limit 不可达」是 bf16 的假象，不是硬件的。

  256×32×64  fp32  a=65,536  b=8,192  sum=73,728  ← 恰好
  512×32×32  fp32  a=65,536  b=4,096  sum=69,632  ← 落在 (65,536, 73,728]
  512×64×64  fp32  sum=147,456  ← 应当拒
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
    tdt = {"bf16": torch.bfloat16, "fp32": torch.float32}[dt]
    S = 4 if dt == "fp32" else 2
    a = torch.randn(M, M, device="cuda", dtype=tdt)
    b = torch.randn(M, M, device="cuda", dtype=tdt)
    c = torch.empty(M, M, device="cuda", dtype=torch.float32)
    try:
        _mm[(M // BM, M // BN)](a, b, c, M, M, M, BM=BM, BN=BN, BK=BK,
                                num_stages=ns, num_warps=nw)
        torch.cuda.synchronize()
        return "ok", None, (BM * BK + BK * BN) * S
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace("\n", " ")
        r = re.search(r"Required:\s*([\d,]+)", msg)
        return ("OOR" if "resource" in msg else "ERR",
                (int(r.group(1).replace(",", "")) if r else None),
                (BM * BK + BK * BN) * S)
    finally:
        del a, b, c
        torch.cuda.empty_cache()


rows = []
print(f"{'config':>14} {'dt':>5} {'sum':>8} {'2·max':>8} {'status':>5} {'req':>8}")
for (BM, BN, BK, dt) in [(256, 32, 64, "fp32"), (512, 32, 32, "fp32"),
                         (512, 64, 64, "fp32"), (256, 64, 32, "fp32"),
                         (256, 32, 64, "bf16"), (512, 64, 64, "bf16")]:
    st, req, base = run(BM, BN, BK, dt)
    S = 4 if dt == "fp32" else 2
    a, b = BM * BK * S, BK * BN * S
    rows.append({"BM": BM, "BN": BN, "BK": BK, "dtype": dt, "a": a, "b": b,
                 "sum": a + b, "two_max": 2 * max(a, b),
                 "status": st, "required": req})
    print(f"{f'{BM}x{BN}x{BK}':>14} {dt:>5} {a+b:>8} {2*max(a,b):>8} {st:>5} "
          f"{str(req):>8}")

json.dump(rows, open("mtt_limit_reach.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n写出 mtt_limit_reach.json")
print("看点：sum=73,728 那两行通过与否")
