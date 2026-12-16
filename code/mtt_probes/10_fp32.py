#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""判别 fp32 的式子：是 (a+b) 还是 2·max(a,b)。

挑 a≠b 的配置——两种假设分开：
    512×64×128   a=262,144  b=32,768   →  sum 294,912   2·max 524,288
    128×256×128  a=65,536   b=131,072  →  sum 196,608   2·max 262,144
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


def run(BM, BN, BK, dt, ns=2, nw=8, M=1024):
    tdt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dt]
    S = 4 if dt == "fp32" else 2
    a = torch.randn(M, M, device="cuda", dtype=tdt)
    b = torch.randn(M, M, device="cuda", dtype=tdt)
    c = torch.empty(M, M, device="cuda", dtype=torch.float32)
    try:
        _mm[(M // BM, M // BN)](a, b, c, M, M, M, BM=BM, BN=BN, BK=BK,
                                num_stages=ns, num_warps=nw)
        torch.cuda.synchronize()
        return "ok", None, S
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace("\n", " ")
        r = re.search(r"Required:\s*([\d,]+)", msg)
        return "OOR", (int(r.group(1).replace(",", "")) if r else None), S
    finally:
        del a, b, c
        torch.cuda.empty_cache()


rows = []
print(f"{'config':>14} {'dt':>5} {'a':>8} {'b':>8} {'sum':>9} {'2max':>9} "
      f"{'status':>5} {'required':>9}")
for (BM, BN, BK) in [(512, 64, 128), (128, 256, 128), (256, 256, 64),
                     (256, 128, 128)]:
    for dt in ("fp32", "bf16"):
        st, req, S = run(BM, BN, BK, dt)
        a = BM * BK * S
        b = BK * BN * S
        rows.append({"BM": BM, "BN": BN, "BK": BK, "dtype": dt, "a": a, "b": b,
                     "sum": a + b, "two_max": 2 * max(a, b),
                     "status": st, "required": req})
        print(f"{f'{BM}x{BN}x{BK}':>14} {dt:>5} {a:>8} {b:>8} {a+b:>9} "
              f"{2*max(a,b):>9} {st:>5} {str(req):>9}")

print()
for dt in ("fp32", "bf16"):
    sub = [r for r in rows if r["dtype"] == dt and r["required"]]
    if not sub:
        continue
    s_hit = sum(1 for r in sub if r["required"] == r["sum"])
    m_hit = sum(1 for r in sub if r["required"] == r["two_max"])
    print(f"{dt}: 有 Required 的 {len(sub)} 条 →  sum 命中 {s_hit}，2·max 命中 {m_hit}")

json.dump(rows, open("mtt_fp32.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("写出 mtt_fp32.json")
