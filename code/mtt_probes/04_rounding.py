#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MTT 上 Required 的取整规则：是「向上取到 2 的幂」还是「向上取到 64 KiB 的倍数」。

判别用：需要 147,456 B 的配置
    2 的幂取整   → 262,144
    64 KiB 倍数  → 196,608
两者不同，一次就能分开。
"""

import json
import re

import torch
import triton
import triton.language as tl

S = 2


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
    N = K = M
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, N, device="cuda", dtype=torch.float32)
    try:
        _mm[(M // BM, N // BN)](a, b, c, M, N, K, BM=BM, BN=BN, BK=BK,
                                num_stages=ns, num_warps=nw)
        torch.cuda.synchronize()
        return "ok", None, None
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace("\n", " ")
        req = re.search(r"Required:\s*([\d,]+)", msg)
        lim = re.search(r"Hardware limit:\s*([\d,]+)", msg)
        return ("OOR",
                int(req.group(1).replace(",", "")) if req else None,
                int(lim.group(1).replace(",", "")) if lim else None)
    finally:
        del a, b, c
        torch.cuda.empty_cache()


def next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


def ceil_to(n, g):
    return (n + g - 1) // g * g


CONFIGS = [
    (512, 64, 128),     # base 147,456  ← 判别点：2 的幂 262144 / 64KiB 倍数 196608
    (64, 512, 128),
    (512, 128, 64),     # base 81,920   → 两者都是 131072
    (256, 256, 64),     # base 65,536   → 恰好
    (512, 64, 64),      # base 73,728   → 恰好等于 limit
    (256, 128, 128),    # base 98,304   → 已知报 131072
    (1024, 64, 64),     # base 139,264  → 2 的幂 262144 / 64KiB 196608 也判别
]

rows = []
print(f"{'config':>16} {'base':>9} {'status':>5} {'required':>9} "
      f"{'pow2':>8} {'64K':>8}")
for BM, BN, BK in CONFIGS:
    st, req, lim = run(BM, BN, BK)
    base = (BM * BK + BK * BN) * S
    rows.append({"BM": BM, "BN": BN, "BK": BK, "base": base,
                 "status": st, "required": req, "limit": lim})
    print(f"{BM}x{BN}x{BK:>4}{'':>6} {base:>9} {st:>5} {str(req):>9} "
          f"{next_pow2(base):>8} {ceil_to(base, 65536):>8}")

# 统计
oor = [r for r in rows if r["required"]]
if oor:
    p2 = sum(1 for r in oor if r["required"] == next_pow2(r["base"]))
    g64 = sum(1 for r in oor if r["required"] == ceil_to(r["base"], 65536))
    g16 = sum(1 for r in oor if r["required"] == ceil_to(r["base"], 16384))
    print(f"\n在 {len(oor)} 个有 Required 的配置里：")
    print(f"  向上取到 2 的幂        {p2}/{len(oor)}")
    print(f"  向上取到 64 KiB 倍数   {g64}/{len(oor)}")
    print(f"  向上取到 16 KiB 倍数   {g16}/{len(oor)}")

with open("mtt_rounding.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)
print("\n写出 mtt_rounding.json")
