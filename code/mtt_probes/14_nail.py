#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把终点钉死：① 换形状凑 73,728  ② 用 softmax 当可调探针

① fp32 需求 = 4·BK·(BM+BN)。凑 73,728 的全部方法：
      BK·(BM+BN) = 18,432 = 9·2^11
   已经试过且 ERR 的：(1024,128,16) (128,1024,16) (512,64,32) (256,32,64)
   这次补：(64,512,32) (32,256,64) (128,16,128) (16,128,128)，并换 num_warps

② softmax 的规约要占缓冲，BLOCK_N 是可调刻度
   若它超预算时报出 Required，就得到「需求 = f(BLOCK_N)」，
   可以反解出预算的精确值。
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


@triton.jit
def _softmax(x_ptr, o_ptr, n_cols, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    den = tl.sum(num, axis=0)
    tl.store(o_ptr + row * n_cols + cols, num / den, mask=mask)


def parse(e):
    msg = str(e).replace("\n", " ")
    r = re.search(r"Required:\s*([\d,]+)", msg)
    kind = "OOR" if "resource" in msg else "ERR"
    return kind, (int(r.group(1).replace(",", "")) if r else None), msg[:180]


def run_mm(BM, BN, BK, ns, nw, M=1024):
    a = torch.randn(M, M, device="cuda", dtype=torch.float32)
    b = torch.randn(M, M, device="cuda", dtype=torch.float32)
    c = torch.empty(M, M, device="cuda", dtype=torch.float32)
    try:
        _mm[(M // BM, M // BN)](a, b, c, M, M, M, BM=BM, BN=BN, BK=BK,
                                num_stages=ns, num_warps=nw)
        torch.cuda.synchronize()
        return "ok", None, ""
    except Exception as e:  # noqa: BLE001
        return parse(e)
    finally:
        del a, b, c
        torch.cuda.empty_cache()


def run_softmax(rows, cols, BLOCK_N, nw):
    x = torch.randn(rows, cols, device="cuda")
    o = torch.empty_like(x)
    try:
        _softmax[(rows,)](x, o, cols, BLOCK_N=BLOCK_N, num_warps=nw)
        torch.cuda.synchronize()
        return "ok", None, ""
    except Exception as e:  # noqa: BLE001
        return parse(e)
    finally:
        del x, o
        torch.cuda.empty_cache()


out = {"mm": [], "softmax": []}

print("=== ① 凑 73,728 剩下的四种分解 ===")
for (BM, BN, BK) in [(64, 512, 32), (32, 256, 64), (128, 16, 128), (16, 128, 128)]:
    for nw in (4, 8):
        st, req, msg = run_mm(BM, BN, BK, 2, nw)
        assert (BM * BK + BK * BN) * 4 == 73728
        out["mm"].append({"BM": BM, "BN": BN, "BK": BK, "warps": nw,
                          "status": st, "required": req, "err": msg})
        print(f"  {BM}x{BN}x{BK} w={nw}  {st:4}  req={req}  {msg[:110]}")

print("\n=== ② softmax 当探针（BLOCK_N 逐档加大）===")
for BLOCK_N in (4096, 8192, 16384, 32768, 65536):
    st, req, msg = run_softmax(1024, BLOCK_N, BLOCK_N, 8)
    out["softmax"].append({"BLOCK_N": BLOCK_N, "rows": 1024, "status": st,
                           "required": req, "err": msg})
    print(f"  BLOCK_N={BLOCK_N:<6} {st:4}  req={req}  {msg[:110]}")

json.dump(out, open("mtt_nail.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n写出 mtt_nail.json")
