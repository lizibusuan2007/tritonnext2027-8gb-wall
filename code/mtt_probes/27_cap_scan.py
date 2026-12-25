#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""试出 muFuncSetAttribute 愿意接受的最大动态共享内存值。

上一轮设 73,728 得到 rc=1。这里从 0 往上扫，看它在哪儿开始拒绝。
同时把 musa.h 里 MU_FUNC_ATTRIBUTE 那几个枚举值打出来，确认 8 是对的。
"""

import ctypes
import glob
import os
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


# --- 看 musa.h 的枚举 ---
hdr = "/usr/local/musa/include/musa.h"
if os.path.exists(hdr):
    txt = open(hdr, encoding="utf-8", errors="replace").read()
    m = re.search(r"MU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES\s*=\s*(\d+)", txt)
    print("MAX_DYNAMIC_SHARED_SIZE_BYTES =", m.group(1) if m else "?")
    blk = re.search(r"typedef enum MUfunction_attribute\s*\{(.*?)\}", txt, re.S)
    if blk:
        for line in blk.group(1).splitlines()[:20]:
            if line.strip():
                print("   ", line.strip())

BM, BN, BK, M = 256, 32, 64, 1024
ATTR = 8

a = torch.randn(M, M, device="cuda", dtype=torch.float32)
b = torch.randn(M, M, device="cuda", dtype=torch.float32)
c = torch.empty(M, M, device="cuda", dtype=torch.float32)
k = _mm.warmup(a, b, c, M, M, M, BM=BM, BN=BN, BK=BK, num_stages=2, num_warps=8,
               grid=(M // BM, M // BN))
k._init_handles()
fun = k.function
print("\nfunction =", fun)

lib = ctypes.CDLL("/usr/lib/x86_64-linux-gnu/libmusa.so.1")
setattr_fn = lib.muFuncSetAttribute
setattr_fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
setattr_fn.restype = ctypes.c_int

print("\n=== 扫一遍：设成多少能被接受 ===")
vals = [0, 16384, 32768, 49152, 65536, 68608, 69632, 70656, 71680, 72192,
        72704, 73216, 73728]
best = None
for v in vals:
    rc = setattr_fn(ctypes.c_void_p(int(fun)), ATTR, v)
    print(f"  {v:>6}  -> rc={rc}")
    if rc == 0:
        best = v

print("\n接受的最大值:", best)

# 二分补一下
if best is not None:
    lo, hi = best, 73728
    while hi - lo > 1:
        mid = (lo + hi) // 2
        rc = setattr_fn(ctypes.c_void_p(int(fun)), ATTR, mid)
        print(f"  二分 {mid} -> rc={rc}")
        if rc == 0:
            lo = mid
        else:
            hi = mid
    print(f"\n可设上限在 [{lo}, {hi})，取 {lo}")

    # 设成最大可接受值，再试启动
    setattr_fn(ctypes.c_void_p(int(fun)), ATTR, lo)
    try:
        _mm[(M // BM, M // BN)](a, b, c, M, M, M, BM=BM, BN=BN, BK=BK,
                                num_stages=2, num_warps=8)
        torch.cuda.synchronize()
        print("启动: ok（！！）")
    except Exception as e:  # noqa: BLE001
        print("启动:", str(e)[:160])

del a, b, c
torch.cuda.empty_cache()
