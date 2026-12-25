#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自己补上那行被注释的 muFuncSetAttribute，然后重试启动。

driver.c 里被注释掉的是：
    muFuncSetAttribute(fun, MU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                       shared_optin - shared_static);

这里用 ctypes 直接调 libmusa，对已编译的 kernel 句柄调用一次，
再让 triton 重新 launch。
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


# ---- 找枚举值 ----
attr_val = None
for d in glob.glob("/usr/local/musa*/include") + glob.glob("/usr/local/musa*/include/*"):
    for h in glob.glob(os.path.join(d, "*.h")):
        try:
            txt = open(h, encoding="utf-8", errors="replace").read()
        except Exception:  # noqa: BLE001
            continue
        m = re.search(r"MU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES\s*=\s*(\d+)", txt)
        if m:
            attr_val = int(m.group(1))
            print(f"枚举值取自 {h}: {attr_val}")
            break
    if attr_val:
        break

# ---- 找库 ----
libs = []
for pat in ("/usr/local/musa*/lib/libmusa.so*", "/usr/local/musa*/lib64/libmusa.so*",
            "/usr/lib/*/libmusa.so*"):
    libs += glob.glob(pat)
print("libmusa:", libs[:5])

BM, BN, BK, M = 256, 32, 64, 1024
a = torch.randn(M, M, device="cuda", dtype=torch.float32)
b = torch.randn(M, M, device="cuda", dtype=torch.float32)
c = torch.empty(M, M, device="cuda", dtype=torch.float32)

k = _mm.warmup(a, b, c, M, M, M, BM=BM, BN=BN, BK=BK, num_stages=2, num_warps=8,
               grid=(M // BM, M // BN))

# 找句柄
handle = None
for name in ("function", "fun", "handle"):
    v = getattr(k, name, None)
    if v is not None:
        handle = v
        print(f"句柄属性: {name} = {v!r}")
        break
if handle is None:
    print("找不到句柄，列出 k 的属性：")
    print(" ", [x for x in dir(k) if not x.startswith("_")])

# 先确认现在启动是失败的
def try_launch():
    try:
        _mm[(M // BM, M // BN)](a, b, c, M, M, M, BM=BM, BN=BN, BK=BK,
                                num_stages=2, num_warps=8)
        torch.cuda.synchronize()
        return "ok"
    except Exception as e:  # noqa: BLE001
        return f"ERR: {str(e)[:150]}"

print("\n补之前:", try_launch())

if handle is not None and attr_val and libs:
    lib = ctypes.CDLL(libs[0])
    fn = lib.muFuncSetAttribute
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    fn.restype = ctypes.c_int
    rc = fn(ctypes.c_void_p(int(handle)), attr_val, 73728)
    print(f"muFuncSetAttribute(fun, {attr_val}, 73728) -> rc={rc}")
    print("补之后:", try_launch())
else:
    print("缺件：句柄/枚举/库 有一样没找到")

del a, b, c
torch.cuda.empty_cache()
