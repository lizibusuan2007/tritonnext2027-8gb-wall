#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""补上 muFuncSetAttribute —— 这一次先把句柄真正加载出来。

上一轮 k.function 是 None：加载发生在首次启动时，而那次启动失败了。
先调 _init_handles()（或等价方法），拿到 function 句柄，再 set attribute，再启动。
"""

import ctypes
import glob
import os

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


BM, BN, BK, M = 256, 32, 64, 1024
ATTR = 8  # MU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES（musa.h 里是 8）

a = torch.randn(M, M, device="cuda", dtype=torch.float32)
b = torch.randn(M, M, device="cuda", dtype=torch.float32)
c = torch.empty(M, M, device="cuda", dtype=torch.float32)

k = _mm.warmup(a, b, c, M, M, M, BM=BM, BN=BN, BK=BK, num_stages=2, num_warps=8,
               grid=(M // BM, M // BN))

print("type(k):", type(k))
print("function 初值:", getattr(k, "function", "无此属性"))
print("module   初值:", getattr(k, "module", "无此属性"))

if getattr(k, "function", None) is None:
    for meth in ("_init_handles", "init_handles", "_load", "load"):
        if hasattr(k, meth):
            print("调用", meth, "…")
            try:
                getattr(k, meth)()
                print("  成功；function =", getattr(k, "function", None))
                break
            except Exception as e:  # noqa: BLE001
                print("  失败:", str(e)[:200])

fun = getattr(k, "function", None)
print("最终 function =", fun)

def try_launch():
    try:
        _mm[(M // BM, M // BN)](a, b, c, M, M, M, BM=BM, BN=BN, BK=BK,
                                num_stages=2, num_warps=8)
        torch.cuda.synchronize()
        return "ok"
    except Exception as e:  # noqa: BLE001
        return f"ERR: {str(e)[:160]}"

print("\n补之前:", try_launch())
print("失败之后 function =", getattr(k, "function", None))

# 失败后可能已经加载
fun = getattr(k, "function", None) or getattr(k, "module", None)
if fun is None:
    # 从 JIT 缓存里找那个已编译的 kernel
    try:
        cache = _mm.device_caches[torch.cuda.current_device()][0]
        print("cache 条目数:", len(cache))
        for key, val in list(cache.items())[:3]:
            print("  key 摘要:", str(key)[:80], "→", type(val))
    except Exception as e:  # noqa: BLE001
        print("取 cache 失败:", e)

if fun is not None:
    lib = ctypes.CDLL("/usr/lib/x86_64-linux-gnu/libmusa.so.1")
    fn = lib.muFuncSetAttribute
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    fn.restype = ctypes.c_int
    rc = fn(ctypes.c_void_p(int(fun)), ATTR, 73728)
    print(f"\nmuFuncSetAttribute({fun}, {ATTR}, 73728) → rc={rc}")
    print("补之后:", try_launch())
else:
    print("\n仍然拿不到句柄")

del a, b, c
torch.cuda.empty_cache()
