#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运行时到底声明的共享内存上限是多少？

1) triton 的 driver 查询设备属性（要找 max_shared_mem 之类的字段）
2) torch.cuda.get_device_properties 的全部属性
3) 对比「能跑」与「不能跑」两种内核的 metadata 全字段
"""

import json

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


out = {}

print("=== 1 triton driver 设备属性 ===")
try:
    drv = triton.runtime.driver.active
    props = drv.utils.get_device_properties(0)
    out["triton_props"] = {k: str(v) for k, v in dict(props).items()} if hasattr(props, "items") else str(props)
    print(" ", out["triton_props"])
except Exception as e:  # noqa: BLE001
    out["triton_props_err"] = str(e)[:300]
    print("  失败:", str(e)[:200])

print("\n=== 2 torch 设备属性 ===")
try:
    p = torch.cuda.get_device_properties(0)
    d = {k: getattr(p, k) for k in dir(p) if not k.startswith("_") and
         not callable(getattr(p, k))}
    out["torch_props"] = {k: str(v)[:120] for k, v in d.items()}
    for k, v in out["torch_props"].items():
        print(f"  {k} = {v}")
except Exception as e:  # noqa: BLE001
    print("  失败:", e)

print("\n=== 3 metadata 全字段对比 ===")
out["meta"] = []
for (BM, BN, BK, label) in [(256, 32, 64, "73728 (启动失败)"),
                            (1024, 64, 16, "69632 (能跑)")]:
    try:
        M = 1024
        a = torch.randn(M, M, device="cuda", dtype=torch.float32)
        b = torch.randn(M, M, device="cuda", dtype=torch.float32)
        c = torch.empty(M, M, device="cuda", dtype=torch.float32)
        kk = _mm.warmup(a, b, c, M, M, M, BM=BM, BN=BN, BK=BK,
                        num_stages=2, num_warps=8, grid=(M // BM, M // BN))
        md = kk.metadata
        fields = {}
        for f in dir(md):
            if f.startswith("_"):
                continue
            v = getattr(md, f)
            if callable(v):
                continue
            fields[f] = str(v)[:100]
        out["meta"].append({"shape": f"{BM}x{BN}x{BK}", "label": label,
                            "fields": fields})
        print(f"\n  {BM}x{BN}x{BK}  {label}")
        for f, v in fields.items():
            print(f"    {f} = {v}")
        del a, b, c
    except Exception as e:  # noqa: BLE001
        print(f"  {BM}x{BN}x{BK}: 失败 {str(e)[:160]}")
        out["meta"].append({"shape": f"{BM}x{BN}x{BK}", "error": str(e)[:200]})

torch.cuda.empty_cache()
json.dump(out, open("mtt_props.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n写出 mtt_props.json")
