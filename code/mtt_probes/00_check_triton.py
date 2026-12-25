#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MTT（摩尔线程）环境体检：5 分钟，只回答一个问题——这里有没有 Triton。

用法（在 AutoDL 的 MTT 实例里）：
    python 00_check_triton.py

不依赖 torch_musa / triton 是否存在，缺什么会告诉你缺什么。
"""

import importlib
import json
import platform
import shutil
import subprocess
import sys


def sh(cmd):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
        return (p.stdout + p.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f"<{type(e).__name__}: {e}>"


out = {"python": sys.version.split()[0], "platform": platform.platform()}

print("=" * 60)
print("1) 系统与驱动")
print("=" * 60)
out["pip_list"] = sh("pip list 2>/dev/null | grep -i -E 'triton|torch|musa|tilelang' || true")
print(out["pip_list"] or "  （pip list 里没有 triton / torch / musa / tilelang）")
out["nvidia_smi"] = sh("which nvidia-smi && nvidia-smi -L || echo 'no nvidia-smi'")
print(" ", out["nvidia_smi"])
out["mthreads_gpu_info"] = sh("which mthreads-gmi && mthreads-gmi || echo 'no mthreads-gmi'")
print(" ", out["mthreads_gpu_info"][:300])

print()
print("=" * 60)
print("2) 有没有 triton")
print("=" * 60)
try:
    triton = importlib.import_module("triton")
    out["triton"] = getattr(triton, "__version__", "unknown")
    print(f"  ✅ triton {out['triton']}  ({triton.__file__})")
    import triton.language as tl  # noqa: F401
    out["triton_available"] = True
except Exception as e:  # noqa: BLE001
    out["triton_available"] = False
    out["triton_error"] = f"{type(e).__name__}: {e}"
    print(f"  ❌ 没有 triton：{out['triton_error']}")

print()
print("=" * 60)
print("3) 有没有 torch 与设备")
print("=" * 60)
try:
    import torch
    out["torch"] = torch.__version__
    print(f"  torch {torch.__version__}")
    out["has_cuda"] = torch.cuda.is_available()
    print(f"  cuda.is_available() = {out['has_cuda']}")
    if out["has_cuda"]:
        p = torch.cuda.get_device_properties(0)
        out["device"] = {"name": p.name, "gib": round(p.total_memory / 2**30, 2)}
        print(f"  设备: {p.name}  {out['device']['gib']} GiB")
except Exception as e:  # noqa: BLE001
    out["torch_error"] = f"{type(e).__name__}: {e}"
    print(f"  ❌ torch 有问题：{out['torch_error']}")

try:
    tm = importlib.import_module("torch_musa")
    out["torch_musa"] = getattr(tm, "__version__", "present")
    print(f"  torch_musa: {out['torch_musa']}")
except Exception:  # noqa: BLE001
    out["torch_musa"] = None

print()
print("=" * 60)
print("4) 如果 triton 在，跑一个小 kernel 并故意超配")
print("=" * 60)
if out.get("triton_available") and out.get("has_cuda"):
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def _add(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m),
                 mask=m)

    try:
        n = 1 << 22
        x = torch.randn(n, device="cuda")
        y = torch.randn(n, device="cuda")
        o = torch.empty_like(x)
        _add[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK=1024)
        torch.cuda.synchronize()
        out["small_kernel"] = "ok"
        print("  ✅ 小 kernel 跑通（逐元素）")
    except Exception as e:  # noqa: BLE001
        out["small_kernel"] = f"{type(e).__name__}: {e}"
        print(f"  ❌ 小 kernel 失败：{out['small_kernel']}")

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

    try:
        M = N = K = 1024
        a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
        c = torch.empty(M, N, device="cuda", dtype=torch.float32)
        _mm[(1, 1)](a, b, c, M, N, K, BM=256, BN=256, BK=256, num_stages=4, num_warps=8)
        torch.cuda.synchronize()
        out["oof"] = "意外：这个配置居然过了"
        print("  ⚠️ 超大分块居然通过，说明没有片上预算限制或后端不同")
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}".replace("\n", " ")[:600]
        out["oof"] = msg
        print("  ✅ 触发了拒绝，报错原文（这就是要看的东西）：")
        print("   ", msg[:400])
else:
    print("  跳过：triton 或设备不可用")

with open("mtt_env.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("\n写出 mtt_env.json —— 把这个文件发回即可。")
