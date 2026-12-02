#!/usr/bin/env python3
"""
归零校准：量出这张卡的物理上限，作为后续所有数字的参照。

海报上要写「达到峰值的 X%」，就得先知道峰值是多少。
注意：用大张量（远超 L2）+ do_bench 冲刷，否则量到的是缓存带宽。
"""

import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.testing import do_bench

GIB = 1024**3
MIB = 1024**2


@triton.jit
def _add_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(x_ptr + offs, mask=mask)
    b = tl.load(y_ptr + offs, mask=mask)
    tl.store(o_ptr + offs, a + b, mask=mask)


def main():
    if not torch.cuda.is_available():
        print("CUDA 不可用")
        return 1

    p = torch.cuda.get_device_properties(0)
    info = {
        "device": p.name,
        "vram_gib": round(p.total_memory / GIB, 2),
        "sm_count": p.multi_processor_count,
        "capability": list(torch.cuda.get_device_capability()),
        "l2_mib": round(getattr(p, "L2_cache_size", 0) / MIB, 1),
        "smem_per_sm_kib": round(getattr(p, "shared_memory_per_multiprocessor", 0) / 1024, 1),
        "smem_per_block_kib": round(getattr(p, "shared_memory_per_block", 0) / 1024, 1),
        "regs_per_sm": getattr(p, "regs_per_multiprocessor", None),
    }
    print("=== device ===")
    for k, v in info.items():
        print(f"  {k:<22} {v}")

    # ---- 带宽：大张量（远超 L2）----
    n = 1 << 27  # 128M float32 = 512 MiB 每个 buffer
    print(f"\n=== bandwidth (n={n}, {n*4/MIB:.0f} MiB per buffer) ===")
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    o = torch.empty_like(x)

    BLOCK = 4096
    grid = (triton.cdiv(n, BLOCK),)
    ms = do_bench(lambda: _add_kernel[grid](x, y, o, n, BLOCK=BLOCK, num_warps=4),
                  warmup=25, rep=100, return_mode="median")
    bw_triton = 3 * n * 4 / 1e9 / (ms / 1e3)
    print(f"  triton add (3 streams): {ms:.3f} ms → {bw_triton:.1f} GB/s")

    ms2 = do_bench(lambda: o.copy_(x), warmup=25, rep=100, return_mode="median")
    bw_copy = 2 * n * 4 / 1e9 / (ms2 / 1e3)
    print(f"  torch copy (2 streams): {ms2:.3f} ms → {bw_copy:.1f} GB/s（含读+写）")

    del x, y, o
    torch.cuda.empty_cache()

    # ---- 算力：bf16 matmul，用 cuBLAS 作为参照 ----
    print("\n=== bf16 compute (cuBLAS reference) ===")
    results = {}
    for M in (2048, 4096, 8192):
        if M ** 2 * 2 * 2 / GIB > 5:
            print(f"  {M}^3: skip (显存不够)")
            continue
        a = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
        ms = do_bench(lambda: torch.matmul(a, b), warmup=25, rep=100, return_mode="median")
        tflops = 2 * M ** 3 / 1e12 / (ms / 1e3)
        results[str(M)] = round(tflops, 1)
        print(f"  {M}^3: {ms:.3f} ms → {tflops:.1f} TFLOPS")
        del a, b
        torch.cuda.empty_cache()

    # ---- fp32 参照 ----
    print("\n=== fp32 compute ===")
    a = torch.randn(4096, 4096, device="cuda")
    b = torch.randn(4096, 4096, device="cuda")
    ms = do_bench(lambda: torch.matmul(a, b), warmup=25, rep=100, return_mode="median")
    tflops_fp32 = 2 * 4096 ** 3 / 1e12 / (ms / 1e3)
    print(f"  4096^3 fp32: {ms:.3f} ms → {tflops_fp32:.1f} TFLOPS")
    del a, b
    torch.cuda.empty_cache()

    summary = {
        "device_info": info,
        "bandwidth_gbs": {
            "triton_add_3stream": round(bw_triton, 1),
            "torch_copy_2stream": round(bw_copy, 1),
        },
        "bf16_tflops_cublas": results,
        "fp32_tflops_cublas": round(tflops_fp32, 1),
        "torch": torch.__version__,
        "triton": triton.__version__,
    }

    out = Path("data/calibration.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
