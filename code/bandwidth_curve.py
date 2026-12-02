#!/usr/bin/env python3
"""
带宽曲线：解决「339 vs 296 GB/s」的矛盾。

同一套 kernel 配置，扫问题规模，同时记录 GPU 时钟与温度。
笔记本降频会让大问题的数字变差 —— 这是必须留下证据的部分。
"""

import json
import subprocess
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.testing import do_bench

MIB = 1024**2


@triton.jit
def _add_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(x_ptr + offs, mask=mask)
    b = tl.load(y_ptr + offs, mask=mask)
    tl.store(o_ptr + offs, a + b, mask=mask)


def smi(fields="clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu"):
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
            capture_output=True, timeout=20)
        return out.stdout.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def main():
    print(f"device: {torch.cuda.get_device_properties(0).name}")
    print(f"clock before: {smi()}\n")

    rows = []
    for exp in (22, 23, 24, 25, 26, 27):
        n = 1 << exp
        mib = n * 4 / MIB
        try:
            x = torch.randn(n, device="cuda")
            y = torch.randn(n, device="cuda")
            o = torch.empty_like(x)
        except torch.cuda.OutOfMemoryError:
            print(f"  2^{exp} ({mib:.0f} MiB/buffer): 分配失败")
            continue

        for BLOCK in (1024, 4096):
            for nw in (4, 8):
                grid = (triton.cdiv(n, BLOCK),)
                clk0 = smi("clocks.sm,clocks.mem")
                ms = do_bench(lambda: _add_kernel[grid](x, y, o, n, BLOCK=BLOCK, num_warps=nw),
                              warmup=25, rep=100, return_mode="median")
                clk1 = smi("clocks.sm,clocks.mem")
                gbps = 3 * n * 4 / 1e9 / (ms / 1e3)
                rec = {"n": n, "buffer_mib": round(mib, 1), "block": BLOCK,
                       "warps": nw, "ms": round(ms, 4), "gbs": round(gbps, 1),
                       "clock_before": clk0, "clock_after": clk1}
                rows.append(rec)
                print(f"  2^{exp:<2} buffer={mib:6.0f} MiB  B{BLOCK:<5} w{nw}  "
                      f"{ms:7.3f} ms  {gbps:6.1f} GB/s   [{clk1}]")
        del x, y, o
        torch.cuda.empty_cache()

    print(f"\nclock after: {smi()}")
    out = Path("data/bandwidth_curve.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if rows:
        best = max(rows, key=lambda r: r["gbs"])
        print(f"\n最高 {best['gbs']} GB/s @ n=2^{best['n'].bit_length()-1} B{best['block']} w{best['warps']}")
        print(f"问题规模 1 GiB 以下的中位数: "
              f"{sorted(r['gbs'] for r in rows if r['buffer_mib'] <= 64)[len([r for r in rows if r['buffer_mib'] <= 64])//2]:.1f} GB/s")
    print(f"→ {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
