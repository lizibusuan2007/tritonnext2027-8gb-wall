#!/usr/bin/env python3
"""
W3 静默悬崖：越过名义显存之后的带宽塌陷。

先在显存里逐块堆放（超过标称 7.96 GiB），
每堆一块就测该块的拷贝带宽。
  · 显存内   → ≈345 GB/s
  · 溢出到主机 → ≈30–50 GB/s
全程不报错，所以这个悬崖是「静默」的。

输出 data/oversub_cliff.jsonl 供出图。
"""

import json
import sys
import time
from pathlib import Path

import torch

GIB = 1024**3


def bench_copy(t, reps=3):
    dst = torch.empty_like(t)
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(reps):
        t0 = time.time()
        dst.copy_(t)
        torch.cuda.synchronize()
        best = min(best, time.time() - t0)
    nbytes = 2 * t.numel() * t.element_size()  # 读 + 写
    del dst
    torch.cuda.empty_cache()
    return nbytes / 1e9 / best


def main():
    p = torch.cuda.get_device_properties(0)
    nominal_gib = p.total_memory / GIB
    print(f"device: {p.name}  标称 {nominal_gib:.2f} GiB\n")

    rows = []
    held = []
    chunk_bytes = 1 * GIB            # 每块 1 GiB
    n_bf16 = chunk_bytes // 2

    # 先让时钟升到稳定态，否则第一块会被冷机时钟污染
    warm = torch.zeros(n_bf16, dtype=torch.bfloat16, device="cuda")
    for _ in range(3):
        bench_copy(warm)
    held.append(warm)

    for i in range(16):
        try:
            t = torch.zeros(n_bf16, dtype=torch.bfloat16, device="cuda")
            torch.cuda.synchronize()
            held.append(t)
        except torch.cuda.OutOfMemoryError:
            print(f"  在第 {(len(held))} GiB 处 OOM")
            rows.append({"held_gib": len(held), "gbs": None, "status": "OOM"})
            break

        total = sum(x.numel() * x.element_size() for x in held) / GIB
        try:
            bw = bench_copy(t)
        except torch.cuda.OutOfMemoryError:
            # 测带宽本身要再要一块目标张量，这里撞墙说明已到容量尽头
            free, _ = torch.cuda.mem_get_info()
            rows.append({"held_gib": round(total, 2), "gbs": None,
                         "free_gib": round(free / GIB, 2), "status": "OOM"})
            print(f"  持有 {total:5.1f} GiB  测带宽时 OOM（容量尽头）")
            break
        free, _ = torch.cuda.mem_get_info()
        rows.append({
            "held_gib": round(total, 2),
            "gbs": round(bw, 1),
            "free_gib": round(free / GIB, 2),
            "status": "ok",
        })
        mark = "  ← 已越过名义容量" if total > nominal_gib else ""
        print(f"  持有 {total:5.1f} GiB  free={free/GIB:5.2f}  {bw:6.1f} GB/s{mark}")

    out = Path("data/oversub_cliff.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ok = [r for r in rows if r["status"] == "ok"]
    if ok:
        first = next((r for r in ok if r["held_gib"] > nominal_gib), None)
        print(f"\n名义容量 {nominal_gib:.2f} GiB；越过后首个测点 {first['gbs']} GB/s"
              if first else "\n未越过名义容量")
    print(f"→ {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
