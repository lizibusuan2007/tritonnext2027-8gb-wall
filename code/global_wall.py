#!/usr/bin/env python3
"""
全局显存墙：8 GB 到底在哪里开始真正限制人？

前面 369 条单 kernel 扫描里一条 OOM 都没有（峰值 768 MiB）——
说明「8 GB 墙」对单个小 kernel 根本不是约束，这必须诚实报告。
所以这里专门找它真正开始生效的规模：
  · 大 GEMM：矩阵本身就把显存吃掉
  · 真实推理形状：token 数 × hidden 维的激活
"""

import json
import sys
from pathlib import Path

import torch

GIB = 1024**3
MIB = 1024**2

rows = []


def record(case, shape, status, peak_mib=None, ms=None, tflops=None, error=""):
    rec = {"case": case, "shape": shape, "status": status}
    if peak_mib is not None:
        rec["peak_mib"] = round(peak_mib, 1)
    if ms is not None:
        rec["latency_ms"] = round(ms, 2)
    if tflops is not None:
        rec["tflops"] = round(tflops, 1)
    if error:
        rec["error"] = error[:240]
    rows.append(rec)
    tag = "ok " if status == "ok" else status.upper()
    print(f"  {tag:<4} {case:<14} {shape:<22} "
          f"peak={(str(rec.get('peak_mib', '-'))):>9} MiB  {rec.get('tflops', '')}")


def try_gemm(M):
    """大 GEMM：输入输出统一 bf16（混合 dtype 的 out= 会直接报错）"""
    a = b = c = None
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        a = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
        c = torch.empty(M, M, device="cuda", dtype=torch.bfloat16)

        torch.cuda.synchronize()
        e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
        e0.record()
        torch.matmul(a, b, out=c)
        e1.record()
        torch.cuda.synchronize()
        ms = e0.elapsed_time(e1)
        peak = torch.cuda.max_memory_allocated()
        record("gemm", f"{M}^3", "ok", peak / MIB, ms, 2 * M**3 / 1e12 / (ms / 1e3))
    except torch.cuda.OutOfMemoryError as exc:
        record("gemm", f"{M}^3", "OOM", error=str(exc))
    except Exception as exc:  # noqa: BLE001
        record("gemm", f"{M}^3", "ERR", error=f"{type(exc).__name__}: {exc}")
    finally:
        for t in (a, b, c):
            del t
        torch.cuda.empty_cache()


def try_mlp(tokens, hidden=4096):
    """真实推理形状：tokens × hidden 的激活，两次投影"""
    x = w1 = h = w2 = y = None
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
        w1 = torch.randn(hidden, hidden, device="cuda", dtype=torch.bfloat16)
        h = torch.empty(tokens, hidden, device="cuda", dtype=torch.bfloat16)
        w2 = torch.randn(hidden, hidden, device="cuda", dtype=torch.bfloat16)
        y = torch.empty(tokens, hidden, device="cuda", dtype=torch.bfloat16)

        torch.cuda.synchronize()
        e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
        e0.record()
        torch.matmul(x, w1, out=h)
        torch.matmul(h, w2, out=y)
        e1.record()
        torch.cuda.synchronize()
        ms = e0.elapsed_time(e1)
        peak = torch.cuda.max_memory_allocated()
        flops = 2 * 2 * tokens * hidden * hidden
        record("mlp", f"tokens={tokens}", "ok", peak / MIB, ms, flops / 1e12 / (ms / 1e3))
    except torch.cuda.OutOfMemoryError as exc:
        record("mlp", f"tokens={tokens}", "OOM", error=str(exc))
    except Exception as exc:  # noqa: BLE001
        record("mlp", f"tokens={tokens}", "ERR", error=f"{type(exc).__name__}: {exc}")
    finally:
        for t in (x, w1, h, w2, y):
            del t
        torch.cuda.empty_cache()


def main():
    if not torch.cuda.is_available():
        print("CUDA 不可用")
        return 1

    p = torch.cuda.get_device_properties(0)
    print(f"device: {p.name}  {p.total_memory / GIB:.2f} GiB\n")

    print("=== 大 GEMM（矩阵本身吃显存）===")
    for M in (4096, 8192, 16384, 24576, 32768, 40960):
        need = (M * M * 2 * 3) / GIB  # A、B、C 都是 bf16
        print(f"  --    {M}^3 预估需 {need:.2f} GiB")
        try_gemm(M)

    print("\n=== 真实推理形状：MLP 激活（hidden=4096，两次投影）===")
    for tokens in (16384, 65536, 131072, 262144, 524288):
        need = (tokens * 4096 * 2 * 4) / GIB
        if need > 12:
            print(f"  skip  tokens={tokens} 预估需 {need:.1f} GiB")
            record("mlp", f"tokens={tokens}", "OOM", error=f"estimated {need:.1f} GiB > 8 GiB")
            continue
        try_mlp(tokens)

    out = Path("data/global_wall.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    oom = [r for r in rows if r["status"] == "OOM"]
    print(f"\n{len(rows)} 条，其中 OOM {len(oom)} 条 → {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
