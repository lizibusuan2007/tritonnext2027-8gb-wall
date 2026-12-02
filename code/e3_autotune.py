#!/usr/bin/env python3
"""
E3：Triton autotune 到底离 oracle 多远？

对同一组配置列表：
  · oracle  = 扫描数据里实测最快的可行配置（上界）
  · autotune = Triton 自己搜出来的配置
记录它选了谁、慢了百分之几、搜了多久、静默丢掉了多少条候选。

这直接回答现场最可能被问的那句：「你的方法和 autotune 比，差多少？」
"""

import json
import sys
import time
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.testing import do_bench


@triton.jit
def _mm_auto(a_ptr, b_ptr, c_ptr, M, N, K,
             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptr + rm[:, None] * K + (rk[None, :] + k))
        b = tl.load(b_ptr + (rk[:, None] + k) * N + rn[None, :])
        acc += tl.dot(a, b)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc)


# 和 sweep.py 完全一致的配置网格（含必然撞墙的那些）
CONFIGS = [
    triton.Config({"BLOCK_M": m, "BLOCK_N": n, "BLOCK_K": k},
                  num_warps=w, num_stages=s)
    for m in (64, 128, 256) for n in (64, 128)
    for k in (32, 64) for s in (2, 3, 4) for w in (4, 8)
] + [
    triton.Config({"BLOCK_M": 256, "BLOCK_N": 256, "BLOCK_K": 64}, num_warps=8, num_stages=4),
    triton.Config({"BLOCK_M": 256, "BLOCK_N": 256, "BLOCK_K": 64}, num_warps=8, num_stages=6),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64}, num_warps=8, num_stages=6),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=8),
]

_auto = triton.autotune(configs=CONFIGS, key=["M", "N", "K"])(_mm_auto)


def oracle_for(shape):
    """从扫描数据里取该规模下实测最快的可行配置"""
    p = Path("data/sweep.jsonl")
    if not p.exists():
        return None
    best = None
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["kernel"] == "matmul" and r["shape"] == shape and r["status"] == "ok":
            if best is None or r["metric_value"] > best["metric_value"]:
                best = r
    return best


def run(M):
    N = K = M
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, N, device="cuda", dtype=torch.float32)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))

    _auto.cache.clear()
    torch.cuda.synchronize()
    t0 = time.time()
    _auto[grid](a, b, c, M, N, K)
    torch.cuda.synchronize()
    search_s = time.time() - t0

    chosen = None
    for key, cfg in _auto.cache.items():
        chosen = cfg
        break

    ms = do_bench(lambda: _auto[grid](a, b, c, M, N, K),
                  warmup=25, rep=100, return_mode="median")
    tf = 2 * M**3 / 1e12 / (ms / 1e3)

    cfg_str = (f"{chosen.kwargs['BLOCK_M']}x{chosen.kwargs['BLOCK_N']}x{chosen.kwargs['BLOCK_K']}"
               f"_s{chosen.num_stages}_w{chosen.num_warps}") if chosen else "?"

    oracle = oracle_for(f"{M}^3")
    out = {
        "shape": f"{M}^3",
        "declared_configs": len(CONFIGS),
        "chosen": cfg_str,
        "autotune_tflops": round(tf, 2),
        "autotune_search_s": round(search_s, 1),
        "oracle": oracle["config"] if oracle else None,
        "oracle_tflops": oracle["metric_value"] if oracle else None,
    }
    if oracle:
        gap = (oracle["metric_value"] - tf) / oracle["metric_value"] * 100
        out["gap_pct"] = round(gap, 2)

    del a, b, c
    torch.cuda.empty_cache()
    return out


def main():
    rows = []
    for M in (1024, 2048, 4096):
        print(f"\n=== {M}^3 ===")
        try:
            r = run(M)
        except Exception as e:
            print(f"  失败: {type(e).__name__}: {e}")
            continue
        rows.append(r)
        print(f"  声明 {r['declared_configs']} 条配置，搜索耗时 {r['autotune_search_s']} s")
        print(f"  autotune 选: {r['chosen']}  → {r['autotune_tflops']} TFLOPS")
        print(f"  oracle   选: {r['oracle']}  → {r['oracle_tflops']} TFLOPS")
        if "gap_pct" in r:
            print(f"  差距: {r['gap_pct']}%")

    out = Path("data/autotune_vs_oracle.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n→ {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
