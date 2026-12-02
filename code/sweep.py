#!/usr/bin/env python3
"""
E2 扫描框架：在 8GB 消费级 Blackwell 上定位两堵墙，并量化配置退化。

  · 片上资源墙（smem/寄存器）→ triton OutOfResources
  · 全局显存墙               → CUDA OOM

--mem-reserve 施加「显存压力梯度」：先用背景张量吃掉 N GiB 再跑同一套配置，
观察可用显存收缩时调参行为如何退化（E3 的主实验装置）。

用法:
    python sweep.py --quick
    python sweep.py --kernels matmul,attention --out data/sweep.jsonl
    python sweep.py --mem-reserve 4 --kernels matmul
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

MIB = 1024**2
GIB = 1024**3


# --------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------
@triton.jit
def _add_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(x_ptr + offs, mask=mask)
    b = tl.load(y_ptr + offs, mask=mask)
    tl.store(o_ptr + offs, a + b, mask=mask)


@triton.jit
def _softmax_kernel(x_ptr, o_ptr, n_cols, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    den = tl.sum(num, axis=0)
    tl.store(o_ptr + row * n_cols + cols, num / den, mask=mask)


@triton.jit
def _matmul_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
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


@triton.jit
def _attn_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr, seq,
    D: tl.constexpr, SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)

    q = tl.load(q_ptr + offs_m[:, None] * D + offs_d[None, :])
    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    for start_n in range(0, seq, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(k_ptr + offs_n[None, :] * D + offs_d[:, None])
        qk = tl.dot(q, k) * SCALE
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(v_ptr + offs_n[:, None] * D + offs_d[None, :])
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(o_ptr + offs_m[:, None] * D + offs_d[None, :], acc)


# --------------------------------------------------------------------------
# 测量
# --------------------------------------------------------------------------
def measure(fn, warmup_ms=25, rep_ms=100):
    """
    返回 (中位耗时 ms, 期间显存峰值 MiB, 相对基线增量 MiB)

    必须冲刷 L2：否则小张量整块驻留缓存，重复计时量到的是 L2 带宽，
    会得到超过物理 HBM 带宽的荒谬数字（本项目实测：softmax 报 1149 GB/s，
    而该卡物理带宽约 450 GB/s）。triton.testing.do_bench 内部就是这么做的。
    """
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    used_do_bench = True
    try:
        from triton.testing import do_bench

        ms = float(do_bench(fn, warmup=warmup_ms, rep=rep_ms, return_mode="median"))
    except Exception:
        used_do_bench = False
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(10):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1))
        times.sort()
        ms = times[len(times) // 2]

    # 显存峰值单独测一次（do_bench 的 flush buffer 会污染峰值统计）
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()

    if not used_do_bench:
        ms = float(ms)
    return ms, peak / MIB, (peak - base) / MIB


def classify(exc: BaseException) -> str:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if "outofresources" in name or "out of resource" in msg:
        return "OOR"   # 片上资源不足（smem / 寄存器）
    if "outofmemory" in name or "out of memory" in msg:
        return "OOM"   # 全局显存不足
    return "ERR"


def run_one(kernel, shape_label, cfg_label, builder):
    rec = {"kernel": kernel, "shape": shape_label, "config": cfg_label, "status": "ok"}
    t0 = time.time()
    try:
        fn = builder()
        ms, peak_mib, delta_mib = measure(fn)
        rec.update(
            latency_ms=round(ms, 4),
            peak_mib=round(peak_mib, 1),
            alloc_delta_mib=round(delta_mib, 1),
            wall_s=round(time.time() - t0, 2),
        )
    except BaseException as exc:  # noqa: BLE001
        torch.cuda.empty_cache()
        rec.update(
            status=classify(exc),
            error_type=type(exc).__name__,
            error=str(exc).replace("\n", " ")[:240],
            # 失败也要计时：被浪费在不可行配置上的编译时间正是我们要量化的东西
            wall_s=round(time.time() - t0, 2),
        )
    finally:
        torch.cuda.empty_cache()
    return rec


def oom_record(kernel, shape, exc):
    return {"kernel": kernel, "shape": shape, "config": "-", "status": "OOM",
            "error_type": type(exc).__name__, "error": str(exc).replace("\n", " ")[:240]}


# --------------------------------------------------------------------------
# 各 kernel 扫描
# --------------------------------------------------------------------------
def sweep_vec_add(sizes, blocks, warps):
    for n in sizes:
        try:
            x = torch.randn(n, device="cuda")
            y = torch.randn(n, device="cuda")
            o = torch.empty_like(x)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            yield oom_record("vec_add", f"n={n}", exc)
            continue

        for BLOCK in blocks:
            for nw in warps:
                grid = (triton.cdiv(n, BLOCK),)

                def builder(BLOCK=BLOCK, nw=nw, grid=grid, n=n, x=x, y=y, o=o):
                    return lambda: _add_kernel[grid](x, y, o, n, BLOCK=BLOCK, num_warps=nw)

                rec = run_one("vec_add", f"n={n}", f"B{BLOCK}_w{nw}", builder)
                if rec["status"] == "ok":
                    rec["metric"] = "GB/s"
                    rec["metric_value"] = round(3 * n * 4 / 1e9 / (rec["latency_ms"] / 1e3), 1)
                yield rec
        del x, y, o
        torch.cuda.empty_cache()


def sweep_softmax(shapes, blocks, warps):
    for rows, cols in shapes:
        try:
            x = torch.randn(rows, cols, device="cuda")
            o = torch.empty_like(x)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            yield oom_record("softmax", f"{rows}x{cols}", exc)
            continue

        for BLOCK_N in blocks:
            if BLOCK_N < cols:
                continue
            for nw in warps:

                def builder(BLOCK_N=BLOCK_N, nw=nw, rows=rows, cols=cols, x=x, o=o):
                    return lambda: _softmax_kernel[(rows,)](x, o, cols, BLOCK_N=BLOCK_N, num_warps=nw)

                rec = run_one("softmax", f"{rows}x{cols}", f"B{BLOCK_N}_w{nw}", builder)
                if rec["status"] == "ok":
                    rec["metric"] = "GB/s"
                    rec["metric_value"] = round(2 * rows * cols * 4 / 1e9 / (rec["latency_ms"] / 1e3), 1)
                yield rec
        del x, o
        torch.cuda.empty_cache()


def sweep_matmul(sizes, cfgs):
    for M in sizes:
        N = K = M
        try:
            a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
            c = torch.empty(M, N, device="cuda", dtype=torch.float32)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            yield oom_record("matmul", f"{M}^3", exc)
            continue

        for (BM, BN, BK, ns, nw) in cfgs:
            if M % BM or N % BN or K % BK:
                continue
            grid = (M // BM, N // BN)

            def builder(BM=BM, BN=BN, BK=BK, ns=ns, nw=nw, grid=grid,
                        a=a, b=b, c=c, M=M, N=N, K=K):
                return lambda: _matmul_kernel[grid](
                    a, b, c, M, N, K, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
                    num_stages=ns, num_warps=nw,
                )

            rec = run_one("matmul", f"{M}^3", f"{BM}x{BN}x{BK}_s{ns}_w{nw}", builder)
            if rec["status"] == "ok":
                rec["metric"] = "TFLOPS"
                rec["metric_value"] = round(2 * M * N * K / 1e12 / (rec["latency_ms"] / 1e3), 2)
            yield rec
        del a, b, c
        torch.cuda.empty_cache()


def sweep_attention(seqs, ddims, cfgs):
    for seq in seqs:
        for D in ddims:
            try:
                q = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
                k = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
                v = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
                o = torch.empty(seq, D, device="cuda", dtype=torch.bfloat16)
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                yield oom_record("attention", f"seq{seq}_d{D}", exc)
                continue

            for (BM, BN, nw, ns) in cfgs:
                if seq % BM or seq % BN:
                    continue
                grid = (seq // BM,)

                def builder(BM=BM, BN=BN, nw=nw, ns=ns, grid=grid, seq=seq, D=D,
                            q=q, k=k, v=v, o=o):
                    return lambda: _attn_kernel[grid](
                        q, k, v, o, seq, D=D, SCALE=1.0 / (D ** 0.5),
                        BLOCK_M=BM, BLOCK_N=BN, num_warps=nw, num_stages=ns,
                    )

                rec = run_one("attention", f"seq{seq}_d{D}", f"{BM}x{BN}_s{ns}_w{nw}", builder)
                if rec["status"] == "ok":
                    rec["metric"] = "TFLOPS"
                    rec["metric_value"] = round(4 * seq * seq * D / 1e12 / (rec["latency_ms"] / 1e3), 2)
                yield rec
            del q, k, v, o
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default="vec_add,softmax,matmul,attention")
    ap.add_argument("--out", default="data/sweep.jsonl")
    ap.add_argument("--quick", action="store_true", help="小网格，冒烟测试用")
    ap.add_argument("--mem-reserve", type=float, default=0.0,
                    help="先占住 N GiB 显存制造压力梯度（0 = 不占）")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA 不可用，退出")
        return 1

    p = torch.cuda.get_device_properties(0)
    print(f"device: {p.name}  {p.total_memory / GIB:.2f} GiB  "
          f"cap={torch.cuda.get_device_capability()}")
    print(f"torch {torch.__version__}  triton {triton.__version__}")

    reserve = None
    if args.mem_reserve > 0:
        n = int(args.mem_reserve * GIB) // 4
        # 用 zeros 真正触碰显存页，才能把「可用显存」压下去
        reserve = torch.zeros(n, dtype=torch.float32, device="cuda")
        free, _ = torch.cuda.mem_get_info()
        print(f"已占住 {args.mem_reserve} GiB（保活），此刻剩余 {free / GIB:.2f} GiB")

    if args.quick:
        sizes_add, blocks_add, warps_add = [1 << 22], [1024, 4096], [4]
        shapes_sm, blocks_sm, warps_sm = [(4096, 1024)], [1024, 2048], [4]
        sizes_mm = [1024]
        cfgs_mm = [(64, 64, 32, 2, 4), (128, 128, 64, 3, 8), (128, 128, 64, 4, 8)]
        seqs = [512]
        cfgs_attn = [(32, 32, 4, 2), (64, 64, 8, 2), (64, 64, 8, 4)]
    else:
        sizes_add, blocks_add, warps_add = [1 << 22, 1 << 24, 1 << 26], \
            [256, 512, 1024, 2048, 4096, 8192], [2, 4, 8]
        shapes_sm, blocks_sm, warps_sm = [(4096, 1024), (8192, 2048), (16384, 4096)], \
            [1024, 2048, 4096, 8192], [4, 8]
        sizes_mm = [1024, 2048, 4096]
        # 常规网格 + 一批刻意越过资源墙的极端配置，用来定位边界
        cfgs_mm = [
            (m, n, k, s, w)
            for m in (64, 128, 256) for n in (64, 128)
            for k in (32, 64) for s in (2, 3, 4) for w in (4, 8)
        ] + [
            (256, 256, 64, 4, 8),
            (256, 256, 64, 6, 8),
            (256, 128, 64, 6, 8),
            (128, 256, 64, 6, 8),
            (256, 256, 32, 6, 8),
            (128, 128, 64, 8, 8),
            (256, 128, 32, 8, 8),
        ]
        seqs = [512, 1024, 2048]
        cfgs_attn = [(m, n, w, s) for m in (32, 64) for n in (32, 64)
                     for w in (4, 8) for s in (2, 4)] + \
                    [(128, 64, 8, 4), (128, 128, 8, 4), (64, 128, 8, 6), (128, 128, 8, 8)]

    want = {k.strip() for k in args.kernels.split(",") if k.strip()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    t_start = time.time()

    with out.open("a", encoding="utf-8") as f:
        def emit(gen, name):
            nonlocal total
            print(f"\n--- {name} ---", flush=True)
            for rec in gen:
                rec["mem_reserve_gib"] = args.mem_reserve
                rec["quick"] = args.quick
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                total += 1
                if rec["status"] == "ok":
                    print(f"  {rec['shape']:<14} {rec['config']:<18} "
                          f"{rec['latency_ms']:>8.3f} ms  "
                          f"{rec['metric_value']:>7.1f} {rec['metric']}"
                          f"   peak {rec['peak_mib']:>6.0f} MiB", flush=True)
                else:
                    print(f"  {rec['shape']:<14} {rec['config']:<18} "
                          f"{rec['status']:<4} {rec.get('error', '')[:90]}", flush=True)

        if "vec_add" in want:
            emit(sweep_vec_add(sizes_add, blocks_add, warps_add), "vec_add")
        if "softmax" in want:
            emit(sweep_softmax(shapes_sm, blocks_sm, warps_sm), "softmax")
        if "matmul" in want:
            emit(sweep_matmul(sizes_mm, cfgs_mm), "matmul")
        if "attention" in want:
            emit(sweep_attention(seqs, [64], cfgs_attn), "attention")

    print(f"\n共 {total} 条，用时 {(time.time() - t_start) / 60:.1f} min → {out.resolve()}")
    if reserve is not None:
        del reserve
    return 0


if __name__ == "__main__":
    sys.exit(main())
