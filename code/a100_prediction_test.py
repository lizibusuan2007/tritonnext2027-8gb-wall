#!/usr/bin/env python3
"""
A100 (sm_80) held-out prediction test.

On an RTX 5070 Laptop (sm_120, shared-memory limit 101,376 B) Triton rejected
these configurations and printed, in its own error text, exactly how many bytes
each one required. That gives us a prediction we can test on different silicon
without touching it:

    a configuration is feasible  <=>  required_bytes <= this_device_limit

sm_80 (A100) allows 163,840 B per block. So four configurations that were
rejected on sm_120 should now compile and run, one sits exactly on the boundary,
and the rest should still be rejected.

Nothing here is fitted. Run this on the A100 and the table decides the question.

Usage:
    pip install torch --index-url https://download.pytorch.org/whl/cu124
    pip install triton
    python a100_prediction_test.py
"""

import json
import sys
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

MIB = 1024**2

# (BLOCK_M, BLOCK_N, BLOCK_K, num_stages, num_warps, required_bytes)
# required_bytes were printed by Triton on sm_120 and recorded in sweep.jsonl.
GEMM_REJECTED = [
    (256, 64, 64, 4, 4, 122880),
    (256, 64, 64, 4, 8, 122880),
    (256, 128, 64, 4, 4, 147456),
    (256, 128, 64, 4, 8, 147456),
    (256, 256, 32, 6, 8, 163840),
    (256, 128, 32, 8, 8, 172032),
    (256, 256, 64, 4, 8, 196608),
    (128, 128, 64, 8, 8, 229376),
    (256, 128, 64, 6, 8, 245760),
    (128, 256, 64, 6, 8, 245760),
    (256, 256, 64, 6, 8, 327680),
]

# (BLOCK_M, BLOCK_N, num_stages, num_warps, required_bytes)  at D = 64
ATTN_REJECTED = [
    (128, 128, 4, 8, 114688),
    (64, 128, 6, 8, 172032),
    (128, 128, 8, 8, 245760),
]


@triton.jit
def _mm(a_ptr, b_ptr, c_ptr, M, N, K,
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


@triton.jit
def _attn(q_ptr, k_ptr, v_ptr, o_ptr, seq,
          D: tl.constexpr, SCALE: tl.constexpr,
          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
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
    tl.store(o_ptr + offs_m[:, None] * D + offs_d[None, :], acc / l_i[:, None])


def probe_limit():
    """Trigger OutOfResources with a deliberately oversized config and read the limit."""
    import re
    M = 1024
    a = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, M, device="cuda", dtype=torch.float32)
    try:
        _mm[(1, 1)](a, b, c, M, M, M, BLOCK_M=256, BLOCK_N=256, BLOCK_K=64,
                    num_stages=6, num_warps=8)
        return None, "no error raised (unexpected)"
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        m = re.search(r"Hardware limit:\s*(\d+)", msg)
        return (int(m.group(1)) if m else None), msg.replace("\n", " ")[:200]
    finally:
        del a, b, c
        torch.cuda.empty_cache()


def run_gemm(M, BM, BN, BK, stages, warps):
    a = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, M, device="cuda", dtype=torch.float32)
    try:
        grid = (M // BM, M // BN)
        _mm[grid](a, b, c, M, M, M, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
                  num_stages=stages, num_warps=warps)
        torch.cuda.synchronize()
        return "ok", ""
    except Exception as exc:  # noqa: BLE001
        name = type(exc).__name__
        return ("OOR" if "resource" in str(exc).lower() or "resource" in name.lower()
                else "ERR"), str(exc).replace("\n", " ")[:160]
    finally:
        del a, b, c
        torch.cuda.empty_cache()


def run_attn(seq, D, BM, BN, stages, warps):
    q = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
    o = torch.empty(seq, D, device="cuda", dtype=torch.bfloat16)
    try:
        _attn[(seq // BM,)](q, k, v, o, seq, D=D, SCALE=1.0 / (D ** 0.5),
                            BLOCK_M=BM, BLOCK_N=BN, num_warps=warps, num_stages=stages)
        torch.cuda.synchronize()
        return "ok", ""
    except Exception as exc:  # noqa: BLE001
        name = type(exc).__name__
        return ("OOR" if "resource" in str(exc).lower() or "resource" in name.lower()
                else "ERR"), str(exc).replace("\n", " ")[:160]
    finally:
        del q, k, v, o
        torch.cuda.empty_cache()


def main():
    if not torch.cuda.is_available():
        print("CUDA not available. Check the driver / instance type.")
        return 1

    p = torch.cuda.get_device_properties(0)
    print("=" * 74)
    print(" A100 held-out prediction test")
    print("=" * 74)
    print(f"device     : {p.name}")
    print(f"capability : {torch.cuda.get_device_capability()}")
    print(f"memory     : {p.total_memory / 1024**3:.1f} GiB")
    print(f"sm count   : {p.multi_processor_count}")
    print(f"torch      : {torch.__version__}   triton {triton.__version__}")
    print()

    limit, probe_msg = probe_limit()
    print(f"probed hardware limit : {limit} B")
    if limit:
        print(f"                        = {limit/1024:.1f} KiB")
    print(f"probe message         : {probe_msg}")
    print()
    if not limit:
        print("Could not read a limit from Triton's error text. Recording raw results anyway.")
        limit = 163840  # A100 nominal, used only for prediction display
        print(f"(falling back to the published A100 value {limit} B for the prediction column)")

    rows = []

    print("-" * 74)
    print(" GEMM configurations rejected on sm_120")
    print("-" * 74)
    print(f"{'config':<22}{'required':>9}{'predicted':>11}{'measured':>10}  verdict")
    for (BM, BN, BK, s, w, req) in GEMM_REJECTED:
        predicted = "feasible" if req <= limit else "reject"
        measured, err = run_gemm(2048, BM, BN, BK, s, w)
        ok = (measured == "ok") == (predicted == "feasible")
        mark = "MATCH" if ok else "MISMATCH"
        print(f"{BM}x{BN}x{BK}_s{s}_w{w:<7}{req:>9}{predicted:>11}{measured:>10}  {mark}")
        if err:
            print(f"    {err}")
        rows.append({
            "kernel": "gemm", "config": f"{BM}x{BN}x{BK}_s{s}_w{w}",
            "required_bytes": req, "predicted": predicted,
            "measured": measured, "match": ok,
        })

    print()
    print("-" * 74)
    print(" Attention configurations rejected on sm_120 (seq=1024, D=64)")
    print("-" * 74)
    print(f"{'config':<22}{'required':>9}{'predicted':>11}{'measured':>10}  verdict")
    for (BM, BN, s, w, req) in ATTN_REJECTED:
        predicted = "feasible" if req <= limit else "reject"
        measured, err = run_attn(1024, 64, BM, BN, s, w)
        ok = (measured == "ok") == (predicted == "feasible")
        mark = "MATCH" if ok else "MISMATCH"
        print(f"{BM}x{BN}_s{s}_w{w}{'':<7}{req:>9}{predicted:>11}{measured:>10}  {mark}")
        if err:
            print(f"    {err}")
        rows.append({
            "kernel": "attention", "config": f"{BM}x{BN}_s{s}_w{w}",
            "required_bytes": req, "predicted": predicted,
            "measured": measured, "match": ok,
        })

    n = len(rows)
    n_match = sum(1 for r in rows if r["match"])
    flips = [r for r in rows if r["predicted"] == "feasible" and r["measured"] == "ok"]
    print()
    print("=" * 74)
    print(f" predictions matched : {n_match}/{n}")
    print(f" flipped to runnable : {len(flips)} configurations that sm_120 rejected")
    print("=" * 74)

    out = Path("a100_result.json")
    out.write_text(json.dumps({
        "device": p.name,
        "capability": list(torch.cuda.get_device_capability()),
        "probed_limit_bytes": limit,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "rows": rows,
        "matched": n_match,
        "total": n,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwritten: {out.resolve()}")
    print("Send back a100_result.json — that file alone closes the question.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
