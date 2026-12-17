#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ascend 910B4 re-measurement — session of 2026-12-18.

The held-out list (heldout.json) and its predictions were fixed before the
session; see PREREG.md.  Every record is one JSON line appended to a file
under --out::

    python ascend2_probe.py all --out ascend2_out

Phases: env, heldout, sweep, stages, elem, softmax, attn, summary.
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

try:
    import torch_npu  # noqa: F401
except Exception as exc:                      # recorded in environment.json
    print("WARNING: import torch_npu failed:", exc)

DEV = "npu:0"
DTYPE = torch.bfloat16


# --------------------------------------------------------------------------
# kernels (module level: triton-ascend reads tl from the globals of the fn)
# --------------------------------------------------------------------------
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
def _attn_kernel(q_ptr, k_ptr, v_ptr, o_ptr, seq,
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

    acc = acc / l_i[:, None]
    tl.store(o_ptr + offs_m[:, None] * D + offs_d[None, :], acc)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def attempt(fn):
    t0 = time.time()
    try:
        fn()
        torch.npu.synchronize()
        return "ok", "", round(time.time() - t0, 3)
    except BaseException as exc:             # noqa: BLE001
        return "err", f"{type(exc).__name__}: {exc}"[:4000], round(time.time() - t0, 3)


def append(out, name, rec):
    with open(out / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def seen(out, name):
    p = out / name
    if not p.exists():
        return set()
    ids = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                r = json.loads(line)
                if "id" in r:
                    ids.add(r["id"])
            except Exception:
                pass
    return ids


# --------------------------------------------------------------------------
# phases
# --------------------------------------------------------------------------
def env(out):
    info = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "python": sys.version, "platform": platform.platform(),
            "torch": torch.__version__,
            "triton": triton.__version__,
            "torch_npu": getattr(torch_npu, "__version__", "?") if "torch_npu" in sys.modules else None}
    try:
        info["device_count"] = torch.npu.device_count()
        info["device_name"] = torch.npu.get_device_name(0)
        info["device_props"] = str(torch.npu.get_device_properties(0))[:2000]
    except Exception as exc:
        info["device_err"] = repr(exc)
    for cmd in (["npu-smi", "info"],):
        try:
            info[cmd[0]] = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout[:6000]
        except Exception as exc:
            info[cmd[0]] = repr(exc)
    for f in ("/usr/local/Ascend/ascend-toolkit/latest/version.cfg",
              "/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascend_toolkit_install.info"):
        try:
            info["file:" + f] = Path(f).read_text(errors="replace")[:2000]
        except Exception:
            pass
    try:
        info["pip_triton"] = subprocess.run(
            [sys.executable, "-m", "pip", "show", "triton", "triton-ascend", "torch", "torch-npu"],
            capture_output=True, text=True, timeout=120).stdout[:4000]
    except Exception as exc:
        info["pip"] = repr(exc)
    (out / "environment.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: str(v)[:300] for k, v in info.items()}, ensure_ascii=False, indent=1))


def _mk(cfg, M=512):
    a = torch.randn(M, M, device=DEV, dtype=DTYPE)
    b = torch.randn(M, M, device=DEV, dtype=DTYPE)
    c = torch.empty(M, M, device=DEV, dtype=torch.float32)
    return a, b, c


def _gemm_attempt(a, b, c, M, bm, bn, bk, stages=None):
    kw = dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk)
    if stages is not None:
        kw["num_stages"] = stages
    fn = lambda: _mm[(M // bm, M // bn)](a, b, c, M, M, M, **kw)
    return attempt(fn)


def run_list(out, which):
    data = json.loads(Path(which).read_text(encoding="utf-8"))
    name = Path(which).stem + ".jsonl"
    done = seen(out, name)
    M = 512
    a = b = c = None
    for cfg in data:
        if cfg["id"] in done:
            continue
        if a is None:
            a, b, c = _mk(cfg, M)
        bm, bn, bk = cfg["BM"], cfg["BN"], cfg["BK"]
        status, err, sec = _gemm_attempt(a, b, c, M, bm, bn, bk)
        rec = dict(cfg)
        rec.update(status=status, error=err, sec=sec,
                   match=((status == "ok") == (cfg["predicted"] == "ok")))
        append(out, name, rec)
        print(f'{cfg["id"]:>4} {bm:>3}x{bn:<3}x{bk:<3} pred={cfg["predicted"]:<6} got={status:<3} '
              f'{"MATCH" if rec["match"] else "MISMATCH"} {sec}s', flush=True)
    return name


def stages(out):
    name = "stages.jsonl"
    done = seen(out, name)
    M = 512
    for tile in ((128, 128, 64), (256, 256, 64)):
        a, b, c = None, None, None
        for s in (1, 2, 4, 8):
            cid = f"{tile[0]}x{tile[1]}x{tile[2]}_s{s}"
            if cid in done:
                continue
            if a is None:
                a, b, c = _mk(None, M)
            st, err, sec = _gemm_attempt(a, b, c, M, *tile, stages=s)
            rec = {"id": cid, "BM": tile[0], "BN": tile[1], "BK": tile[2],
                   "num_stages": s, "status": st, "error": err, "sec": sec}
            append(out, name, rec)
            print(cid, st, flush=True)


def elem(out):
    name = "elementwise.jsonl"
    done = seen(out, name)
    n = 1 << 20
    x = torch.randn(n, device=DEV)
    y = torch.randn(n, device=DEV)
    o = torch.empty_like(x)
    for block in (2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152):
        cid = f"BLOCK{block}"
        if cid in done:
            continue
        grid = (triton.cdiv(n, block),)
        st, err, sec = attempt(lambda: _add_kernel[grid](x, y, o, n, BLOCK=block))
        rec = {"id": cid, "BLOCK": block, "status": st, "error": err, "sec": sec}
        append(out, name, rec)
        print(cid, st, flush=True)


def softmax(out):
    name = "softmax.jsonl"
    done = seen(out, name)
    rows, cols = 64, 4096
    x = torch.randn(rows, cols, device=DEV)
    o = torch.empty_like(x)
    for block_n in (2048, 4096, 8192, 16384, 32768):
        cid = f"BLOCK_N{block_n}"
        if cid in done:
            continue
        st, err, sec = attempt(
            lambda: _softmax_kernel[(rows,)](x, o, cols, BLOCK_N=block_n))
        rec = {"id": cid, "rows": rows, "cols": cols, "BLOCK_N": block_n,
               "status": st, "error": err, "sec": sec}
        append(out, name, rec)
        print(cid, st, flush=True)


def attn(out):
    name = "attention.jsonl"
    done = seen(out, name)
    seq = 1024
    for D in (64, 128, 256):
        q = torch.randn(seq, D, device=DEV, dtype=DTYPE)
        k = torch.randn(seq, D, device=DEV, dtype=DTYPE)
        v = torch.randn(seq, D, device=DEV, dtype=DTYPE)
        o = torch.empty(seq, D, device=DEV, dtype=DTYPE)
        for bm in (64, 128, 256):
            for bn in (64, 128, 256):
                if seq % bm or seq % bn:
                    continue
                cid = f"D{D}_BM{bm}_BN{bn}"
                if cid in done:
                    continue
                st, err, sec = attempt(lambda: _attn_kernel[(seq // bm,)](
                    q, k, v, o, seq, D=D, SCALE=1.0 / (D ** 0.5),
                    BLOCK_M=bm, BLOCK_N=bn))
                rec = {"id": cid, "D": D, "BM": bm, "BN": bn, "seq": seq,
                       "status": st, "error": err, "sec": sec}
                append(out, name, rec)
                print(cid, st, flush=True)


def summary(out):
    res = {}
    for fn in ("heldout.jsonl", "sweep.jsonl"):
        p = out / fn
        if p.exists():
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            res[fn] = {"n": len(rows), "match": sum(1 for r in rows if r.get("match")),
                       "predicted_ok": sum(1 for r in rows if r.get("predicted") == "ok"),
                       "got_ok": sum(1 for r in rows if r.get("status") == "ok")}
    for fn in ("stages.jsonl", "elementwise.jsonl", "softmax.jsonl", "attention.jsonl"):
        p = out / fn
        if p.exists():
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            res[fn] = {"n": len(rows), "ok": sum(1 for r in rows if r.get("status") == "ok")}
    (out / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["env", "heldout", "sweep", "stages", "elem",
                                      "softmax", "attn", "summary", "all"])
    ap.add_argument("--out", default="ascend2_out")
    ap.add_argument("--here", default=str(Path(__file__).resolve().parent))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    here = Path(args.here)

    torch.npu.set_device(0)
    phases = [args.phase] if args.phase not in ("all", "summary") else \
             ["env", "heldout", "sweep", "stages", "elem", "softmax", "attn"]
    for ph in phases:
        if ph == "env":
            env(out)
        elif ph == "heldout":
            run_list(out, here / "heldout.json")
        elif ph == "sweep":
            run_list(out, here / "sweeplist.json")
        elif ph == "stages":
            stages(out)
        elif ph == "elem":
            elem(out)
        elif ph == "softmax":
            softmax(out)
        elif ph == "attn":
            attn(out)
    summary(out)


if __name__ == "__main__":
    main()
