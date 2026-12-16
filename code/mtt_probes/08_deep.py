#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""深究一轮：四个还没测完的点。

A  反方向错位：笔记本 OK / MTT 应拒 的配置（此前只有 MTT OK / 笔记本拒）
B  num_warps 是否进入预算
C  注意力有没有 D 项
D  逐元素在 MTT 上有没有界

输出 mtt_deep.json
"""

import json
import math
import re

import torch
import triton
import triton.language as tl

S = 2
LIMIT = 73728
EFF = 65536


def pow2(n):
    return 1 << max(0, (n - 1).bit_length())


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


@triton.jit
def _attn(q_ptr, k_ptr, v_ptr, o_ptr, seq,
          D: tl.constexpr, SCALE: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr):
    sm = tl.program_id(0)
    om = sm * BM + tl.arange(0, BM)
    od = tl.arange(0, D)
    q = tl.load(q_ptr + om[:, None] * D + od[None, :])
    m_i = tl.full([BM], -float("inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    for sn in range(0, seq, BN):
        on = sn + tl.arange(0, BN)
        k = tl.load(k_ptr + on[None, :] * D + od[:, None])
        qk = tl.dot(q, k) * SCALE
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(v_ptr + on[:, None] * D + od[None, :])
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(o_ptr + om[:, None] * D + od[None, :], acc)


@triton.jit
def _add(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs,
             tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)


def grab(e):
    msg = str(e).replace("\n", " ")
    r = re.search(r"Required:\s*([\d,]+)", msg)
    l = re.search(r"Hardware limit:\s*([\d,]+)", msg)
    kind = "OOR" if "resource" in msg else "ERR"
    return kind, (int(r.group(1).replace(",", "")) if r else None), \
        (int(l.group(1).replace(",", "")) if l else None), msg[:220]


def run_mm(M, BM, BN, BK, ns, nw):
    a = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(M, M, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, M, device="cuda", dtype=torch.float32)
    try:
        _mm[(M // BM, M // BN)](a, b, c, M, M, M, BM=BM, BN=BN, BK=BK,
                                num_stages=ns, num_warps=nw)
        torch.cuda.synchronize()
        return "ok", None, None, ""
    except Exception as e:  # noqa: BLE001
        return grab(e)
    finally:
        del a, b, c
        torch.cuda.empty_cache()


def run_attn(seq, Dv, BM, BN, ns, nw):
    q = torch.randn(seq, Dv, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(seq, Dv, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(seq, Dv, device="cuda", dtype=torch.bfloat16)
    o = torch.empty(seq, Dv, device="cuda", dtype=torch.bfloat16)
    try:
        _attn[(seq // BM,)](q, k, v, o, seq, D=Dv, SCALE=1.0 / math.sqrt(Dv),
                            BM=BM, BN=BN, num_stages=ns, num_warps=nw)
        torch.cuda.synchronize()
        return "ok", None, None, ""
    except Exception as e:  # noqa: BLE001
        return grab(e)
    finally:
        del q, k, v, o
        torch.cuda.empty_cache()


def run_add(n, BLOCK, nw):
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    o = torch.empty_like(x)
    try:
        _add[(triton.cdiv(n, BLOCK),)](x, y, o, n, BLOCK=BLOCK, num_warps=nw)
        torch.cuda.synchronize()
        return "ok", None, None, ""
    except Exception as e:  # noqa: BLE001
        return grab(e)
    finally:
        del x, y, o
        torch.cuda.empty_cache()


out = {"device": torch.cuda.get_device_name(0)}

# ---------------- A：反方向错位 ----------------
print("=== A 笔记本过关、MTT 该拒的配置（s=2 时笔记本需求 = base）===")
A = [(512, 128, 64, 2, 4), (512, 64, 64, 2, 4), (256, 256, 64, 2, 8),
     (1024, 64, 64, 2, 8)]
out["A"] = []
for (BM, BN, BK, ns, nw) in A:
    base = (BM * BK + BK * BN) * S
    laptop = base * (ns - 1)
    pred_mtt = "OOR" if pow2(base) > LIMIT else "ok"
    pred_lap = "OOR" if laptop > 101376 else "ok"
    st, req, lim, msg = run_mm(1024, BM, BN, BK, ns, nw)
    out["A"].append({"BM": BM, "BN": BN, "BK": BK, "s": ns, "w": nw, "base": base,
                     "laptop_need": laptop, "pred_laptop": pred_lap,
                     "pred_mtt": pred_mtt, "status": st, "required": req,
                     "agree_mtt": pred_mtt == st, "agree_laptop": pred_lap != st})
    print(f"  {BM}x{BN}x{BK}  base={base:>7}  笔记本需要 {laptop:>7} → {pred_lap:4}"
          f"   MTT 预测 {pred_mtt:4}  实测 {st:4} req={req}  {'✓' if pred_mtt == st else '✗'}")

# ---------------- B：num_warps ----------------
print("\n=== B num_warps 是否进预算（同一分块，w=4/8）===")
out["B"] = []
for (BM, BN, BK) in [(256, 256, 128), (256, 128, 128)]:
    for nw in (4, 8):
        st, req, lim, msg = run_mm(1024, BM, BN, BK, 2, nw)
        out["B"].append({"BM": BM, "BN": BN, "BK": BK, "w": nw, "status": st,
                         "required": req})
        print(f"  {BM}x{BN}x{BK} w={nw}  {st:4}  req={req}")

# ---------------- C：注意力 D 项 ----------------
print("\n=== C 注意力随 D 的变化（BM=128,BN=64）===")
out["C"] = []
for Dv in (64, 128, 256):
    for (BM, BN) in [(128, 64), (64, 64)]:
        acc = BM * BN * 4
        stg = pow2((BM * Dv + 2 * BN * Dv) * S)
        st, req, lim, msg = run_attn(1024, Dv, BM, BN, 2, 8)
        out["C"].append({"D": Dv, "BM": BM, "BN": BN, "status": st, "required": req,
                         "acc": acc, "staging_if": stg})
        print(f"  D={Dv:<4} {BM}x{BN}  {st:4}  req={str(req):>7}  "
              f"BM·BN·4={acc:>6}  暂存={stg:>7}")

# ---------------- D：逐元素 ----------------
print("\n=== D 逐元素有没有界（BLOCK 拉到 16384/32768）===")
out["D"] = []
for BLOCK in (8192, 16384, 32768):
    st, req, lim, msg = run_add(1 << 22, BLOCK, 8)
    out["D"].append({"BLOCK": BLOCK, "status": st, "required": req,
                     "bytes_12per": BLOCK * 12})
    print(f"  BLOCK={BLOCK:<6} {st:4}  req={req}   12B/elem={BLOCK*12}  {msg[:90]}")

with open("mtt_deep.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("\n写出 mtt_deep.json")
