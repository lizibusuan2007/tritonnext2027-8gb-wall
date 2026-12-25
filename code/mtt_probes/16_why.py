#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""为什么会「编译通过、启动失败」？三问。

A  编译产物的 metadata：Compiler 自己说它要了多少 shared？
   （trition JITFunction.warmup 会返回已编译的内核，带 metadata）
B  换启动参数：num_stages 1/2/4、num_warps 1/2/4/8 —— 有没有一种能启动？
C  换网格大小：M=256/512/2048 —— 是不是网格相关？
D  注意力换 D=512 复核 4·BM·max(BN,D)
"""

import json
import re

import torch
import triton
import triton.language as tl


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


def msg_of(e):
    m = str(e).replace("\n", " ")
    r = re.search(r"Required:\s*([\d,]+)", m)
    kind = "OOR" if "resource" in m else "ERR"
    return kind, (int(r.group(1).replace(",", "")) if r else None), m[:160]


def run(BM, BN, BK, M=1024, ns=2, nw=8):
    a = torch.randn(M, M, device="cuda", dtype=torch.float32)
    b = torch.randn(M, M, device="cuda", dtype=torch.float32)
    c = torch.empty(M, M, device="cuda", dtype=torch.float32)
    try:
        _mm[(M // BM, M // BN)](a, b, c, M, M, M, BM=BM, BN=BN, BK=BK,
                                num_stages=ns, num_warps=nw)
        torch.cuda.synchronize()
        return "ok", None, ""
    except Exception as e:  # noqa: BLE001
        return msg_of(e)
    finally:
        del a, b, c
        torch.cuda.empty_cache()


out = {}

print("=== A 编译器自己报的 shared（warmup metadata）===")
out["A"] = []
for (BM, BN, BK) in [(256, 32, 64), (512, 64, 32), (1024, 128, 16)]:
    rec = {"BM": BM, "BN": BN, "BK": BK}
    try:
        M = 1024
        a = torch.randn(M, M, device="cuda", dtype=torch.float32)
        b = torch.randn(M, M, device="cuda", dtype=torch.float32)
        c = torch.empty(M, M, device="cuda", dtype=torch.float32)
        k = _mm.warmup(a, b, c, M, M, M, BM=BM, BN=BN, BK=BK,
                       num_stages=2, num_warps=8, grid=(M // BM, M // BN))
        md = k.metadata
        rec["shared"] = getattr(md, "shared", None)
        rec["num_warps"] = getattr(md, "num_warps", None)
        rec["name"] = getattr(k, "name", None)
        print(f"  {BM}x{BN}x{BK}: shared={rec['shared']}  warps={rec['num_warps']}")
        del a, b, c
    except Exception as e:  # noqa: BLE001
        rec["error"] = str(e)[:200]
        print(f"  {BM}x{BN}x{BK}: warmup 失败 {rec['error'][:150]}")
    out["A"].append(rec)

print("\n=== B 换 num_stages / num_warps ===")
out["B"] = []
for (BM, BN, BK) in [(256, 32, 64), (512, 64, 32)]:
    for ns in (1, 2, 4):
        for nw in (1, 2, 4, 8):
            st, req, msg = run(BM, BN, BK, ns=ns, nw=nw)
            out["B"].append({"BM": BM, "BN": BN, "BK": BK, "ns": ns, "nw": nw,
                             "status": st, "required": req})
            print(f"  {BM}x{BN}x{BK} ns={ns} nw={nw}  {st:4}  {msg[:80]}")

print("\n=== C 换网格（M）===")
out["C"] = []
for M in (256, 512, 2048):
    st, req, msg = run(256, 32, 64, M=M)
    out["C"].append({"M": M, "status": st, "required": req, "msg": msg[:100]})
    print(f"  M={M}  {st:4}  {msg[:110]}")

print("\n=== D 注意力 D=512 ===")
out["D"] = []
for (BM, BN) in [(32, 32), (64, 64)]:
    rec = {"BM": BM, "BN": BN, "D": 512, "pred": 4 * BM * max(BN, 512)}
    try:
        from math import sqrt
        seq = 1024
        q = torch.randn(seq, 512, device="cuda", dtype=torch.bfloat16)
        k2 = torch.randn(seq, 512, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(seq, 512, device="cuda", dtype=torch.bfloat16)
        o = torch.empty(seq, 512, device="cuda", dtype=torch.bfloat16)
        _attn[(seq // BM,)](q, k2, v, o, seq, D=512, SCALE=1.0 / sqrt(512),
                            BM=BM, BN=BN, num_stages=2, num_warps=8)
        torch.cuda.synchronize()
        rec["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        st, req, m = msg_of(e)
        rec["status"] = st
        rec["required"] = req
        rec["msg"] = m
    out["D"].append(rec)
    print(f"  BM={BM} D=512  pred={rec['pred']}  {rec['status']}  req={rec.get('required')}")

torch.cuda.empty_cache()

json.dump(out, open("mtt_why.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n写出 mtt_why.json")
