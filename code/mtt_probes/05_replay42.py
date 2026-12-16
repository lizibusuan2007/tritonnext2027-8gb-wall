#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把那 42 个「在 NVIDIA 上被拒」的配置，搬到 MTT 上重跑。

规则（已在 MTT 上量出来）：
    required = 向上取到 2 的幂( (BM·BK + BK·BN) · S )      [矩阵乘，k = 1，无 s−1]
    通过 ⟺ required ≤ 73728（等价于 base ≤ 65536）

注意力这条腿还没量过，脚本同时试三个候选式。

输出 mtt_replay42.json
"""

import json
import math
import re

import torch
import triton
import triton.language as tl

S = 2
D = 64
LIMIT = 73728

MATMUL_CFG = [
    (1024, 256, 64, 64, 4, 4), (1024, 256, 64, 64, 4, 8),
    (1024, 256, 128, 64, 4, 4), (1024, 256, 128, 64, 4, 8),
    (1024, 256, 256, 64, 4, 8), (1024, 256, 256, 64, 6, 8),
    (1024, 256, 128, 64, 6, 8), (1024, 128, 256, 64, 6, 8),
    (1024, 256, 256, 32, 6, 8), (1024, 128, 128, 64, 8, 8),
    (1024, 256, 128, 32, 8, 8),
    (2048, 256, 64, 64, 4, 4), (2048, 256, 64, 64, 4, 8),
    (2048, 256, 128, 64, 4, 4), (2048, 256, 128, 64, 4, 8),
    (2048, 256, 256, 64, 4, 8), (2048, 256, 256, 64, 6, 8),
    (2048, 256, 128, 64, 6, 8), (2048, 128, 256, 64, 6, 8),
    (2048, 256, 256, 32, 6, 8), (2048, 128, 128, 64, 8, 8),
    (2048, 256, 128, 32, 8, 8),
    (4096, 256, 64, 64, 4, 4), (4096, 256, 64, 64, 4, 8),
    (4096, 256, 128, 64, 4, 4), (4096, 256, 128, 64, 4, 8),
    (4096, 256, 256, 64, 4, 8), (4096, 256, 256, 64, 6, 8),
    (4096, 256, 128, 64, 6, 8), (4096, 128, 256, 64, 6, 8),
    (4096, 256, 256, 32, 6, 8), (4096, 128, 128, 64, 8, 8),
    (4096, 256, 128, 32, 8, 8),
]
ATTN_CFG = [
    (512, 128, 128, 4, 8), (512, 64, 128, 6, 8), (512, 128, 128, 8, 8),
    (1024, 128, 128, 4, 8), (1024, 64, 128, 6, 8), (1024, 128, 128, 8, 8),
    (2048, 128, 128, 4, 8), (2048, 64, 128, 6, 8), (2048, 128, 128, 8, 8),
]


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


def parse(msg):
    req = re.search(r"Required:\s*([\d,]+)", msg)
    lim = re.search(r"Hardware limit:\s*([\d,]+)", msg)
    return (int(req.group(1).replace(",", "")) if req else None,
            int(lim.group(1).replace(",", "")) if lim else None)


def next_pow2(n):
    return 1 << (n - 1).bit_length()


def run_mm(M, BM, BN, BK, ns, nw):
    N = K = M
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, N, device="cuda", dtype=torch.float32)
    try:
        _mm[(M // BM, N // BN)](a, b, c, M, N, K, BM=BM, BN=BN, BK=BK,
                                num_stages=ns, num_warps=nw)
        torch.cuda.synchronize()
        return "ok", None, None, None
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace("\n", " ")
        req, lim = parse(msg)
        kind = "OOR" if "OutOfResources" in type(e).__name__ or "out of resource" in msg else "ERR"
        return kind, req, lim, msg[:300]
    finally:
        del a, b, c
        torch.cuda.empty_cache()


def run_attn(seq, BM, BN, ns, nw):
    q = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
    o = torch.empty(seq, D, device="cuda", dtype=torch.bfloat16)
    try:
        _attn[(seq // BM,)](q, k, v, o, seq, D=D, SCALE=1.0 / math.sqrt(D),
                            BM=BM, BN=BN, num_stages=ns, num_warps=nw)
        torch.cuda.synchronize()
        return "ok", None, None, None
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace("\n", " ")
        req, lim = parse(msg)
        kind = "OOR" if "OutOfResources" in type(e).__name__ or "out of resource" in msg else "ERR"
        return kind, req, lim, msg[:300]
    finally:
        del q, k, v, o
        torch.cuda.empty_cache()


out = {"device": torch.cuda.get_device_name(0), "triton": triton.__version__,
       "matmul": [], "attention": []}

print("=== 矩阵乘（33 条）===")
hit = tot = 0
for (M, BM, BN, BK, ns, nw) in MATMUL_CFG:
    st, req, lim, msg = run_mm(M, BM, BN, BK, ns, nw)
    base = (BM * BK + BK * BN) * S
    pred_req = next_pow2(base)
    pred = "OOR" if pred_req > LIMIT else "ok"
    agree = (pred == st)
    hit += agree
    tot += 1
    out["matmul"].append({"M": M, "BM": BM, "BN": BN, "BK": BK, "s": ns, "w": nw,
                          "status": st, "required": req, "base": base,
                          "pred_required": pred_req, "pred": pred, "agree": agree})
    print(f"  {M} {BM}x{BN}x{BK} s={ns}  {st:3}  req={req}  pred={pred} "
          f"({pred_req})  {'✓' if agree else '✗'}")

print("\n=== 注意力（9 条，试三个候选）===")
for (seq, BM, BN, ns, nw) in ATTN_CFG:
    st, req, lim, msg = run_attn(seq, BM, BN, ns, nw)
    c1 = next_pow2((BM * D + 2 * BN * D) * S)                 # k = 1
    c2 = next_pow2((BM * D + 2 * BN * D * (ns - 1)) * S)      # k = s−1
    c3 = next_pow2((BM * D + 2 * BN * D * 2) * S)             # k = 2
    out["attention"].append({"seq": seq, "BM": BM, "BN": BN, "s": ns, "w": nw,
                             "status": st, "required": req,
                             "c1_k1": c1, "c2_sm1": c2, "c3_k2": c3})
    print(f"  seq{seq} {BM}x{BN} s={ns}  {st:3}  req={req}  "
          f"k1={c1}  s−1={c2}  k2={c3}")

print(f"\n矩阵乘预测命中 {hit}/{tot}")
with open("mtt_replay42.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("写出 mtt_replay42.json")
