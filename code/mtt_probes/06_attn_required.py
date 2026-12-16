#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MTT 上注意力的 Required：拿一个必然超配的注意力求个逐字节的答案。

判别点：BM=BN=256, D=64
    k = 1     →  (256·64 + 2·256·64)·2 = 98,304  →  向上取 2 的幂 = 131,072
    k = s−1   →  (256·64 + 2·256·64·(s−1))·2     →  s=4 时 229,376 → 262,144

s = 2 时两者重合（s−1 = 1），所以必须看 s = 4。
"""

import json
import math
import re

import torch
import triton
import triton.language as tl

D = 64
S = 2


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


def run(seq, BM, BN, ns, nw=8):
    q = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16)
    o = torch.empty(seq, D, device="cuda", dtype=torch.bfloat16)
    try:
        _attn[(seq // BM,)](q, k, v, o, seq, D=D, SCALE=1.0 / math.sqrt(D),
                            BM=BM, BN=BN, num_stages=ns, num_warps=nw)
        torch.cuda.synchronize()
        return "ok", None, None
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace("\n", " ")
        req = re.search(r"Required:\s*([\d,]+)", msg)
        lim = re.search(r"Hardware limit:\s*([\d,]+)", msg)
        return ("OOR" if "resource" in msg else "ERR",
                int(req.group(1).replace(",", "")) if req else None,
                int(lim.group(1).replace(",", "")) if lim else None)
    finally:
        del q, k, v, o
        torch.cuda.empty_cache()


def pow2(n):
    return 1 << (n - 1).bit_length()


rows = []
print(f"{'seq':>5} {'BMxBN':>9} {'s':>3} {'status':>6} {'required':>9} "
      f"{'k1':>8} {'s−1':>9}")
for BM, BN in [(256, 256), (256, 128), (128, 256)]:
    for ns in [2, 4, 8]:
        seq = 1024
        if seq % BM or seq % BN:
            continue
        st, req, lim = run(seq, BM, BN, ns)
        k1 = pow2((BM * D + 2 * BN * D) * S)
        km1 = pow2((BM * D + 2 * BN * D * (ns - 1)) * S)
        rows.append({"seq": seq, "BM": BM, "BN": BN, "s": ns, "status": st,
                     "required": req, "limit": lim, "k1": k1, "s_minus_1": km1})
        print(f"{seq:>5} {f'{BM}x{BN}':>9} {ns:>3} {st:>6} {str(req):>9} "
              f"{k1:>8} {km1:>9}")

hit1 = sum(1 for r in rows if r["required"] and r["required"] == r["k1"])
hitm = sum(1 for r in rows if r["required"] and r["required"] == r["s_minus_1"])
tot = sum(1 for r in rows if r["required"])
print(f"\n有 Required 的 {tot} 条：k=1 命中 {hit1}，s−1 命中 {hitm}")
with open("mtt_attn_required.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)
print("写出 mtt_attn_required.json")
