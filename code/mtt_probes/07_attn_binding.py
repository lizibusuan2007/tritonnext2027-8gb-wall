#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""唯一能区分「分数块 BM·BN·4」和「操作数暂存」的一次测试。

固定 BM=BN=128，只改 D：
    D=64   分数块 128·128·4 = 65,536        暂存 (128·64 + 2·128·64)·2 = 49,152 → 65,536
    D=128  分数块 128·128·4 = 65,536        暂存 (128·128 + 2·128·128)·2 = 98,304 → 131,072

D=128 时两者分开：65,536 是分数块，131,072 是暂存。
"""

import json
import math
import re

import torch
import triton
import triton.language as tl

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


def pow2(n):
    return 1 << (n - 1).bit_length()


def run(seq, Dv, BM, BN, ns, nw=8):
    q = torch.randn(seq, Dv, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(seq, Dv, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(seq, Dv, device="cuda", dtype=torch.bfloat16)
    o = torch.empty(seq, Dv, device="cuda", dtype=torch.bfloat16)
    try:
        _attn[(seq // BM,)](q, k, v, o, seq, D=Dv, SCALE=1.0 / math.sqrt(Dv),
                            BM=BM, BN=BN, num_stages=ns, num_warps=nw)
        torch.cuda.synchronize()
        return "ok", None
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace("\n", " ")
        m = re.search(r"Required:\s*([\d,]+)", msg)
        return ("OOR" if "resource" in msg else "ERR",
                int(m.group(1).replace(",", "")) if m else None)
    finally:
        del q, k, v, o
        torch.cuda.empty_cache()


rows = []
print(f"{'D':>4} {'BMxBN':>9} {'s':>3} {'status':>6} {'required':>9} "
      f"{'acc BM·BN·4':>12} {'staging':>9}")
for Dv in (64, 128):
    for BM, BN in [(128, 128), (128, 64)]:
        for ns in (2, 4):
            st, req = run(1024, Dv, BM, BN, ns)
            acc = BM * BN * 4
            stg = pow2((BM * Dv + 2 * BN * Dv) * S)
            rows.append({"D": Dv, "BM": BM, "BN": BN, "s": ns, "status": st,
                         "required": req, "acc": acc, "staging": stg})
            print(f"{Dv:>4} {f'{BM}x{BN}':>9} {ns:>3} {st:>6} {str(req):>9} "
                  f"{acc:>12} {stg:>9}")

with open("mtt_attn_binding.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)
print("\n写出 mtt_attn_binding.json")
