#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MTT 上「Required 到底等于哪个式子」——逐配置对照，逐字节。

只做一件事：对一批必然超配的配置，抓起报错里的 Required，
然后和三个候选式子逐字节比：

    A  (BM·BK + BK·BN) · S              ← 无流水系数（k = 1）
    B  (BM·BK + BK·BN) · S · (s−1)      ← 我们论文里的式子
    C  (BM·BK + BK·BN) · S · 2          ← 像昇腾那样的固定 2 份

哪个能逐字节对上，第三个厂商就是哪个系数。对不上就报「都不对」。

用法：
    python 03_required.py
"""

import json
import re
import time

import torch
import triton
import triton.language as tl

S = 2  # bf16


@triton.jit
def _mm(a_ptr, b_ptr, c_ptr, M, N, K,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr + rm[:, None] * K + (rk[None, :] + k))
        b = tl.load(b_ptr + (rk[:, None] + k) * N + rn[None, :])
        acc += tl.dot(a, b)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc)


def run(BM, BN, BK, ns, nw, M=1024):
    N = K = M
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, N, device="cuda", dtype=torch.float32)
    try:
        _mm[(M // BM, N // BN)](a, b, c, M, N, K, BM=BM, BN=BN, BK=BK,
                                num_stages=ns, num_warps=nw)
        torch.cuda.synchronize()
        return "ok", None, None
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace("\n", " ")
        req = re.search(r"Required:\s*([\d,]+)", msg)
        lim = re.search(r"Hardware limit:\s*([\d,]+)", msg)
        return ("OOR", int(req.group(1).replace(",", "")) if req else None,
                int(lim.group(1).replace(",", "")) if lim else None)
    finally:
        del a, b, c
        torch.cuda.empty_cache()


def main():
    rows = []
    budgets = set()

    # 有意挑大分块，保证超配；s 从 2 排到 8
    for BM, BN in [(256, 256), (256, 128), (128, 128), (128, 256)]:
        for BK in [64, 128]:
            for ns in [2, 3, 4, 6, 8]:
                st, req, lim = run(BM, BN, BK, ns, 8)
                rec = {"BM": BM, "BN": BN, "BK": BK, "s": ns, "status": st,
                       "required": req, "limit": lim}
                if lim:
                    budgets.add(lim)
                if req:
                    base = (BM * BK + BK * BN) * S
                    rec["A_no_stage"] = base
                    rec["B_s_minus_1"] = base * (ns - 1)
                    rec["C_fixed_2"] = base * 2
                rows.append(rec)
                print(f"  {BM}x{BN}x{BK} s={ns}  {st:3}  required={req}", flush=True)
                time.sleep(0.05)

    print()
    print("Hardware limit 出现过的值:", sorted(budgets))

    # 统计哪个候选式逐字节命中
    scored = {}
    for key in ("A_no_stage", "B_s_minus_1", "C_fixed_2"):
        hit = sum(1 for r in rows if r.get("required") is not None
                  and r.get("required") == r.get(key))
        tot = sum(1 for r in rows if r.get("required") is not None)
        scored[key] = (hit, tot)
        print(f"  {key:12} 命中 {hit}/{tot}")

    with open("mtt_required.json", "w", encoding="utf-8") as f:
        json.dump({"device": torch.cuda.get_device_name(0),
                   "triton": triton.__version__,
                   "rows": rows, "score": scored}, f, ensure_ascii=False, indent=2)
    print("\n写出 mtt_required.json —— 把它发回来。")


if __name__ == "__main__":
    main()
