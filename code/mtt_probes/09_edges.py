#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""深究第二轮：边界与反例

A  证伪尝试：累加器巨大、暂存很小（BM=BN=256/512, BK=16）
      → 如果 GEMM 也算累加器，这里就该拒；按我们的式子它该过
B  数据类型：fp16 / bf16 / fp32 —— S 是否线性放大（fp32 应翻倍）
C  num_warps 极端值：16、32 —— 会不会撞上另一种资源
D  第三堵墙：分配 50/60 GiB，看 MUSA 是报错还是「撑住」（NVIDIA 在 WSL 下撑住了）
E  逐元素再往上：BLOCK=65536

输出 mtt_edges.json
"""

import json
import math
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
def _add(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs,
             tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)


def pow2(n):
    return 1 << max(0, (n - 1).bit_length())


def grab(e):
    msg = str(e).replace("\n", " ")
    r = re.search(r"Required:\s*([\d,]+)", msg)
    kind = "OOR" if "resource" in msg else ("OOM" if ("memory" in msg.lower() and
                                                      "alloc" in msg.lower()) else "ERR")
    return kind, (int(r.group(1).replace(",", "")) if r else None), msg[:240]


def run_mm(M, BM, BN, BK, ns, nw, dt="bf16"):
    tdt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dt]
    try:
        a = torch.randn(M, M, device="cuda", dtype=tdt)
        b = torch.randn(M, M, device="cuda", dtype=tdt)
        c = torch.empty(M, M, device="cuda", dtype=torch.float32)
    except Exception as e:  # noqa: BLE001
        return "ALLOC", None, str(e)[:200]
    try:
        _mm[(M // BM, M // BN)](a, b, c, M, M, M, BM=BM, BN=BN, BK=BK,
                                num_stages=ns, num_warps=nw)
        torch.cuda.synchronize()
        return "ok", None, ""
    except Exception as e:  # noqa: BLE001
        return grab(e)
    finally:
        del a, b, c
        torch.cuda.empty_cache()


out = {"device": torch.cuda.get_device_name(0)}

print("=== A 证伪尝试：累加器巨大、暂存很小 ===")
out["A"] = []
for (BM, BN, BK, ns) in [(256, 256, 16, 2), (256, 256, 16, 8),
                         (512, 512, 16, 2), (256, 64, 16, 2)]:
    base = (BM * BK + BK * BN) * 2
    acc = BM * BN * 4
    st, req, msg = run_mm(1024, BM, BN, BK, ns, 8)
    out["A"].append({"BM": BM, "BN": BN, "BK": BK, "s": ns, "staging": base,
                     "acc_if": acc, "pred": "OOR" if pow2(base) > 73728 else "ok",
                     "status": st, "required": req, "agree": st == ("OOR" if pow2(base) > 73728 else "ok")})
    print(f"  {BM}x{BN}x{BK} s={ns}  暂存={base:>7}  累加器若算={acc:>8}  "
          f"预测={'OOR' if pow2(base)>73728 else 'ok':3}  实测={st:4}  req={req}")

print("\n=== B 数据类型（256x128x128）===")
out["B"] = []
for dt, S in (("fp16", 2), ("bf16", 2), ("fp32", 4)):
    base = (256 * 128 + 128 * 128) * S
    st, req, msg = run_mm(1024, 256, 128, 128, 2, 8, dt)
    out["B"].append({"dtype": dt, "S": S, "base": base, "pred_req": pow2(base),
                     "status": st, "required": req, "err": msg[:120]})
    print(f"  {dt:5} S={S}  base={base:>7}  pred={pow2(base):>7}  "
          f"实测={st:4}  req={req}  {msg[:80]}")

print("\n=== C num_warps 极端 ===")
out["C"] = []
for nw in (1, 2, 16, 32):
    st, req, msg = run_mm(1024, 128, 128, 64, 2, nw)
    out["C"].append({"warps": nw, "status": st, "required": req, "err": msg[:120]})
    print(f"  w={nw:<3} {st:4}  req={req}  {msg[:90]}")

print("\n=== D 第三堵墙：显存超配 ===")
out["D"] = []
for gib in (50, 60):
    n = int(gib * (1024 ** 3))
    try:
        x = torch.empty(n, dtype=torch.uint8, device="cuda")
        x.zero_()
        torch.cuda.synchronize()
        out["D"].append({"gib": gib, "result": "allocated"})
        print(f"  {gib} GiB  成功分配（撑住了）")
        del x
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace("\n", " ")[:200]
        out["D"].append({"gib": gib, "result": "failed", "error": msg})
        print(f"  {gib} GiB  失败: {msg[:120]}")
    torch.cuda.empty_cache()

print("\n=== E 逐元素再上（BLOCK=65536）===")
out["E"] = []
for BLOCK in (32768, 65536):
    n = 1 << 22
    x = torch.randn(n, device="cuda"); y = torch.randn(n, device="cuda")
    o = torch.empty_like(x)
    try:
        _add[(triton.cdiv(n, BLOCK),)](x, y, o, n, BLOCK=BLOCK, num_warps=8)
        torch.cuda.synchronize()
        out["E"].append({"BLOCK": BLOCK, "status": "ok", "bytes_12": BLOCK * 12})
        print(f"  BLOCK={BLOCK}  ok   12B/elem={BLOCK*12}")
    except Exception as e:  # noqa: BLE001
        st, req, msg = grab(e)
        out["E"].append({"BLOCK": BLOCK, "status": st, "required": req,
                         "bytes_12": BLOCK * 12, "err": msg[:160]})
        print(f"  BLOCK={BLOCK}  {st}  {msg[:120]}")
    finally:
        del x, y, o
        torch.cuda.empty_cache()

with open("mtt_edges.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("\n写出 mtt_edges.json")
