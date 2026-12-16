#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""看编译产物自己怎么说：寄存器、溢出、以及有没有静态 shared。

Triton 的 CompiledKernel 通常有：
    n_regs / n_spills / metadata
    asm = {'ttir':..., 'ttgir':..., 'llir':..., 'ptx':..., 'cubin':...}
MUSA 这套可能叫别的名字，所以先打 keys 再在里面找 shared。
"""

import json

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


out = {}
M = 1024
for (BM, BN, BK) in [(256, 32, 64), (1024, 64, 16)]:
    tag = f"{BM}x{BN}x{BK}"
    print(f"\n================ {tag} ================")
    a = torch.randn(M, M, device="cuda", dtype=torch.float32)
    b = torch.randn(M, M, device="cuda", dtype=torch.float32)
    c = torch.empty(M, M, device="cuda", dtype=torch.float32)
    k = _mm.warmup(a, b, c, M, M, M, BM=BM, BN=BN, BK=BK,
                   num_stages=2, num_warps=8, grid=(M // BM, M // BN))
    rec = {"shape": tag}

    for attr in ("n_regs", "n_spills", "n_max_threads"):
        v = getattr(k, attr, None)
        rec[attr] = v
        print(f"  {attr} = {v}")

    md = k.metadata
    rec["shared"] = getattr(md, "shared", None)
    rec["num_warps"] = getattr(md, "num_warps", None)
    print(f"  metadata.shared = {rec['shared']}   num_warps = {rec['num_warps']}")

    asm = getattr(k, "asm", None)
    if isinstance(asm, dict):
        rec["asm_keys"] = list(asm.keys())
        print("  asm keys:", list(asm.keys()))
        for key, val in asm.items():
            if not isinstance(val, str):
                continue
            lines = val.splitlines()
            hits = [(i + 1, l) for i, l in enumerate(lines)
                    if "shared" in l.lower() or "smem" in l.lower() or "lds" in l.lower()]
            rec[f"asm_{key}_hits"] = len(hits)
            print(f"  -- {key}: {len(lines)} 行, shared 相关 {len(hits)} 处")
            for ln, l in hits[:12]:
                print(f"       {ln}: {l.strip()[:150]}")
        # 找 .cubin / binary
        for key, val in asm.items():
            if not isinstance(val, str):
                rec[f"bin_{key}_len"] = len(val) if hasattr(val, "__len__") else None
                print(f"  binary key {key}: len={rec.get(f'bin_{key}_len')}")
    else:
        print("  asm:", type(asm))

    out[tag] = rec
    del a, b, c
    torch.cuda.empty_cache()

json.dump(out, open("mtt_kernel_asm.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2, default=str)
print("\n写出 mtt_kernel_asm.json")
