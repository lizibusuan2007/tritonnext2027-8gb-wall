#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 ttgir / llir 里所有 shared 相关的行原样打出来（上一版只存了计数）。"""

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


out = {}
M = 1024
for (BM, BN, BK) in [(256, 32, 64), (1024, 64, 16)]:
    tag = f"{BM}x{BN}x{BK}"
    a = torch.randn(M, M, device="cuda", dtype=torch.float32)
    b = torch.randn(M, M, device="cuda", dtype=torch.float32)
    c = torch.empty(M, M, device="cuda", dtype=torch.float32)
    k = _mm.warmup(a, b, c, M, M, M, BM=BM, BN=BN, BK=BK,
                   num_stages=2, num_warps=8, grid=(M // BM, M // BN))

    rec = {}
    for key in ("ttgir", "llir"):
        txt = k.asm.get(key, "")
        lines = txt.splitlines()
        got = [l for l in lines if "shared" in l.lower() or "smem" in l.lower()]
        rec[key] = got[:60]
        print(f"\n=== {tag} / {key} （{len(lines)} 行，命中 {len(got)}）===")
        for l in got[:30]:
            print("  ", l.strip()[:170])
        # 找 ttg.shared 的属性值
        for l in lines:
            if "ttg.shared" in l or "triton_gpu.shared" in l:
                print("   [attr]", l.strip()[:170])

    # mubin 是二进制：看一下有没有可读字符串
    mb = k.asm.get("mubin")
    if isinstance(mb, (bytes, bytearray)):
        rec["mubin_len"] = len(mb)
        s = re.findall(rb"[ -~]{6,}", bytes(mb))
        keep = [x.decode("latin1") for x in s if b"shared" in x.lower() or b"smem" in x.lower()]
        rec["mubin_shared_strings"] = keep[:20]
        print(f"\n  mubin {len(mb)} 字节；含 shared/smem 的字符串 {len(keep)} 条")
        for x in keep[:10]:
            print("    ", x[:120])
    out[tag] = rec
    del a, b, c
    torch.cuda.empty_cache()

json.dump(out, open("mtt_ir_shared.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n写出 mtt_ir_shared.json")
