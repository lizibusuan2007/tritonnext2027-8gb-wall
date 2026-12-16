#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""解析 mubin：.shared_memory_size 与 .shared_reg_count 到底写了什么值。"""

import re
import struct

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


def dump(blob, tag):
    print(f"\n=== {tag}: mubin {len(blob)} 字节 ===")
    # 找两个字符串
    for name in (b".shared_memory_size", b".shared_reg_count"):
        for m in re.finditer(re.escape(name), blob):
            off = m.start()
            print(f"\n  {name.decode()} @ {off}")
            seg = blob[max(0, off - 32): off + 96]
            for i in range(0, len(seg), 16):
                chunk = seg[i:i + 16]
                hexs = " ".join(f"{b:02x}" for b in chunk)
                txt = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
                print(f"     {off - 32 + i:>7}: {hexs:<48} {txt}")
            # 附近 32 位整数
            ints = []
            for j in range(0, len(seg) - 3, 4):
                v = struct.unpack_from("<I", seg, j)[0]
                if 0 < v < 2_000_000:
                    ints.append((off - 32 + j, v))
            print("     附近可疑 32 位整数:", ints[:20])

    # 全文件搜 73728 / 69632
    for val in (73728, 69632):
        pat = struct.pack("<I", val)
        where = [m.start() for m in re.finditer(re.escape(pat), blob)]
        print(f"  值 {val} 出现 {len(where)} 次，位置: {where[:12]}")


M = 1024
for (BM, BN, BK) in [(256, 32, 64), (1024, 64, 16)]:
    a = torch.randn(M, M, device="cuda", dtype=torch.float32)
    b = torch.randn(M, M, device="cuda", dtype=torch.float32)
    c = torch.empty(M, M, device="cuda", dtype=torch.float32)
    k = _mm.warmup(a, b, c, M, M, M, BM=BM, BN=BN, BK=BK,
                   num_stages=2, num_warps=8, grid=(M // BM, M // BN))
    mb = k.asm.get("mubin")
    if isinstance(mb, (bytes, bytearray)):
        dump(bytes(mb), f"{BM}x{BN}x{BK}  shared={k.metadata.shared}")
    else:
        print("mubin 类型:", type(mb))
    del a, b, c
    torch.cuda.empty_cache()
