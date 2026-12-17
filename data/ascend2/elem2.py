#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ascend 910B4, follow-up probe (same session): how many input arrays does
elementwise charge for?  k = 1..4 inputs, scan BLOCK.

Result (2026-12-17 ~22:33):
  k=1 (copy)    4 B/element  (BLOCK 32768 ok: 131,072 B)
  k=2 (add)     8 B/element  (32768 -> 2,097,152 bits = 262,144 B)
  k=3           12 B/element (24576 -> 2,359,296 bits = 294,912 B; 16384 = 196,608 B ok)
  k=4           16 B/element (16384 -> 2,097,152 bits = 262,144 B; 32768 -> 4,194,304 bits)
The store is not charged: requirement = 4 B * k * BLOCK.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _k1(x, o, n, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < n
    a = tl.load(x + off, mask=m)
    tl.store(o + off, a, mask=m)


@triton.jit
def _k2(x, y, o, n, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < n
    a = tl.load(x + off, mask=m)
    b = tl.load(y + off, mask=m)
    tl.store(o + off, a + b, mask=m)


@triton.jit
def _k3(x, y, z, o, n, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < n
    a = tl.load(x + off, mask=m)
    b = tl.load(y + off, mask=m)
    c = tl.load(z + off, mask=m)
    tl.store(o + off, a + b + c, mask=m)


@triton.jit
def _k4(x, y, z, w, o, n, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < n
    a = tl.load(x + off, mask=m)
    b = tl.load(y + off, mask=m)
    c = tl.load(z + off, mask=m)
    d = tl.load(w + off, mask=m)
    tl.store(o + off, a + b + c + d, mask=m)


if __name__ == "__main__":
    n = 1 << 20
    ts = [torch.randn(n, device="npu:0") for _ in range(4)]
    o = torch.empty_like(ts[0])
    for name, fn, nin in (("k1", _k1, 1), ("k2", _k2, 2), ("k3", _k3, 3), ("k4", _k4, 4)):
        for BLOCK in (8192, 16384, 24576, 32768):
            try:
                fn[(triton.cdiv(n, BLOCK),)](*ts[:nin], o, n, BLOCK=BLOCK)
                torch.npu.synchronize()
                print(name, BLOCK, "ok", flush=True)
            except Exception as e:
                msg = [l for l in str(e).splitlines() if "overflow" in l]
                print(name, BLOCK, "err",
                      (msg[0].split("error:")[-1] if msg else str(e)[:80]), flush=True)
