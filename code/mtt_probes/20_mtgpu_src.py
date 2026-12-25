#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""读 triton/backends/mtgpu：launch 与 shared 的处理。"""

import json
import os

import triton

root = os.path.dirname(triton.__file__)
bd = os.path.join(root, "backends", "mtgpu")
print("目录:", bd, "存在:", os.path.isdir(bd))

files = []
for dirpath, _, fs in os.walk(bd):
    for f in fs:
        if f.endswith((".py", ".c", ".h", ".cc", ".cpp", ".hpp")):
            files.append(os.path.join(dirpath, f))
print(f"\n共 {len(files)} 个源文件：")
for f in files:
    print("  ", f.replace(root, "triton"))

KEYS = ("shared", "Shared", "launch", "Launch", "attribute", "Attribute",
        "reserved", "Reserved", "max_dynamic", "FuncSet", "launch_cooperative",
        "meta", "extra", "err", "Err")

out = {}
for f in files:
    try:
        txt = open(f, encoding="utf-8", errors="replace").read()
    except Exception:  # noqa: BLE001
        continue
    lines = txt.splitlines()
    got = [(i + 1, l) for i, l in enumerate(lines) if any(k in l for k in KEYS)]
    rel = f.replace(root, "triton")
    out[rel] = got[:200]
    print(f"\n=== {rel}  共 {len(lines)} 行，命中 {len(got)} 处 ===")
    for ln, l in got[:70]:
        print(f"  {ln:>5}: {l[:170]}")

json.dump(out, open("mtt_src_probe3.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n写出 mtt_src_probe3.json")
