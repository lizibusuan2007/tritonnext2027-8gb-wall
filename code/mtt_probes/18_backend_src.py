#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""读 triton 的 MUSA 后端源码：启动时共享内存是怎么处理的。

要找的：
  - 有没有设置 max dynamic shared memory 的调用（NVIDIA 那边要 cudaFuncSetAttribute）
  - launch 时把 shared 传给谁
  - 有没有 "reserved" / 预留 的说法
"""

import glob
import json
import os
import re
import subprocess

import triton

root = os.path.dirname(os.path.dirname(triton.__file__))
print("triton 路径:", triton.__file__)
cands = glob.glob(os.path.join(root, "**", "*musa*"), recursive=True)
print("musa 相关文件:", len(cands))
for c in cands[:40]:
    print("   ", c.replace(root, ""))

KEYS = ("shared", "Shared", "SHARED", "reserved", "Reserved", "launch", "Launch",
        "FuncSetAttribute", "attribute", "Attribute", "max_dynamic")

out = {"files": {}, "mthreads_gmi": ""}
targets = [c for c in cands if c.endswith(".py") or c.endswith(".h") or c.endswith(".cc")]
print(f"\n扫描 {len(targets)} 个源码文件…")
for f in targets:
    try:
        txt = open(f, encoding="utf-8", errors="replace").read()
    except Exception:  # noqa: BLE001
        continue
    lines = txt.splitlines()
    hit = [(i + 1, l) for i, l in enumerate(lines) if any(k in l for k in KEYS)]
    if not hit:
        continue
    rel = os.path.relpath(f, root)
    out["files"][rel] = hit[:80]
    if len(hit) >= 3:
        print(f"\n=== {rel}  ({len(hit)} 处) ===")
        for ln, l in hit[:40]:
            print(f"  {ln:>5}: {l[:150]}")

# 看看驱动工具怎么说
try:
    r = subprocess.run("mthreads-gmi -q 2>&1 | head -80", shell=True,
                       capture_output=True, text=True, timeout=60)
    out["mthreads_gmi"] = r.stdout[:4000]
    print("\n=== mthreads-gmi -q（前 40 行）===")
    print("\n".join(r.stdout.splitlines()[:40]))
except Exception as e:  # noqa: BLE001
    print("mthreads-gmi 失败:", e)

json.dump(out, open("mtt_src_probe.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n写出 mtt_src_probe.json")
