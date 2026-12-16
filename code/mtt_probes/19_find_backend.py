#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""先把 MUSA 后端的真实位置找出来，再读它的 launch 路径。"""

import json
import os

import triton

out = {}
print("triton:", triton.__version__, triton.__file__)

root = os.path.dirname(triton.__file__)
print("\n=== triton 包顶层 ===")
for n in sorted(os.listdir(root)):
    print("  ", n)

bd = os.path.join(root, "backends")
if os.path.isdir(bd):
    print("\n=== triton/backends ===")
    for n in sorted(os.listdir(bd)):
        print("  ", n)

# 在整个 triton 包里找 musa 字样
hits = []
for dirpath, _, files in os.walk(root):
    for f in files:
        if "musa" in f.lower() or "musa" in dirpath.lower():
            hits.append(os.path.join(dirpath, f))
print(f"\n=== triton 包里 musa 相关文件 {len(hits)} 个 ===")
for h in hits[:60]:
    print("  ", h.replace(root, "triton"))

# 看看 runtime driver 的类
try:
    drv = triton.runtime.driver.active
    cls = type(drv)
    import inspect
    print("\n=== active driver ===")
    print("  class:", cls, cls.__module__)
    print("  module file:", inspect.getsourcefile(cls))
except Exception as e:  # noqa: BLE001
    print("driver 失败:", e)

# 读 musa 后端的 driver 文件，找 launch / shared
targets = [h for h in hits if h.endswith((".py", ".c", ".h", ".cc", ".cpp"))]
KEYS = ("shared", "Shared", "launch", "Launch", "attribute", "Attribute",
        "reserved", "Reserved", "max_dynamic", "FuncSet", "err", "invalid")
scanned = {}
for f in targets:
    try:
        txt = open(f, encoding="utf-8", errors="replace").read()
    except Exception:  # noqa: BLE001
        continue
    lines = txt.splitlines()
    got = [(i + 1, l) for i, l in enumerate(lines) if any(k in l for k in KEYS)]
    if got:
        scanned[f.replace(root, "triton")] = got[:60]
        print(f"\n=== {f.replace(root, 'triton')}  ({len(got)} 处) ===")
        for ln, l in got[:45]:
            print(f"  {ln:>5}: {l[:160]}")

out["scanned"] = scanned
out["hits"] = [h.replace(root, "triton") for h in hits]
json.dump(out, open("mtt_src_probe2.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n写出 mtt_src_probe2.json")
