#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 MUSA 的默认共享内存上限读出来（非 opt-in 那个数）。

driver.c 里：
    MU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN   → 73,728（triton 报的）
    MU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK         → 默认（应该是限制我们的那个）

写个小 C 程序，用 musa 的头和库编译，把三个属性都打出来。
"""

import glob
import json
import os
import subprocess

out = {}

# 1) 找 musa 安装
bases = []
for pat in ("/usr/local/musa*", "/usr/local/MUSA*", "/opt/musa*"):
    bases += glob.glob(pat)
print("musa 目录:", bases)

inc = []
lib = []
for b in bases:
    for p in ("include", "include/musa", "include/mtgpu"):
        if os.path.isdir(os.path.join(b, p)):
            inc.append(os.path.join(b, p))
    for p in ("lib", "lib64", "lib/musa"):
        if os.path.isdir(os.path.join(b, p)):
            lib.append(os.path.join(b, p))
print("include:", inc)
print("lib:", lib)

# 看一眼有哪些头
for d in inc[:2]:
    hs = [h for h in os.listdir(d) if h.endswith(".h")]
    print(f"\n{d} 下前 30 个头:")
    print("  ", ", ".join(hs[:30]))

SRC = r"""
#include <stdio.h>
#include <musa.h>
int main(void) {
    int v = 0;
    MUresult r;
    r = muInit(0);
    if (r != 0) printf("muInit -> %d\n", (int)r);
    struct { const char *name; MUdevice_attribute attr; } q[] = {
        {"PER_BLOCK",        MU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK},
        {"PER_BLOCK_OPTIN",  MU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN},
        {"PER_MULTIPROCESSOR", MU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR},
        {"WARP_SIZE",        MU_DEVICE_ATTRIBUTE_WARP_SIZE},
    };
    for (int i = 0; i < 4; i++) {
        v = -1;
        r = muDeviceGetAttribute(&v, q[i].attr, 0);
        printf("%-22s = %d   (rc=%d)\n", q[i].name, v, (int)r);
    }
    return 0;
}
"""

path = "/root/probe_shared.c"
open(path, "w").write(SRC)

cands = []
for cc in ("gcc", "cc"):
    for i in inc[:1]:
        for l in lib[:1]:
            cands.append([cc, path, "-I" + i, "-L" + l, "-lmusa", "-o", "/root/probe_shared"])

ok = False
for cmd in cands:
    print("\n编译:", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    print("  rc:", r.returncode, (r.stderr or "")[:600])
    if r.returncode == 0:
        ok = True
        break

if ok:
    r = subprocess.run(["/root/probe_shared"], capture_output=True, text=True, timeout=120)
    print("\n=== 输出 ===")
    print(r.stdout)
    out["stdout"] = r.stdout
    out["stderr"] = r.stderr[:500]
else:
    print("\n编译失败，尝试从头文件里找枚举值")
    txt = ""
    for d in inc:
        for h in glob.glob(os.path.join(d, "*.h")):
            try:
                txt += open(h, encoding="utf-8", errors="replace").read()
            except Exception:  # noqa: BLE001
                pass
    import re
    for name in ("MU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK",
                 "MU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN",
                 "MU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR"):
        m = re.search(re.escape(name) + r"\s*=\s*(\d+)", txt)
        print(f"  {name} = {m.group(1) if m else '?'}")
        out[name] = m.group(1) if m else None

json.dump(out, open("mtt_shared_attr.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n写出 mtt_shared_attr.json")
