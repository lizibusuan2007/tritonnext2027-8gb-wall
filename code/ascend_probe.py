#!/usr/bin/env python3
"""
昇腾（Triton-Ascend）上的三问探测  v2

相对 v1 的两处修正（都是昇腾真机跑出来的）：
  1. kernel 和 `import triton.language as tl` 必须放在**模块级**。
     triton-ascend 前端只解析函数的 __globals__，写在函数里的 tl 会 NameError。
  2. 不传 num_stages / num_warps —— 昇腾警告「DO NOT tune args」并忽略，
     于是按 s 排序的梯子失去单调性。改为只按 tile 体积 (bm·bk + bk·bn) 排序。

三问：
  Q1  有没有「片上超限」这类编译失败？
  Q2  报错里带不带数字？（决定拿边界是 0 次编译还是 N 次）
  Q3  只靠「成功/失败」二值信号，二分能不能把边界夹出来？
"""

import re
import sys
import time

import torch
import triton
import triton.language as tl     # 必须在模块级


@triton.jit
def _mm(a_ptr, b_ptr, c_ptr, M, N, K,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptr + rm[:, None] * K + (rk[None, :] + k))
        b = tl.load(b_ptr + (rk[:, None] + k) * N + rn[None, :])
        acc += tl.dot(a, b)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc)


def env_report():
    print("=" * 66)
    print("环境")
    print("=" * 66)
    print(f"  python      {sys.version.split()[0]}")
    for mod in ("torch", "torch_npu", "triton"):
        try:
            m = __import__(mod)
            print(f"  {mod:<11} {getattr(m, '__version__', '?')}")
        except Exception as e:
            print(f"  {mod:<11} 不可用 ({type(e).__name__})")

    if hasattr(torch, "npu") and torch.npu.is_available():
        print(f"  设备        {torch.npu.get_device_name(0)}")
        print(f"  设备数      {torch.npu.device_count()}")
        return "npu"
    if torch.cuda.is_available():
        print(f"  设备        {torch.cuda.get_device_name(0)}  (CUDA 回退)")
        return "cuda"
    print("  设备        无可用加速器")
    return None


def build_ladder():
    """只按 tile 体积排序；只变 BLOCK，不变 num_stages。"""
    seen, out = set(), []
    for bm in (16, 32, 64, 128, 256, 512):
        for bn in (16, 32, 64, 128, 256, 512):
            for bk in (16, 32, 64, 128, 256):
                v = bm * bk + bk * bn
                if v in seen:
                    continue
                seen.add(v)
                out.append({"v": v, "bm": bm, "bn": bn, "bk": bk})
    out.sort(key=lambda x: x["v"])
    return out


def main():
    quick = "--quick" in sys.argv
    dev = env_report()
    if dev is None:
        print("\n没有加速器，停。")
        return 1

    devmod = torch.npu if dev == "npu" else torch.cuda
    device = "npu:0" if dev == "npu" else "cuda:0"

    dtype = torch.bfloat16
    try:
        torch.zeros(1, dtype=dtype, device=device)
    except Exception:
        print("  bf16 不可用，退化到 fp16")
        dtype = torch.float16

    M = 512
    a = torch.randn(M, M, device=device, dtype=dtype)
    b = torch.randn(M, M, device=device, dtype=dtype)
    c = torch.empty(M, M, device=device, dtype=torch.float32)

    def attempt(cfg, want_message=False):
        t0 = time.time()
        try:
            cache = getattr(_mm, "device_caches", None)
            if cache is not None:
                try:
                    cache.clear()
                except Exception:
                    pass
            _mm[(M // cfg["bm"], M // cfg["bn"])](
                a, b, c, M, M, M,
                BLOCK_M=cfg["bm"], BLOCK_N=cfg["bn"], BLOCK_K=cfg["bk"])
            devmod.synchronize()
            return True, "", time.time() - t0
        except Exception as e:
            return False, (str(e) if want_message else ""), time.time() - t0

    # ---------------- Q1 / Q2 ----------------
    print()
    print("=" * 66)
    print("Q1/Q2  有没有片上超限？报错里带不带数字？")
    print("=" * 66)

    probes = [
        {"bm": 256, "bn": 256, "bk": 128},
        {"bm": 512, "bn": 512, "bk": 256},
        {"bm": 256, "bn": 256, "bk": 256},
        {"bm": 512, "bn": 256, "bk": 512},
    ]
    found = None
    for cfg in probes:
        ok, msg, dt = attempt(cfg, want_message=True)
        tag = f"{cfg['bm']}x{cfg['bn']}x{cfg['bk']}"
        if ok:
            print(f"  {tag:<16} 编过了（{dt:.1f}s）")
            continue
        print(f"  {tag:<16} 失败（{dt:.1f}s）")
        print("      报错前 300 字:")
        body = msg[:300] if msg else "(空)"
        for line in body.splitlines():
            print(f"        {line}")
        has_num = bool(re.search(r"\d{4,}", msg))
        print(f"      含四位以上数字: {'是 <- 边界可能直接可得' if has_num else '否'}")
        if re.search(r"[Uu][Bb]|overflow|memory|resource|limit", msg):
            found = (cfg, has_num)
            break

    print()
    if found:
        print(f"  -> 存在资源类失败，报错{'带' if found[1] else '不带'}数字。")
    else:
        print("  -> 探测配置都没触发资源失败；下面的二分仍可找边界。")

    if quick:
        print("\n--quick：跳过二分。")
        return 0

    # ---------------- Q3 ----------------
    print()
    print("=" * 66)
    print("Q3  只靠成功/失败，二分能不能夹出边界？（不读任何报错）")
    print("=" * 66)

    lad = [x for x in build_ladder() if x["bm"] <= M and x["bn"] <= M and x["bk"] <= M]
    n = len(lad)
    print(f"  梯子 {n} 个值（按 tile 体积排序，不含 num_stages）")
    print(f"  预计编译次数 ~ 2 + ceil(log2({n})) = {2 + (n-1).bit_length()}")
    print()

    compiles = 0

    def ok_only(i):
        nonlocal compiles
        compiles += 1
        ok, _, dt = attempt(lad[i], want_message=False)
        e = lad[i]
        print(f"    #{compiles:<2} {'OK  ' if ok else 'FAIL'}  "
              f"{e['bm']:>3}x{e['bn']:<3}x{e['bk']:<3}  体积序值 {e['v']:>7}  ({dt:.1f}s)")
        return ok

    lo, hi = 0, n - 1
    if not ok_only(lo):
        print("  最小的都编不过——梯子起点太高或环境有问题")
        return 1
    if ok_only(hi):
        print("  最大的都能编过——梯子终点太低，需要更大的 tile")
        return 1

    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok_only(mid):
            lo = mid
        else:
            hi = mid

    print()
    print("=" * 66)
    print(f"  编译次数        {compiles}")
    print(f"  能编过的最大     {lad[lo]['bm']}x{lad[lo]['bn']}x{lad[lo]['bk']}  "
          f"体积序值 {lad[lo]['v']}")
    print(f"  编不过的最小     {lad[hi]['bm']}x{lad[hi]['bn']}x{lad[hi]['bk']}  "
          f"体积序值 {lad[hi]['v']}")
    print(f"  夹逼区间         [{lad[lo]['v']}, {lad[hi]['v']})   "
          f"宽 {(lad[hi]['v'] - lad[lo]['v']) / lad[lo]['v'] * 100:.1f}%")
    print("  注：序值是元素数，不是字节；二分只需要它单调。")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main())
