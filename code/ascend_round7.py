"""
昇腾 910B4 · 第七轮：把"到底有几套预算"对齐

前六轮只解析了报错里的 requires，从没系统记录 "while N bits available" 的 N。
而这轮要回答的是：昇腾到底有几个独立的可用预算？各自多大？谁在什么时候触发？

做法：拿 6 个已知会失败的配置（分属不同类别），把报错里的
  requires / available / 报错措辞
三者一起打出来，横向对比。
"""

import re
import traceback

import torch, torch_npu                      # noqa: F811
import triton
import triton.language as tl                 # 模块级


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


M = 512
DEV = "npu:0"
a = torch.randn(M, M, device=DEV, dtype=torch.bfloat16)
b = torch.randn(M, M, device=DEV, dtype=torch.bfloat16)
c = torch.empty(M, M, device=DEV, dtype=torch.float32)

PAT = re.compile(r"requires\s+(\d+)\s+bits\s+while\s+(\d+)\s+bits\s+available")


def probe(bm, bn, bk, note):
    try:
        _mm[(M // bm, M // bn)](a, b, c, M, M, M,
                                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk)
        torch.npu.synchronize()
        print(f"  {bm:>3}x{bn:<3}x{bk:<4}  通过          {note}")
        return
    except Exception as e:
        msg = str(e)
    req = avail = None
    m = PAT.search(msg)
    if m:
        req, avail = int(m.group(1)), int(m.group(2))

    if "cc overflow" in msg:
        kind = "cc overflow"
    elif "ub overflow" in msg:
        kind = "ub overflow"
    else:
        kind = "其他"

    if req:
        print(f"  {bm:>3}x{bn:<3}x{bk:<4}  {kind:<13} requires {req:>11,}  "
              f"available {avail:>11,} ({avail//1024:>4} KiB)   {note}")
    else:
        print(f"  {bm:>3}x{bn:<3}x{bk:<4}  {kind:<13} 报错里没有 requires/available  {note}")


print("=" * 96)
print("六个失败配置，横向对齐 requires 与 available")
print("=" * 96)
probe(256, 256, 16,   "累加器 65536×4 = 262,144 B")
probe(256, 256, 128,  "累加器同上")
probe(32,  512, 256,  "操作数 2·139264·2 = 557,056 B")
probe(128, 256, 1024, "操作数 2·393216·2 = 1,572,864 B")
probe(256, 64,  512,  "操作数 2·163840·2 = 655,360 B")
probe(512, 512, 64,   "累加器 512·512·4 = 1,048,576 B")

print()
print("=" * 96)
print("对照：这些是**通过**的，说明预算至少不小于它们的需求")
print("=" * 96)
probe(128, 128, 512,  "操作数 2·131072·2 = 524,288 B（通过 → 预算 ≥ 512 KiB）")
probe(128, 256, 256,  "操作数 2·98304·2 = 393,216 B")

print()
print("=" * 96)
print("判读")
print("=" * 96)
print("  如果 cc overflow 一律报 1,048,576，而 ub overflow 报别的数，")
print("  就说明两套预算各自独立，报错措辞可区分。")
print("  如果同一措辞下 available 也在变，说明还有别的因素，模型要再改。")
print("=" * 96)
