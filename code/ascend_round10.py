"""
昇腾 910B4 · 第十轮（真正的最后一轮）：无 dot 的 kernel 撞什么墙？

我们的模型（cc 128 KiB / cbuf 512 KiB）都是从含 tl.dot 的 GEMM 推出来的。
如果它真的只描述 dot 相关的资源，那么**不含 dot 的 kernel** 应该：

  预测：撞的是第三套预算（ub），报错关键词不是 cc / cbuf

这是对模型边界的一个可证伪的预测。两个 kernel：

  A. elementwise  c = a + b          （纯 vector，无 dot、无累加器）
  B. softmax      reduce over 一维   （有归约，但仍无 dot）

各扫 BLOCK 从 1K 到 256K，看在哪一档失败、报什么词。
"""

import re

import torch, torch_npu                      # noqa: F811
import triton
import triton.language as tl                 # 模块级


@triton.jit
def _add(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < n
    x = tl.load(x_ptr + off, mask=m)
    y = tl.load(y_ptr + off, mask=m)
    tl.store(o_ptr + off, x + y, mask=m)


@triton.jit
def _softmax_row(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    off = tl.arange(0, BLOCK)
    m = off < n
    x = tl.load(x_ptr + row * n + off, mask=m, other=-1e30)
    x = x - tl.max(x)
    e = tl.exp(x)
    s = tl.sum(e)
    tl.store(o_ptr + row * n + off, e / s, mask=m)


N = 1 << 20
DEV = "npu:0"
x = torch.randn(N, device=DEV, dtype=torch.bfloat16)
y = torch.randn(N, device=DEV, dtype=torch.bfloat16)
o = torch.empty(N, device=DEV, dtype=torch.float32)

KEY = re.compile(r"(cc overflow|cbuf overflow|ub overflow|local memory limit)")


def classify(msg):
    m = KEY.search(msg)
    if m:
        return m.group(1)
    if "overflow" in msg:
        return "overflow（未分类）"
    return "其他错误"


print("=" * 80)
print("A. elementwise  c = a + b   （无 dot）")
print("=" * 80)
for blk in (1 << 10, 1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20):
    try:
        _add[(triton.cdiv(N, blk),)](x, y, o, N, BLOCK=blk)
        torch.npu.synchronize()
        err = (o - (x.float() + y.float())).abs().max().item()
        print(f"  BLOCK={blk:<8} 通过   最大误差 {err:.3g}")
    except Exception as e:
        msg = str(e)
        print(f"  BLOCK={blk:<8} 失败   类型: {classify(msg)}")
        line = [ln for ln in msg.splitlines() if "overflow" in ln or "limit" in ln]
        if line:
            print(f"        {line[0].strip()[:170]}")

print()
print("=" * 80)
print("B. softmax（归约，仍无 dot）")
print("=" * 80)
R = 512
n = 1024
xs = torch.randn(R, n, device=DEV, dtype=torch.bfloat16)
os_ = torch.empty(R, n, device=DEV, dtype=torch.float32)
ref = torch.softmax(xs.float(), dim=-1)
for blk in (1024, 2048, 4096, 8192, 16384, 32768):
    try:
        _softmax_row[(R,)](xs, os_, n, BLOCK=blk)
        torch.npu.synchronize()
        err = (os_ - ref).abs().max().item()
        print(f"  BLOCK={blk:<8} 通过   softmax 最大误差 {err:.3g}")
    except Exception as e:
        msg = str(e)
        print(f"  BLOCK={blk:<8} 失败   类型: {classify(msg)}")
        line = [ln for ln in msg.splitlines() if "overflow" in ln or "limit" in ln]
        if line:
            print(f"        {line[0].strip()[:170]}")

print()
print("=" * 80)
print("判读：如果这两个 kernel 的报错关键词不是 cc / cbuf，")
print("      就证明我们的双约束模型只适用于含 dot 的 kernel——这是模型的边界，不是缺陷。")
print("=" * 80)
