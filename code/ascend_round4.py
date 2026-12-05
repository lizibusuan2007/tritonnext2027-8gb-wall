"""
昇腾 910B4 · 第四轮：正确性 / fp16 / attention

A. 正确性
   前面三轮只看"编不编得过"，从没验证算出来的数对不对。
   如果 ok 的配置算错了，那我们测的就不是"可行性"。
   对照 torch.matmul 算最大相对误差。

B. fp16 端到端
   bf16 和 fp16 都是 2 字节，按模型两者预算应该完全一样。
   顺便验证 fp16 能不能正确计算。

C. attention 能不能编
   海报覆盖 4 类 kernel，但昇腾上只测过 GEMM。
   拿一个双 dot 的 attention 试一下：能编就找它的边界，不能编也是一个结论。
"""

import sys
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


@triton.jit
def _attn(q_ptr, k_ptr, v_ptr, o_ptr, M, D,
          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    rm = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rd = tl.arange(0, D)
    q = tl.load(q_ptr + rm[:, None] * D + rd[None, :])
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for start in range(0, M, BLOCK_N):
        rn = start + tl.arange(0, BLOCK_N)
        k = tl.load(k_ptr + rn[:, None] * D + rd[None, :])
        s = tl.dot(q, tl.trans(k))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_ptr + rn[:, None] * D + rd[None, :])
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    tl.store(o_ptr + rm[:, None] * D + rd[None, :], acc / l_i[:, None])


M = 512
DEV = "npu:0"
print("=" * 72)
print("A. 正确性（对照 torch.matmul）")
print("=" * 72)

for dt, name in ((torch.bfloat16, "bf16"), (torch.float32, "fp32")):
    a = torch.randn(M, M, device=DEV, dtype=dt)
    b = torch.randn(M, M, device=DEV, dtype=dt)
    c = torch.empty(M, M, device=DEV, dtype=torch.float32)
    ref = (a.float() @ b.float())
    for bm, bn, bk in [(128, 256, 256), (64, 64, 64)]:
        try:
            _mm[(M // bm, M // bn)](a, b, c, M, M, M,
                                    BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk)
            torch.npu.synchronize()
            err = (c - ref).abs().max().item()
            scale = ref.abs().max().item()
            print(f"  {name}  {bm}x{bn}x{bk}  最大绝对误差 {err:.4g}"
                  f"  相对 {err/scale:.3g}")
        except Exception as e:
            print(f"  {name}  {bm}x{bn}x{bk}  失败: {str(e)[:80]}")
    del a, b, c, ref
    torch.npu.empty_cache()

print()
print("=" * 72)
print("B. fp16 端到端")
print("=" * 72)
a = torch.randn(M, M, device=DEV, dtype=torch.float16)
b = torch.randn(M, M, device=DEV, dtype=torch.float16)
c = torch.empty(M, M, device=DEV, dtype=torch.float32)
ref = a.float() @ b.float()
for bm, bn, bk in [(128, 256, 256), (128, 128, 256)]:
    ops = 2 * (bm * bk + bk * bn) * 2
    pred = ops <= 524288 and bm * bn * 4 <= 131072
    try:
        _mm[(M // bm, M // bn)](a, b, c, M, M, M,
                                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk)
        torch.npu.synchronize()
        err = (c - ref).abs().max().item() / ref.abs().max().item()
        print(f"  fp16  {bm}x{bn}x{bk}  操作数 {ops} B  预测 {'可行' if pred else '被拒'}"
              f"  实际 可行  相对误差 {err:.3g}")
    except Exception:
        print(f"  fp16  {bm}x{bn}x{bk}  操作数 {ops} B  预测 {'可行' if pred else '被拒'}"
              f"  实际 被拒")
del a, b, c, ref
torch.npu.empty_cache()

print()
print("=" * 72)
print("C. attention 能不能编")
print("=" * 72)
D = 64
q = torch.randn(M, D, device=DEV, dtype=torch.bfloat16)
k = torch.randn(M, D, device=DEV, dtype=torch.bfloat16)
v = torch.randn(M, D, device=DEV, dtype=torch.bfloat16)
o = torch.empty(M, D, device=DEV, dtype=torch.float32)
for bm, bn in [(64, 64), (128, 64), (128, 128), (256, 128)]:
    try:
        _attn[(M // bm,)](q, k, v, o, M, D, BLOCK_M=bm, BLOCK_N=bn)
        torch.npu.synchronize()
        print(f"  BM={bm:<4} BN={bn:<4} 编过并执行  输出前3行均值 "
              f"{o[:3].mean().item():.4f}")
    except Exception as e:
        first = [ln for ln in str(e).strip().splitlines() if ln.strip()][:2]
        print(f"  BM={bm:<4} BN={bn:<4} 失败")
        for ln in first:
            print(f"        {ln.strip()[:140]}")
print("=" * 72)
