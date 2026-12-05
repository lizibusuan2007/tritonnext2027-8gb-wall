"""
昇腾 910B4 · 第五轮（修正版）：attention

上一轮挂掉的根因：
    ValueError("arange's arguments must be of type tl.constexpr")
    rd = tl.arange(0, D)
D 是普通 int 参数，而 tl.arange 要求 constexpr 上界。
把 D 标成 tl.constexpr 就好——与 tl.trans / -inf 无关。

修正后：先跑原版（带 tl.trans），再跑绕开 trans 的版本，
两条都过就跟 torch.softmax 对精度，然后扫 BM/BN 找边界。
"""

import traceback

import torch, torch_npu                      # noqa: F811
import triton
import triton.language as tl                 # 模块级


@triton.jit
def _attn_a(q_ptr, k_ptr, v_ptr, o_ptr, M, D: tl.constexpr,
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


@triton.jit
def _attn_b(q_ptr, k_ptr, v_ptr, o_ptr, M, D: tl.constexpr,
            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    rm = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rd = tl.arange(0, D)
    q = tl.load(q_ptr + rm[:, None] * D + rd[None, :])
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
    m_i = tl.full((BLOCK_M,), -1e30, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for start in range(0, M, BLOCK_N):
        rn = start + tl.arange(0, BLOCK_N)
        kt = tl.load(k_ptr + rn[None, :] * D + rd[:, None])
        s = tl.dot(q, kt)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_ptr + rn[:, None] * D + rd[None, :])
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    tl.store(o_ptr + rm[:, None] * D + rd[None, :], acc / l_i[:, None])


M, D = 512, 64
DEV = "npu:0"
q = torch.randn(M, D, device=DEV, dtype=torch.bfloat16)
k = torch.randn(M, D, device=DEV, dtype=torch.bfloat16)
v = torch.randn(M, D, device=DEV, dtype=torch.bfloat16)
o = torch.empty(M, D, device=DEV, dtype=torch.float32)

with torch.no_grad():
    s = (q.float() @ k.float().T) / (D ** 0.5)
    ref = torch.softmax(s, dim=-1) @ v.float()


def check(tag, kern, bm, bn, tb=False):
    try:
        kern[(M // bm,)](q, k, v, o, M, D, BLOCK_M=bm, BLOCK_N=bn)
        torch.npu.synchronize()
        err = (o - ref).abs().max().item() / ref.abs().max().item()
        print(f"  {tag}  BM={bm:<4} BN={bn:<4}  编过并执行   相对误差 {err:.3g}")
        return True
    except Exception:
        print(f"  {tag}  BM={bm:<4} BN={bn:<4}  失败")
        if tb:
            tail = [ln for ln in traceback.format_exc().splitlines() if ln.strip()][-8:]
            for ln in tail:
                print(f"        {ln.strip()[:150]}")
        return False


print("=" * 74)
print("修正 D: tl.constexpr 之后")
print("=" * 74)
a_ok = check("A(tl.trans)", _attn_a, 64, 64, tb=True)
b_ok = check("B(no trans)", _attn_b, 64, 64, tb=True)

if a_ok or b_ok:
    print()
    print("  能跑通 -> 扫 BM/BN 找边界")
    kern, tag = (_attn_a, "A") if a_ok else (_attn_b, "B")
    for bm, bn in [(128, 64), (128, 128), (256, 128)]:
        check(tag, kern, bm, bn)
    print()
    print("  提示：attention 的两个 dot 会同时占用操作数与累加器，")
    print("  边界应当比同尺寸 GEMM 更早出现。")
else:
    print()
    print("  A、B 都失败，且报错不是 constexpr 问题 -> 不再猜")
print("=" * 74)
