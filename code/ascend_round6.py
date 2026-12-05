"""
昇腾 910B4 · 第六轮（最后一次）：attention 数值到底对不对

上一轮的问题：
  - kernel 里没除 √D，参考里有 → 解释了一半
  - 一验证，两种参考之间差 8.6，而 kernel 差 11.5 → 解释不成立

这一轮把三件事做对：
  1. kernel 里加上 1/√D 缩放，和参考对齐
  2. 指标换成平均相对误差 + 余弦相似度（最大绝对误差对尖峰分布不稳定）
  3. 同时跑一个 fp32 参考和 bf16 参考，看误差落在哪个量级

如果误差小 → attention 在昇腾上数值可用，第二大 kernel 族补上
如果误差大 → 说明昇腾的 attention 路径有数值问题，这本身是结论
"""

import torch, torch_npu                      # noqa: F811
import triton
import triton.language as tl                 # 模块级


@triton.jit
def _attn(q_ptr, k_ptr, v_ptr, o_ptr, M, D: tl.constexpr,
          SCALE: tl.constexpr,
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
        s = tl.dot(q, tl.trans(k)) * SCALE      # <- 这次有缩放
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
torch.manual_seed(0)
q = torch.randn(M, D, device=DEV, dtype=torch.bfloat16)
k = torch.randn(M, D, device=DEV, dtype=torch.bfloat16)
v = torch.randn(M, D, device=DEV, dtype=torch.bfloat16)
o = torch.empty(M, D, device=DEV, dtype=torch.float32)

# 参考：用与 kernel 完全一致的语义（先 bf16 矩阵乘、再缩放）
with torch.no_grad():
    s32 = (q.float() @ k.float().T) / (D ** 0.5)
    ref32 = torch.softmax(s32, dim=-1) @ v.float()          # 全 fp32 参考
    s16 = ((q @ k.T).float()) / (D ** 0.5)                  # bf16 乘完再转
    ref16 = torch.softmax(s16, dim=-1) @ v.float()          # 吃掉 bf16 乘法误差


def metrics(out, ref):
    d = (out - ref).abs()
    mae = d.mean().item() / ref.abs().mean().item()
    cos = torch.nn.functional.cosine_similarity(
        out.flatten().unsqueeze(0), ref.flatten().unsqueeze(0)).item()
    mx = d.max().item() / ref.abs().max().item()
    return mae, cos, mx


print(f"两个参考之间本身的差异：")
m, c, x = metrics(ref16, ref32)
print(f"  平均相对 {m:.3g}   余弦 {c:.6f}   最大相对 {x:.3g}")
print("  （这个数是地板，kernel 不可能比它更接近 ref32）")
print()

for bm, bn in [(64, 64), (128, 64)]:
    try:
        _attn[(M // bm,)](q, k, v, o, M, D, SCALE=0.125,
                          BLOCK_M=bm, BLOCK_N=bn)
        torch.npu.synchronize()
        mae32, cos32, mx32 = metrics(o, ref32)
        mae16, cos16, mx16 = metrics(o, ref16)
        print(f"BM={bm:<4} BN={bn:<4}")
        print(f"   vs 全 fp32 参考   平均相对 {mae32:.3g}   余弦 {cos32:.6f}   最大相对 {mx32:.3g}")
        print(f"   vs bf16 乘参考    平均相对 {mae16:.3g}   余弦 {cos16:.6f}   最大相对 {mx16:.3g}")
    except Exception as e:
        print(f"BM={bm:<4} BN={bn:<4}  失败: {str(e)[:100]}")

print()
print("判读：")
print("  余弦 > 0.999 且 平均相对误差在 1e-2 量级 → 数值可用")
print("  余弦 ~0.99 或更低、平均相对误差 > 0.1        → 数值有问题")
