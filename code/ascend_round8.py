"""
昇腾 910B4 · 第八轮：看报错原文到底长什么样

第七轮用严格正则没匹配上，说明我对报错格式的假设是错的。
这一轮不猜格式，只打印三类失败各自的原始文本（最后 500 字），
看清 requires / available 到底是怎么写的。
"""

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


def show(bm, bn, bk, note):
    print("\n" + "=" * 90)
    print(f"{bm}x{bn}x{bk}   {note}")
    print("=" * 90)
    try:
        _mm[(M // bm, M // bn)](a, b, c, M, M, M,
                                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk)
        torch.npu.synchronize()
        print("  通过（预期失败）")
        return
    except Exception as e:
        msg = str(e)
    print(f"  字符串总长: {len(msg)} 字符")
    print("  ---- 最后 500 字符 ----")
    print(msg[-500:])
    print("  ---- 完 ----")


show(256, 256, 16,   "累加器超（cc overflow）")
show(32,  512, 256,  "操作数超（另一种报错）")
show(512, 512, 64,   "两者都超")
print()
print("=" * 90)
print("重点看：available 那个数在这种报错里写没写、怎么写的")
print("=" * 90)
