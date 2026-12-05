"""
昇腾 910B4 · 第九轮（收尾）：最终模型的留出验证

最终模型（从 33 个已测点拟合，其中 512 KiB 与 128 KiB 都已从报错直接读到）：

    可编过  <=>  BM*BN*4 <= 131072              (cc overflow,   128 KiB)
             且  2*(BM*BK + BK*BN)*2 <= 524288  (cbuf overflow, 512 KiB)

下面 8 个配置**一个都没测过**，先用规则预测，再实测，看命中几个。
三组专门卡边界：刚刚超、刚刚不超、以及只违反其中一条的。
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

ACC, OPS = 131072, 524288

CASES = [
    (64,  256, 512,  "只超 cbuf"),
    (32,  256, 512,  "只超 cbuf"),
    (128, 64,  1024, "只超 cbuf"),
    (512, 512, 8,    "只超 cc"),
    (64,  128, 512,  "都不超（cbuf 393,216）"),
    (256, 64,  64,   "都不超（很小）"),
    (32,  32,  512,  "都不超（cbuf 131,072）"),
    (256, 128, 64,   "都不超（cbuf 98,304，cc 恰满）"),
]

print("=" * 88)
print("留出验证：8 个从未测过的配置")
print("=" * 88)

hit = 0
for bm, bn, bk, note in CASES:
    acc = bm * bn * 4
    ops = 2 * (bm * bk + bk * bn) * 2
    pred = acc <= ACC and ops <= OPS
    try:
        _mm[(M // bm, M // bn)](a, b, c, M, M, M,
                                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk)
        torch.npu.synchronize()
        actual = True
    except Exception:
        actual = False
    ok = (pred == actual)
    hit += ok
    print(f"  {bm:>3}x{bn:<3}x{bk:<4}  cc {acc:>8}  cbuf {ops:>9}  "
          f"预测 {'可行' if pred else '被拒'}  实际 {'可行' if actual else '被拒'}  "
          f"{'OK' if ok else 'MISMATCH'}   {note}")

print()
print(f"  命中 {hit}/8")
print()
print("  判读：8/8 → 规则在这 8 个新配置上零例外，是真正的 out-of-sample")
print("       <8  → 模型仍有漏洞，必须在海报上写清楚是拟合而非预测")
print("=" * 88)
