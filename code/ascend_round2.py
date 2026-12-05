"""
昇腾 910B4 · 第二轮：把两条约束分开 + 留出预测

上半场（约束分离）
  已知两条：① 每维 <= 256   ② fp32 累加器 BM*BN <= 32768
  如果这两条真的独立，那"违反哪条"应该体现在报错类型上：
    - 只有累加器超   → 应该是 cc overflow，且 requires = BM*BN*4*8 bits
    - 只有维度超     → 应该是另一种报错（或 required 小到不可能是原因）
  各挑两个干净的样本，把完整报错抓下来比对。

下半场（留出验证）
  用上半场推出的规则去预测 10 个没测过的形状，再看实际。
  这是昇腾版的 held-out，和海报上 A100 那个 14/14 是同一件事。
"""

import re
import torch, torch_npu                      # noqa: F811  (torch_npu 注册 npu 后端)
import triton
import triton.language as tl                 # 必须在模块级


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

AVAIL_BITS = 1048576


def run(bm, bn, bk):
    """返回 (ok, 完整报错文本)。"""
    try:
        cache = getattr(_mm, "device_caches", None)
        if cache is not None:
            try:
                cache.clear()
            except Exception:
                pass
        _mm[(M // bm, M // bn)](a, b, c, M, M, M,
                                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk)
        torch.npu.synchronize()
        return True, ""
    except Exception as e:
        return False, str(e)


print("=" * 70)
print("A. 把两条约束用报错类型分开")
print("=" * 70)

cases = [
    (256, 256, 16,   "只有累加器超（dims 全 <=256）"),
    (256, 256, 128,  "只有累加器超（同上，另一形状）"),
    (32,  512, 256,  "只有维度超（累加器 16384，远低）"),
    (512, 32,  256,  "只有维度超（同上）"),
    (128, 256, 1024, "只有维度超（bk=1024）"),
]

for bm, bn, bk, why in cases:
    ok, msg = run(bm, bn, bk)
    tag = f"{bm}x{bn}x{bk}"
    print(f"\n--- {tag}  累加器 {bm*bn}   {why}")
    if ok:
        print("    结果: 编过（与预期不符，需重新推导）")
        continue
    pred = bm * bn * 4 * 8
    m = re.search(r"requires\s+(\d+)\s+bits\s+while\s+(\d+)\s+bits", msg)
    kind = "cc overflow（累加器）" if "cc overflow" in msg else "其他类型"
    print(f"    结果: 失败   报错类型: {kind}")
    if m:
        got = int(m.group(1))
        verdict = "✓ 与 BM*BN*4*8 完全一致" if got == pred else f"✗ 预测 {pred}"
        print(f"    requires = {got:,} bits   （BM*BN*4*8 = {pred:,}）  {verdict}")
    else:
        first = [ln for ln in msg.strip().splitlines() if ln.strip()][:2]
        for ln in first:
            print(f"    | {ln.strip()[:150]}")

print()
print("=" * 70)
print("B. 留出验证：用规则预测 10 个没测过的形状")
print("=" * 70)
print("  规则: 可编过  <=>  max(BM,BN,BK) <= 256  且  BM*BN <= 32768")
print()

heldout = [
    (256, 128, 64),
    (128, 128, 128),
    (64,  64,  64),
    (256, 64,  256),
    (64,  256, 128),
    (256, 256, 32),
    (512, 128, 64),
    (128, 512, 64),
    (64,  128, 1024),
    (64,  512, 32),
]

hit = 0
for bm, bn, bk in heldout:
    dim_ok = max(bm, bn, bk) <= 256
    acc_ok = bm * bn <= 32768
    pred = dim_ok and acc_ok
    ok, _ = run(bm, bn, bk)
    mark = "✓" if pred == ok else "✗"
    if pred == ok:
        hit += 1
    reason = ("维度超" if not dim_ok else "") + (" 累加器超" if not acc_ok else "")
    print(f"  {bm:>3}x{bn:<3}x{bk:<4} 累加器 {bm*bn:>6}  "
          f"预测 {'可行' if pred else '被拒'}  实际 {'可行' if ok else '被拒'}  {mark}  {reason}")

print()
print(f"  命中 {hit}/{len(heldout)}")
print("=" * 70)
