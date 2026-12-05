"""
昇腾 910B4 · 第三轮：把模型的三个假设各打一枪

A. 预算是"字节"还是"元素"？
   同一个形状 128x256x256，bf16 时操作数 393,216 B（过），fp32 时翻倍到 786,432 B（该失败）。
   如果 fp32 真的失败、并报出 6,291,456 bits，就证明预算按字节算。
   再加一个 128x128x256：bf16 时 262,144 B（过），fp32 时正好 524,288 B（该擦着边过）。

B. num_stages 到底有没有用？
   拿一个本来就超预算的配置（256x64x512），用 stages=2/4/8 各跑一次，
   比较报错里的 requires —— 如果三次一模一样，说明它确实被忽略，我们的"固定 2 缓冲"成立。

C. 累加器约束是不是 fp32 专属？
   把累加器换成 fp16，再测 256x256x128（fp32 时因累加器 262,144 B 超预算而失败）。
   如果 fp16 能过，就证明限制的是 fp32 累加器本身。
"""

import re
import torch, torch_npu                      # noqa: F811
import triton
import triton.language as tl                 # 模块级


@triton.jit
def _mm(a_ptr, b_ptr, c_ptr, M, N, K,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        ACC16: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    if ACC16:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float16)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptr + rm[:, None] * K + (rk[None, :] + k))
        b = tl.load(b_ptr + (rk[:, None] + k) * N + rn[None, :])
        if ACC16:
            acc += tl.dot(a, b, out_dtype=tl.float16)
        else:
            acc += tl.dot(a, b)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc)


M = 512
DEV = "npu:0"


def tensors(dtype):
    a = torch.randn(M, M, device=DEV, dtype=dtype)
    b = torch.randn(M, M, device=DEV, dtype=dtype)
    c = torch.empty(M, M, device=DEV, dtype=torch.float32)
    return a, b, c


def run(a, b, c, bm, bn, bk, stages=None, acc16=False):
    try:
        cache = getattr(_mm, "device_caches", None)
        if cache is not None:
            try:
                cache.clear()
            except Exception:
                pass
        kw = dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, ACC16=acc16)
        if stages is not None:
            kw["num_stages"] = stages
        _mm[(M // bm, M // bn)](a, b, c, M, M, M, **kw)
        torch.npu.synchronize()
        return True, ""
    except Exception as e:
        return False, str(e)


def required_bits(msg):
    m = re.search(r"requires\s+(\d+)\s+bits", msg)
    return int(m.group(1)) if m else None


print("=" * 72)
print("A. 预算是字节还是元素？（同形状，换 dtype）")
print("=" * 72)

for dt, name, eb in ((torch.bfloat16, "bf16", 2), (torch.float32, "fp32", 4)):
    a, b, c = tensors(dt)
    for bm, bn, bk in [(128, 256, 256), (128, 128, 256)]:
        ops = 2 * (bm * bk + bk * bn) * eb
        pred = ops <= 524288
        ok, msg = run(a, b, c, bm, bn, bk)
        rb = required_bits(msg)
        print(f"  {name}  {bm}x{bn}x{bk}  操作数 {ops:>7} B  "
              f"预测 {'可行' if pred else '被拒'}  实际 {'可行' if ok else '被拒'}  "
              f"{'OK' if pred == ok else 'MISMATCH'}"
              + (f"   requires {rb:,} bits" if rb else ""))
    del a, b, c
    torch.npu.empty_cache()

print()
print("=" * 72)
print("B. num_stages 有没有用？（同一个超预算配置，换 stages）")
print("=" * 72)
a, b, c = tensors(torch.bfloat16)
seen = []
for s in (1, 2, 4, 8):
    ok, msg = run(a, b, c, 256, 64, 512, stages=s)
    rb = required_bits(msg)
    seen.append(rb)
    print(f"  num_stages={s}  {'可行' if ok else '被拒'}  requires {rb:,} bits" if rb
          else f"  num_stages={s}  {'可行' if ok else '被拒'}")
print(f"  → 四次 requires 是否相同: {'相同，stages 被忽略' if len(set(seen)) == 1 else '不同 ' + str(seen)}")

print()
print("=" * 72)
print("C. 累加器约束是 fp32 专属吗？（换成 fp16 累加器）")
print("=" * 72)
for acc16 in (False, True):
    for bm, bn, bk in [(256, 256, 128), (256, 256, 16)]:
        acc_b = bm * bn * (2 if acc16 else 4)
        pred = acc_b <= 131072
        ok, msg = run(a, b, c, bm, bn, bk, acc16=acc16)
        rb = required_bits(msg)
        print(f"  {'fp16' if acc16 else 'fp32'} 累加器  {bm}x{bn}x{bk}  "
              f"累加器 {acc_b:>7} B  预测 {'可行' if pred else '被拒'}  "
              f"实际 {'可行' if ok else '被拒'}  {'OK' if pred == ok else 'MISMATCH'}"
              + (f"   requires {rb:,} bits" if rb else ""))
print("=" * 72)
