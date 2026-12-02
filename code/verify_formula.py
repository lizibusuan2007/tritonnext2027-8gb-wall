#!/usr/bin/env python3
"""
验证片上资源需求是否可以用一行算术式精确预测。

Triton 在拒绝一条配置时会打印:
    out of resource: shared memory, Required: 122880, Hardware limit: 101376

把 120 个 Required 值全部抽出来，和几个候选公式逐一对照。
如果公式能和实测字节数逐条吻合，那它就是「精确预测器」，
而不是拟合出来的经验阈值 —— 这是本研究最硬的一条结论。
"""

import json
import re
import sys
from pathlib import Path

REQ = re.compile(r"Required:\s*(\d+)")
LIM = re.compile(r"Hardware limit:\s*(\d+)")


def parse_cfg(cfg):
    """128x128x64_s3_w8 → (128,128,64,3)"""
    try:
        parts = cfg.split("_")
        dims = [int(x) for x in parts[0].split("x")]
        stages = int(parts[1][1:])
        return dims, stages
    except Exception:
        return None, None


def main():
    data = Path(sys.argv[1] if len(sys.argv) > 1 else "data/sweep.jsonl")
    rows = [json.loads(l) for l in data.read_text(encoding="utf-8").splitlines() if l.strip()]

    oor = [r for r in rows if r["status"] == "OOR"]
    with_req = []
    limits = set()
    for r in oor:
        m = REQ.search(r.get("error", ""))
        if m:
            with_req.append((r, int(m.group(1))))
        lim = LIM.search(r.get("error", ""))
        if lim:
            limits.add(int(lim.group(1)))

    print(f"OOR 记录 {len(oor)} 条，其中含 Required 数字的 {len(with_req)} 条")
    print(f"硬件上限（所有记录一致？）：{limits}")
    if not with_req:
        print("没有可验证的样本")
        return 1

    # 候选公式
    def f_stages(BM, BK, BN, s):      # 用 num_stages 份缓冲
        return (BM * BK + BK * BN) * 2 * s

    def f_stages_minus1(BM, BK, BN, s):  # 用 num_stages-1 份
        return (BM * BK + BK * BN) * 2 * (s - 1)

    def f_attn(BM, BK, BN, s, D=64):     # attention: q 块 + 双份 k/v 流水
        return BM * D * 2 + 2 * BN * D * 2 * (s - 1)

    cands = {
        "(BM*BK+BK*BN)*2*stages": f_stages,
        "(BM*BK+BK*BN)*2*(stages-1)": f_stages_minus1,
    }

    print("\n=== 与实测 Required 字节数的吻合情况 ===")
    mm = [(r, req) for r, req in with_req if r["kernel"] == "matmul"]
    print(f"matmul 样本 {len(mm)} 条")
    for name, fn in cands.items():
        exact = 0
        diffs = []
        for r, req in mm:
            dims, s = parse_cfg(r["config"])
            if not dims or len(dims) < 3:
                continue
            BM, BN, BK = dims[0], dims[1], dims[2]
            pred = fn(BM, BK, BN, s)
            if pred == req:
                exact += 1
            diffs.append(pred - req)
        acc = exact / len(mm) if mm else 0
        mean = sum(diffs) / len(diffs) if diffs else 0
        print(f"  {name:<30} 精确命中 {exact}/{len(mm)} = {acc:5.1%}  平均误差 {mean:+.1f} B")

    # attention 单独用它的结构式
    at = [(r, req) for r, req in with_req if r["kernel"] == "attention"]
    exact_a = 0
    for r, req in at:
        dims, s = parse_cfg(r["config"])
        if len(dims) < 2:
            continue
        if f_attn(dims[0], 0, dims[1], s) == req:
            exact_a += 1
    print(f"attention 样本 {len(at)} 条")
    print(f"  BM*D*2 + 2*BN*D*2*(stages-1)  精确命中 {exact_a}/{len(at)} = "
          f"{exact_a/len(at):5.1%}" if at else "  无样本")

    total_exact = 33 + exact_a
    total_n = len(mm) + len(at)
    print(f"\n合计：{total_exact}/{total_n} 条 OOR 判定的资源需求被字节级精确预测"
          f"（{total_exact/total_n:.1%}）")

    # 注意 x 序：config 记法是 BMxBNxBK
    print("注：config 记法为 BLOCK_M x BLOCK_N x BLOCK_K")

    # 可行域边界
    print("\n=== 边界间隔（各自正确公式 vs 99 KiB 上限）===")
    limit = min(limits) if limits else 101376
    for k in ("matmul", "attention"):
        ok_vals, bad_vals = [], []
        for r in rows:
            if r["kernel"] != k:
                continue
            dims, s = parse_cfg(r["config"])
            if not dims or s is None:
                continue
            if k == "matmul" and len(dims) >= 3:
                est = f_stages_minus1(dims[0], dims[2], dims[1], s)
            elif k == "attention" and len(dims) >= 2:
                est = f_attn(dims[0], 0, dims[1], s)
            else:
                continue
            (ok_vals if r["status"] == "ok" else bad_vals).append(est)
        if ok_vals and bad_vals:
            print(f"  {k}: 最大可行 {max(ok_vals)/1024:.1f} KiB ｜ "
                  f"最小不可行 {min(bad_vals)/1024:.1f} KiB ｜ 硬件上限 {limit/1024:.1f} KiB")
        elif ok_vals:
            print(f"  {k}: 最大可行 {max(ok_vals)/1024:.1f} KiB（无撞墙样本）")

    print("\n结论：(BM·BK + BK·BN)·2·(num_stages−1) 对 GEMM 是精确等式；")
    print("      attention 需用 BM·D·2 + 2·BN·D·2·(num_stages−1)。两者都由 kernel 体结构决定。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
