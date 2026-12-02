#!/usr/bin/env python3
"""
把 sweep.jsonl 变成海报上的数字。

产出：
  1. 每个 kernel / 规模下的可行配置比例（两堵墙各砍掉多少）
  2. 每个规模的最优配置（oracle 参照）
  3. 可行性解析判据的拟合与准确率（precision / recall on OOR）
  4. 若跳过不可行配置，能省下多少编译时间

用法:
    python analyze.py --data data/sweep.jsonl --out data/summary.md
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

# 每个 kernel 的片上资源估算（单位 KiB）
DTYPE_BYTES = {"matmul": 2, "attention": 2, "softmax": 4, "vec_add": 4}


def est_smem_kib(rec: dict):
    """估算一条配置的片上共享内存需求；无法建模的返回 None"""
    cfg = rec.get("config", "")
    k = rec.get("kernel")
    try:
        if k == "matmul":
            # 例 128x128x64_s3_w8 → BM BN BK _ s<stages> _ w<warps>
            parts = cfg.split("_")
            bm, bn, bk = (int(x) for x in parts[0].split("x"))
            stages = int(parts[1][1:])
            return (bm * bk + bk * bn) * DTYPE_BYTES["matmul"] * stages / 1024.0
        if k == "attention":
            # 例 64x64_s2_w8
            parts = cfg.split("_")
            bm, bn = (int(x) for x in parts[0].split("x"))
            stages = int(parts[1][1:])
            D = 64
            return (bn * D + bm * D) * DTYPE_BYTES["attention"] * stages / 1024.0
    except Exception:
        return None
    return None


def load(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def best_threshold(samples, higher_means_oor=True):
    """
    samples: [(est, is_oor)]
    找一个阈值，使「est > 阈值 判为 OOR」的准确率最高。
    返回 (thr, accuracy, precision, recall, tp, fp, fn, tn)
    """
    if not samples:
        return None
    vals = sorted({s[0] for s in samples})
    # 候选阈值取相邻值中点 + 两端
    cands = [vals[0] - 1e-6]
    cands += [(vals[i] + vals[i + 1]) / 2 for i in range(len(vals) - 1)]
    cands.append(vals[-1] + 1e-6)

    best = None
    for thr in cands:
        tp = fp = fn = tn = 0
        for est, is_oor in samples:
            pred = est > thr if higher_means_oor else est < thr
            if pred and is_oor:
                tp += 1
            elif pred and not is_oor:
                fp += 1
            elif not pred and is_oor:
                fn += 1
            else:
                tn += 1
        n = tp + fp + fn + tn
        acc = (tp + tn) / n if n else 0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        key = (acc, prec)
        if best is None or key > best[0]:
            best = (key, thr, acc, prec, rec, tp, fp, fn, tn)
    _, thr, acc, prec, rec, tp, fp, fn, tn = best
    return thr, acc, prec, rec, tp, fp, fn, tn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sweep.jsonl")
    ap.add_argument("--out", default="data/summary.md")
    args = ap.parse_args()

    rows = load(args.data)
    if not rows:
        print("没有数据")
        return 1

    # 只分析非 quick 数据（quick 的网格不成矩阵）
    full = [r for r in rows if not r.get("quick", False)]
    use = full if full else rows
    print(f"载入 {len(rows)} 条，分析 {len(use)} 条（{'完整网格' if full else '仅 quick 数据'}）")

    by_kernel = defaultdict(list)
    for r in use:
        by_kernel[r["kernel"]].append(r)

    lines = []
    lines.append("# 扫描结果摘要\n")
    lines.append(f"数据量：{len(use)} 条\n")

    # ---- 1. 总体可行率 ----
    lines.append("\n## 1 两堵墙各砍掉多少\n")
    lines.append("| kernel | 配置数 | ok | OOR(片上) | OOM(全局) | ERR | 可行率 |")
    lines.append("|---|---|---|---|---|---|---|")
    for k, rs in sorted(by_kernel.items()):
        n = len(rs)
        cnt = defaultdict(int)
        for r in rs:
            cnt[r["status"]] += 1
        ok = cnt["ok"]
        lines.append(
            f"| {k} | {n} | {ok} | {cnt['OOR']} | {cnt['OOM']} | {cnt['ERR']} | {ok / n:.1%} |"
        )

    # ---- 2. 每个规模的最优配置 ----
    lines.append("\n## 2 每个规模的最优配置（oracle 参照）\n")
    lines.append("| kernel | shape | 最优配置 | 指标 | 峰值显存 MiB |")
    lines.append("|---|---|---|---|---|")
    for k, rs in sorted(by_kernel.items()):
        per_shape = defaultdict(list)
        for r in rs:
            if r["status"] == "ok" and "metric_value" in r:
                per_shape[r["shape"]].append(r)
        for shape, cands in per_shape.items():
            b = max(cands, key=lambda x: x["metric_value"])
            lines.append(
                f"| {k} | {shape} | {b['config']} | {b['metric_value']} {b['metric']} "
                f"| {b['peak_mib']:.0f} |"
            )

    # ---- 3. 可行性判据 ----
    lines.append("\n## 3 可行性解析判据的准确率\n")
    lines.append("判据形式：`est_smem = (BM·BK + BK·BN)·dtype·stages`（attention 用 `(BN·D + BM·D)·dtype·stages`）")
    lines.append("若 `est_smem > S*` 则预测为 OOR。下表给出使准确率最高的 S*。\n")
    lines.append("| kernel | S* (KiB) | 准确率 | OOR precision | OOR recall | TP/FP/FN/TN |")
    lines.append("|---|---|---|---|---|---|")

    fitted = {}
    for k in ("matmul", "attention"):
        samples = []
        for r in by_kernel.get(k, []):
            est = est_smem_kib(r)
            if est is None or r["status"] not in ("ok", "OOR"):
                continue
            samples.append((est, r["status"] == "OOR"))
        res = best_threshold(samples)
        if not res:
            lines.append(f"| {k} | - | - | - | - | 无样本 |")
            continue
        thr, acc, prec, rec, tp, fp, fn, tn = res
        fitted[k] = thr
        lines.append(
            f"| {k} | {thr:.1f} | {acc:.1%} | {prec:.1%} | {rec:.1%} | {tp}/{fp}/{fn}/{tn} |"
        )

    # ---- 4. 省下的编译时间 ----
    lines.append("\n## 4 若提前跳过不可行配置，能省多少编译时间\n")
    total_wall = sum(r.get("wall_s", 0) for r in use)
    oor_wall = sum(r.get("wall_s", 0) for r in use if r["status"] == "OOR")
    n_oor = sum(1 for r in use if r["status"] == "OOR")
    if total_wall <= 0:
        lines.append("- 没有 `wall_s` 字段（可能是旧数据），本节跳过。重新跑 sweep.py 即可补上。\n")
    else:
        lines.append(
            f"- 全部配置的编译+运行墙钟时间：**{total_wall:.1f} s**\n"
            f"- 其中花在不可行（OOR）配置上的：**{oor_wall:.1f} s**（{n_oor} 条，"
            f"占 {oor_wall / total_wall:.1%}）\n"
            f"- 也就是说，一条准确的判据能省掉约 **{oor_wall:.0f} 秒**的等待，"
            f"占整个调参过程的 {oor_wall / total_wall:.1%}\n"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n→ {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
