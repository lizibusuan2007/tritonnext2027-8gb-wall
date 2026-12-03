#!/usr/bin/env python3
"""
Fig 1（归一化版）：横轴 = 预测片上占用 ÷ 设备上限，墙固定在 1.0。

原图横轴是绝对值 (KiB, 0–300)，绝大多数点挤在左侧 1/3，墙在 99 处缺乏视觉冲击。
归一化后两个 kernel family 共用同一坐标含义，墙是一条竖线，"可行全在左、被拒全在右"
一眼可读。
"""

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LIMIT = 101376.0          # sm_120 实测上限 (B) = 99 KiB
FIG = Path("figures")

GREEN = "#2f7d4f"
RED = "#b23a48"
INK = "#12212e"
MUTED = "#5b6773"


def parse(s):
    nums = [int(x) for x in re.findall(r"\d+", s)]
    return nums


def gemm_footprint(cfg):
    bm, bn, bk, s, w = parse(cfg)
    return (bm * bk + bk * bn) * 2 * (s - 1)


def attn_footprint(cfg, d):
    bm, bn, s, w = parse(cfg)
    return bm * d * 2 + 2 * bn * d * 2 * (s - 1)


def main():
    rows = [json.loads(l) for l in open("data/sweep.jsonl") if l.strip()]

    groups = {"matmul": {"ok": ([], []), "OOR": ([], [])},
              "attention": {"ok": ([], []), "OOR": ([], [])}}

    for r in rows:
        k = r["kernel"]
        if k not in groups:
            continue
        if k == "matmul":
            pred = gemm_footprint(r["config"])
        else:
            d = int(re.findall(r"d(\d+)", r["shape"])[0])
            pred = attn_footprint(r["config"], d)
        x = pred / LIMIT
        if r["status"] == "ok":
            y = r.get("metric_value")
            if y is None:
                continue
            groups[k]["ok"][0].append(x)
            groups[k]["ok"][1].append(y)
        else:
            # 被拒配置从未运行，没有吞吐：放在图底部的独立条带里
            groups[k]["OOR"][0].append(x)
            groups[k]["OOR"][1].append(-1.4)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.1), dpi=820, sharey=True)
    titles = {"matmul": "GEMM", "attention": "attention"}

    for ax, k in zip(axes, ("matmul", "attention")):
        okx, oky = groups[k]["ok"]
        bx, by = groups[k]["OOR"]
        ax.scatter(okx, oky, s=42, c=GREEN, marker="o", alpha=0.75,
                   edgecolors="none", label="feasible (ok)")
        ax.scatter(bx, by, s=95, c=RED, marker="x", linewidths=2.0,
                   label="out of resources (never ran)")
        ax.axvline(1.0, color=INK, ls="--", lw=1.6)
        ax.axhline(-0.55, color=MUTED, lw=0.8, ls=":")
        ax.set_ylim(-2.0, (max(oky) if oky else 10) * 1.14)
        # 竖线标注：x 用数据坐标，y 用轴坐标，避免越界
        ax.text(1.03, 0.93, "limit = 1.0", transform=ax.get_xaxis_transform(),
                va="top", ha="left", fontsize=8.5, color=INK)
        n_ok, n_bad = len(okx), len(bx)
        ax.set_title(f"{titles[k]}: {n_ok} feasible · {n_bad} rejected", fontsize=11,
                     color=INK)
        ax.set_xlabel("predicted footprint  ÷  device limit", fontsize=9.5)
        ax.set_xlim(0, 3.6)
        ax.grid(alpha=0.22, ls=":")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    axes[0].set_ylabel("throughput (TFLOPS)", fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, loc="upper right", fontsize=8.2, frameon=False,
                   handletextpad=0.5, borderaxespad=0.6)
    fig.tight_layout()
    out = FIG / "fig1_feasibility_norm.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("written:", out, "| limit =", LIMIT, "B")

    # 统计口径自检
    tot_ok = sum(len(groups[k]["ok"][0]) for k in groups)
    tot_bad = sum(len(groups[k]["OOR"][0]) for k in groups)
    print(f"  GEMM+attention: {tot_ok + tot_bad} configs = {tot_ok} feasible + {tot_bad} rejected")


if __name__ == "__main__":
    main()
