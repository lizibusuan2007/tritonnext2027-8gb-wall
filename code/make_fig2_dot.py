#!/usr/bin/env python3
"""
Fig 2（点图版）：14 个在 sm_120 上被拒的配置，换到 A100 之后的命运。

原版是横向条形图，14 个配置名挤在左侧，A0 上要凑近才读得清。
改成点图后：横轴只有"占用 KiB"一个量，两条竖线是两块的墙，
每个点落在哪一区就决定它的结果——一眼能看完，不需要读数字。
"""

from pathlib import Path

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

DATA = Path("data/a100_result.json")
OUT = Path("figures/fig7_two_limits.png")

LIM_SM120 = 101376 / 1024     # 99 KiB
LIM_SM80 = 166912 / 1024      # 163 KiB

INK = "#12212e"
MUTED = "#5b6773"
GREEN = "#2f7d4f"
RED = "#b23a48"


def main():
    rows = json.loads(DATA.read_text(encoding="utf-8"))["rows"]
    rows.sort(key=lambda r: (r["required_bytes"], r["kernel"]))

    y = list(range(len(rows)))
    kib = [r["required_bytes"] / 1024 for r in rows]
    ok = [r["measured"] == "ok" for r in rows]

    fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=520)

    # 三个区间：两块墙把它切成三段
    ax.axvspan(88, LIM_SM120, color="#eef1f5", zorder=0)
    ax.axvspan(LIM_SM120, LIM_SM80, color="#dfeee2", zorder=0)
    ax.axvspan(LIM_SM80, 340, color="#f7e4e6", zorder=0)

    # 区间自解释：不读数字也知道每段什么意思
    yz = -1.05
    ax.text((LIM_SM120 + LIM_SM80) / 2, yz, "fits the A100 only",
            ha="center", va="center", fontsize=7.5, color=GREEN, style="italic")
    ax.text((LIM_SM80 + 340) / 2, yz, "too big for both",
            ha="center", va="center", fontsize=7.5, color=RED, style="italic")

    for lim, label, sub in [(LIM_SM120, "99 KiB", "laptop limit (sm_120)"),
                            (LIM_SM80, "163 KiB", "A100 limit (sm_80)")]:
        ax.axvline(lim, color=INK, ls="--", lw=1.8, zorder=3)
        ax.text(lim, len(rows) - 0.35, f" {label}", va="bottom", ha="left",
                fontsize=10, color=INK, fontweight="bold")

    # 点：形状=kernel，颜色=结果
    for yi, xi, is_ok, r in zip(y, kib, ok, rows):
        marker = "o" if r["kernel"] == "gemm" else "^"
        color = GREEN if is_ok else RED
        ax.scatter(xi, yi, s=150, marker=marker, c=color, edgecolors="white",
                   linewidths=1.2, zorder=4)

    ax.set_yticks(y)
    ax.set_yticklabels([r["config"].replace("_", " ") for r in rows], fontsize=9)
    ax.set_ylim(-1.4, len(rows) - 0.2)
    ax.set_xlim(88, 340)
    ax.set_xlabel("shared memory required (KiB)", fontsize=10.5)
    ax.set_ylabel("")

    ax.set_title("14 configurations rejected on the laptop, re-tested on an A100",
                 fontsize=12.5, color=INK, pad=34)
    # 结论放在标题下方，不占绘图区
    ax.text(0.5, 1.028,
            "6 of 14 ran on the A100  ·  8 still rejected  ·  every outcome predicted before the machine was touched",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=9.5, color=MUTED)
    ax.grid(axis="x", alpha=0.25, ls=":")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)

    handles = [
        Line2D([], [], marker="o", ls="", color=MUTED, ms=7, label="GEMM"),
        Line2D([], [], marker="^", ls="", color=MUTED, ms=7, label="attention"),
        Line2D([], [], marker="o", ls="", color=GREEN, ms=7, label="ran on A100"),
        Line2D([], [], marker="o", ls="", color=RED, ms=7, label="still rejected"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8.5, frameon=False,
              ncol=2, handletextpad=0.4, columnspacing=1.2, borderaxespad=0.6)

    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print("written:", OUT)
    print(f"  rows={len(rows)}  ok={sum(ok)}  oor={len(ok)-sum(ok)}")
    print(f"  limits: {LIM_SM120:.0f} / {LIM_SM80:.0f} KiB")


if __name__ == "__main__":
    main()
