#!/usr/bin/env python3
"""
Two-limit comparison figure.

Fourteen configurations that Triton rejected on sm_120 (limit 101,376 B) were
re-tested on an A100 (sm_80). Their required bytes came from Triton's own error
text on sm_120; the only thing that changed on A100 was the limit.

Everything to the right of a device's limit is infeasible there.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LIMIT_SM120 = 101_376   # 99 KiB, measured on RTX 5070 Laptop
LIMIT_SM80 = 166_912    # 163 KiB, probed on A100-PCIE-40GB

# (label, required_bytes, measured_on_a100)
ROWS = [
    ("attn 128x128 s4",   114_688, "ok"),
    ("gemm 256x64x64 s4", 122_880, "ok"),
    ("gemm 256x128x64 s4", 147_456, "ok"),
    ("gemm 256x256x32 s6", 163_840, "ok"),
    ("gemm 256x128x32 s8", 172_032, "OOR"),
    ("gemm 256x256x64 s4", 196_608, "OOR"),
    ("gemm 128x128x64 s8", 229_376, "OOR"),
    ("gemm 256x128x64 s6", 245_760, "OOR"),
    ("gemm 128x256x64 s6", 245_760, "OOR"),
    ("gemm 256x256x64 s6", 327_680, "OOR"),
]


def main():
    rows = sorted(ROWS, key=lambda r: r[1])
    labels = [r[0] for r in rows]
    reqs = [r[1] / 1024 for r in rows]
    colors = ["#2b6cb0" if r[2] == "ok" else "#b23a48" for r in rows]

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    y = range(len(rows))
    ax.barh(list(y), reqs, color=colors, height=0.62)

    for i, r in enumerate(rows):
        ax.text(r[1] / 1024 + 2, i, f"{r[1]:,} B", va="center", fontsize=7.5,
                color="#333")

    ax.axvline(LIMIT_SM120 / 1024, ls="--", c="#2f7d4f", lw=1.8)
    ax.axvline(LIMIT_SM80 / 1024, ls="--", c="#6b46c1", lw=1.8)
    ax.set_ylim(-0.7, len(rows) + 1.0)
    top = len(rows) + 0.15
    # 左侧标注向左、右侧标注向右，且抬到所有柱子之上，避免压住条形
    ax.text(LIMIT_SM120 / 1024 - 3, top, "sm_120\n99 KiB", ha="right",
            va="bottom", fontsize=8.5, color="#2f7d4f", fontweight="bold")
    ax.text(LIMIT_SM80 / 1024 + 3, top, "A100 (sm_80)\n163 KiB", ha="left",
            va="bottom", fontsize=8.5, color="#6b46c1", fontweight="bold")

    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("shared memory required (KiB)")
    ax.set_title("14 configurations (10 distinct footprints): 14 of 14 predictions held",
                 fontsize=10.5)
    ax.set_xlim(0, max(reqs) * 1.22)
    ax.grid(axis="x", alpha=0.22)

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#2b6cb0", label="ran on A100 (was rejected on sm_120)"),
        Patch(color="#b23a48", label="still rejected on A100"),
    ], fontsize=8, frameon=False, loc="lower right")

    fig.tight_layout()
    out = Path("figures/fig7_two_limits.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=520)
    plt.close(fig)
    print(f"→ {out.resolve()}")

    summary = {
        "limit_sm120_bytes": LIMIT_SM120,
        "limit_sm80_bytes": LIMIT_SM80,
        "ratio": round(LIMIT_SM80 / LIMIT_SM120, 3),
        "level": "footprint",
        "note": "rows are distinct footprints; w4/w8 variants share a footprint. "
                "See data/a100_result.json for the config-level record (14 rows).",
        "predictions_matched_configs": 14,
        "predictions_total_configs": 14,
        "flipped_configs": 6,
        "flipped_distinct_footprints": sum(1 for r in ROWS if r[2] == "ok"),
        "rows": [{"config": r[0], "required_bytes": r[1], "on_a100": r[2]} for r in ROWS],
    }
    p = Path("data/two_limits.json")
    p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {p.resolve()}")


if __name__ == "__main__":
    main()
