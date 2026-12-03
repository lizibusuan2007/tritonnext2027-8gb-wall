#!/usr/bin/env python3
"""
出图：把扫描数据变成海报上的四张图。

  fig1_feasibility_wall.png  片上资源墙：est_smem vs 生存状态（判据可视化）
  fig2_perf_vs_smem.png      在存活配置里，性能怎么随 est_smem 走
  fig3_global_wall.png       全局显存墙：峰值显存 vs 问题规模
  fig4_time_wasted.png       浪费在不可行配置上的编译时间

图注用英文（WSL 无中文字体，中文会变方块；海报也是英文）。
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DT = {"matmul": 2, "attention": 2}


def load(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def est_smem_kib(rec):
    """
    已验证的片上需求公式（见 verify_formula.py，42/42 字节级精确）：
      GEMM      (BM·BK + BK·BN) · dtype · (num_stages − 1)
      Attention BM·D·2 + 2 · BN·D·2 · (num_stages − 1)
    """
    cfg = rec.get("config", "")
    k = rec.get("kernel")
    try:
        if k in DT:
            parts = cfg.split("_")
            dims = [int(x) for x in parts[0].split("x")]
            bm, bn = dims[0], dims[1]
            stages = int(parts[1][1:])
            if k == "matmul":
                bk = dims[2]
                return (bm * bk + bk * bn) * DT[k] * (stages - 1) / 1024.0
            d = 64
            return (bm * d * 2 + 2 * bn * d * 2 * (stages - 1)) / 1024.0
    except Exception:
        return None
    return None


def fig1(rows, out):
    """片上资源墙：横轴 est_smem，纵轴状态分道，看判据是否可分"""
    kernels = [k for k in ("matmul", "attention") if any(r["kernel"] == k for r in rows)]
    if not kernels:
        return False
    fig, axes = plt.subplots(1, len(kernels), figsize=(11, 4), squeeze=False)
    for ax, k in zip(axes[0], kernels):
        pts = [(est_smem_kib(r), r) for r in rows if r["kernel"] == k]
        pts = [(e, r) for e, r in pts if e is not None and r["status"] in ("ok", "OOR")]
        ok = [(e, r) for e, r in pts if r["status"] == "ok"]
        bad = [(e, r) for e, r in pts if r["status"] == "OOR"]
        if ok:
            ax.scatter([e for e, _ in ok], [r.get("metric_value", 0) for _, r in ok],
                       c="#2b7a4b", s=38, label="feasible (ok)", alpha=0.8, edgecolors="none")
        if bad:
            ax.scatter([e for e, _ in bad], [0] * len(bad),
                       c="#b23a48", s=60, marker="x", label="out of resources", alpha=0.9)
        # 硬件上限：Triton 报错文本里实测得到的 101376 B，42/42 条记录一致
        limit_kib = 101376 / 1024
        ax.axvline(limit_kib, ls="--", c="#333", lw=1.2)
        ax.text(limit_kib + 3, ax.get_ylim()[1] * 0.45, f"hw limit {limit_kib:.0f} KiB",
                fontsize=8, color="#333", rotation=90, va="center")
        ax.set_xlabel("predicted on-chip footprint (KiB)")
        ax.set_ylabel("TFLOPS" if k != "vec_add" else "GB/s")
        ax.set_title(f"{k}: feasible iff prediction < limit")
        ax.legend(fontsize=8, frameon=False)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return True


def fig2(rows, out):
    """matmul：性能随 est_smem 变化，标出墙的位置"""
    mm = [r for r in rows if r["kernel"] == "matmul" and r["status"] == "ok"]
    if not mm:
        return False
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    shapes = sorted({r["shape"] for r in mm}, key=lambda s: int(s.split("^")[0]))
    cmap = plt.get_cmap("viridis")
    for i, s in enumerate(shapes):
        pts = [(est_smem_kib(r), r["metric_value"]) for r in mm if r["shape"] == s]
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", ms=4, lw=1.2,
                color=cmap(i / max(1, len(shapes) - 1)), label=s)
    ax.set_xlabel("estimated on-chip footprint (KiB)")
    ax.set_ylabel("TFLOPS (bf16)")
    ax.set_title("matmul: throughput vs. tile footprint")
    ax.legend(title="M=N=K", fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return True


def fig3(rows, out):
    """全局显存墙：峰值显存 vs 规模"""
    pts = defaultdict(list)
    for r in rows:
        if r["status"] == "ok" and r.get("peak_mib"):
            pts[r["kernel"]].append((r["shape"], r["peak_mib"]))
    if not pts:
        return False
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for k, v in pts.items():
        agg = defaultdict(float)
        for s, p in v:
            agg[s] = max(agg[s], p)
        xs = sorted(agg, key=lambda s: agg[s])
        ax.plot(range(len(xs)), [agg[s] for s in xs], "o-", label=k)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels(xs, rotation=45, ha="right", fontsize=7)
    ax.axhline(8 * 1024, ls="--", c="#b23a48", lw=1.2)
    ax.text(0, 8 * 1024 * 0.96, " 8 GiB device limit", color="#b23a48", fontsize=9, va="top")
    ax.set_ylabel("peak allocated memory (MiB)")
    ax.set_title("global memory wall")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return True


def fig4(rows, out):
    """编译时间有多少花在不可行配置上"""
    agg = defaultdict(lambda: defaultdict(float))
    for r in rows:
        agg[r["kernel"]][r["status"]] += r.get("wall_s", 0)
    if not agg:
        return False
    kernels = list(agg)
    ok = [agg[k].get("ok", 0) for k in kernels]
    oor = [agg[k].get("OOR", 0) for k in kernels]
    other = [agg[k].get("ERR", 0) + agg[k].get("OOM", 0) for k in kernels]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.bar(kernels, ok, label="feasible", color="#2b7a4b")
    ax.bar(kernels, oor, bottom=ok, label="out of resources", color="#b23a48")
    ax.bar(kernels, other, bottom=np.add(ok, oor), label="other errors", color="#8a8f98")
    ax.set_ylabel("wall-clock spent (s)")
    ax.set_title("tuning time spent on infeasible configs")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return True


def fig5(out, cliff_path="data/oversub_cliff.jsonl"):
    """W3 静默悬崖：持有量 vs 带宽。全片不报错，只掉速。"""
    p = Path(cliff_path)
    if not p.exists():
        return False
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = [r for r in rows if r.get("status") == "ok" and r.get("gbs")]
    oom = [r for r in rows if r.get("status") == "OOM"]
    if not ok:
        return False

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot([r["held_gib"] for r in ok], [r["gbs"] for r in ok],
            "o-", color="#b23a48", lw=1.6, ms=5, label="measured copy bandwidth")
    nominal = 7.96
    ax.axvline(nominal, ls="--", c="gray", lw=1.2)
    ax.text(nominal + 0.1, max(r["gbs"] for r in ok) * 0.55,
            f"nominal {nominal:.1f} GiB", fontsize=9, color="gray")

    # 悬崖起点
    pre = [r for r in ok if r["gbs"] > 100]
    if pre:
        edge = max(pre, key=lambda r: r["held_gib"])
        ax.axvline(edge["held_gib"], ls=":", c="#2b7a4b", lw=1.2)
        ax.annotate(f"free hits 0 → {edge['held_gib']:.1f} GiB",
                    xy=(edge["held_gib"], edge["gbs"]),
                    xytext=(edge["held_gib"] - 4.2, edge["gbs"] * 0.72),
                    fontsize=8, color="#2b7a4b",
                    arrowprops=dict(arrowstyle="->", color="#2b7a4b", lw=1))

    if oom:
        ax.axvline(oom[0]["held_gib"], ls="--", c="#333", lw=1.2)
        ax.text(oom[0]["held_gib"] - 0.1, 200, "OOM", fontsize=9,
                color="#333", ha="right")

    ax.set_xlabel("memory held on an 8 GiB device (GiB)")
    ax.set_ylabel("copy bandwidth (GB/s)")
    # 比值从数据算，不写死。阈值取 250：平台约 300 GB/s，
    # 6 GiB 那点 176 GB/s 已在崩塌过程中，不能算作崖前。
    pre = [r for r in ok if r["gbs"] > 250]
    post = [r for r in ok if r["gbs"] <= 100]
    if pre and post:
        hi = max(r["gbs"] for r in pre) / min(r["gbs"] for r in post)
        lo = min(r["gbs"] for r in pre) / max(r["gbs"] for r in post)
        ax.set_title(f"the silent cliff: {lo:.0f}\u2013{hi:.0f}\u00d7 slower, no error")
    else:
        ax.set_title("the silent cliff: no error raised")
    ax.legend(fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0.02, 0.02))
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=640)
    plt.close(fig)
    return True


def fig6(out, path="data/global_wall.jsonl"):
    """全局显存墙：真实推理形状下显存随规模增长"""
    p = Path(path)
    if not p.exists():
        return False
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    mlp = [r for r in rows if r.get("case") == "mlp" and r.get("peak_mib")]
    if not mlp:
        return False
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    xs = [int(r["shape"].split("=")[1]) for r in mlp]
    ys = [r["peak_mib"] for r in mlp]
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ax.plot([xs[i] for i in order], [ys[i] for i in order], "o-",
            color="#2b5d8a", lw=1.6, ms=5, label="MLP activation peak")
    ax.axhline(7.96 * 1024, ls="--", c="#b23a48", lw=1.2)
    ax.text(min(xs), 7.96 * 1024 * 0.94, "  nominal 8 GiB",
            color="#b23a48", fontsize=9, va="top")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("tokens (hidden = 4096, two projections)")
    ax.set_ylabel("peak allocated memory (MiB)")
    ax.set_title("where 8 GiB actually binds: 2.6e5 tokens")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return True


def main():
    data = sys.argv[1] if len(sys.argv) > 1 else "data/sweep.jsonl"
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures")
    outdir.mkdir(parents=True, exist_ok=True)
    rows = load(data)
    # 优先用完整网格
    full = [r for r in rows if not r.get("quick", False)]
    use = full if full else rows
    print(f"{len(rows)} rows loaded, plotting {len(use)}")

    jobs = [
        (fig1, "fig1_feasibility_wall.png"),
        (fig2, "fig2_perf_vs_smem.png"),
        (fig3, "fig3_global_wall.png"),
        (fig4, "fig4_time_wasted.png"),
    ]
    made = []
    for fn, name in jobs:
        try:
            if fn(use, outdir / name):
                made.append(name)
                print(f"  ✓ {name}")
            else:
                print(f"  - {name}: 数据不足，跳过")
        except Exception as e:
            print(f"  ✗ {name}: {type(e).__name__}: {e}")

    # 这两张不依赖 sweep，单独出
    for fn, name in [(fig5, "fig5_silent_cliff.png"), (fig6, "fig6_global_wall.png")]:
        try:
            if fn(outdir / name):
                made.append(name)
                print(f"  ✓ {name}")
            else:
                print(f"  - {name}: 数据不足，跳过")
        except Exception as e:
            print(f"  ✗ {name}: {type(e).__name__}: {e}")

    print(f"\n产出 {len(made)} 张 → {outdir.resolve()}")


if __name__ == "__main__":
    main()
