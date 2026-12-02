#!/usr/bin/env python3
"""
生成 2 页补充材料 PDF（A4，英文）。

注意：刻意只用 ASCII 字符。reportlab 的内置 Helvetica 不支持
"× − ≈ →" 这些字形，混用会变成黑方块——这是做 PDF 最常见的翻车点。
"""

import sys
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

FIG = Path("figures")
ACCENT = colors.HexColor("#1f4e79")
RULE = colors.HexColor("#b23a48")


def style_sheet():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold",
                                fontSize=15.5, leading=19, alignment=0,
                                textColor=ACCENT, spaceAfter=4),
        "author": ParagraphStyle("a", parent=ss["Normal"], fontName="Helvetica",
                                 fontSize=9.5, leading=13, textColor=colors.HexColor("#444"),
                                 spaceAfter=10),
        "h2": ParagraphStyle("h2", parent=ss["Normal"], fontName="Helvetica-Bold",
                             fontSize=11, leading=13, textColor=ACCENT,
                             spaceBefore=7, spaceAfter=3),
        "body": ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica",
                               fontSize=9.2, leading=13.2, alignment=4, spaceAfter=6),
        "cap": ParagraphStyle("c", parent=ss["Normal"], fontName="Helvetica-Oblique",
                              fontSize=8.2, leading=11, textColor=colors.HexColor("#555"),
                              spaceBefore=3, spaceAfter=8),
        "mono": ParagraphStyle("m", parent=ss["Normal"], fontName="Courier",
                               fontSize=8.6, leading=12.5, leftIndent=8,
                               textColor=colors.HexColor("#222"), spaceAfter=2),
        "bullet": ParagraphStyle("bu", parent=ss["Normal"], fontName="Helvetica",
                                 fontSize=9.2, leading=13.2, leftIndent=14,
                                 bulletIndent=4, spaceAfter=4),
    }


def fig(path, width, caption, st):
    p = Path(path)
    if not p.exists():
        print(f"  缺少图片: {p}")
        return []
    w, h = PILImage.open(p).size
    img = Image(str(p), width=width, height=width * h / w)
    return [img, Paragraph(caption, st["cap"])]


def build(out_path):
    st = style_sheet()
    doc = SimpleDocTemplate(str(out_path), pagesize=A4,
                            leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=15 * mm, bottomMargin=15 * mm,
                            title="Three Walls and a Silent Cliff",
                            author="Yichen Li")
    W = doc.width
    flow = []

    # ---------------- 第 1 页 ----------------
    flow.append(Paragraph(
        "Three Walls and a Silent Cliff: What Really Limits Triton Kernels "
        "on an 8 GB Laptop GPU", st["title"]))
    flow.append(Paragraph(
        "Yichen Li &nbsp;|&nbsp; Liaoning Police College &nbsp;|&nbsp; "
        "ORCID 0009-0008-0854-0147 &nbsp;|&nbsp; 19734105688@163.com", st["author"]))

    flow.append(Paragraph("Abstract", st["h2"]))
    flow.append(Paragraph(
        "Tuning guidance for Triton is almost entirely derived from 40-80 GB datacenter GPUs. "
        "We measure what actually constrains kernel-level work on one 8 GB consumer Blackwell "
        "laptop GPU (RTX 5070 Laptop, WSL2, Triton 3.6, PyTorch 2.11), across 369 configurations "
        "of four kernel families. We find three barriers of different character. The on-chip "
        "shared-memory wall (101,376 bytes) is hard and byte-exactly predictable: one line of "
        "arithmetic derived from the kernel body predicts all 42 out-of-resource decisions with "
        "zero error. The nominal 8 GiB VRAM wall is not a wall at all under WSL2 - we hold 14 GiB "
        "on a 7.96 GiB device before OOM. But crossing it is not free: measured copy bandwidth "
        "collapses from 345 to 11-33 GB/s with no error signal at all, so the failure surfaces as "
        "'this kernel is slow' rather than 'you ran out of memory'. No configuration in our sweep "
        "exhausted global memory. We release the harness and document the two calibration traps "
        "that produced 3x and 15% errors when ignored.", st["body"]))

    flow.append(Paragraph("Testbed and calibration", st["h2"]))
    data = [
        ["Device", "RTX 5070 Laptop GPU, 8151 MiB, sm_120 (12, 0)"],
        ["Software", "torch 2.11.0+cu128 / +cu130, triton 3.6.0, Python 3.14, Ubuntu 26.04 on WSL2"],
        ["Calibration", "L2 32 MiB; smem 99 KiB; bf16 38.5 TFLOPS (cuBLAS); bandwidth 325-345 GB/s"],
        ["Traps avoided", "L2 residency (1149 GB/s reported vs 345 physical); cold-clock baseline (-15%)"],
    ]
    t = Table(data, colWidths=[26 * mm, W - 26 * mm])
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (0, -1), "Helvetica-Bold", 8.4),
        ("FONT", (1, 0), (1, -1), "Helvetica", 8.4),
        ("TEXTCOLOR", (0, 0), (0, -1), ACCENT),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("LINEBELOW", (0, 0), (-1, -2), 0.25, colors.HexColor("#dddddd")),
    ]))
    flow.append(t)

    flow.append(Paragraph("The on-chip wall is exactly predictable", st["h2"]))
    flow.append(Paragraph(
        "For each kernel family, the shared-memory footprint follows from the kernel body. "
        "Two forms cover all 42 rejected configurations byte-exactly (mean error 0.0 B):",
        st["body"]))
    flow.append(Paragraph(
        "GEMM: &nbsp; SMEM = (BM*BK + BK*BN) * dtype_bytes * (num_stages - 1)", st["mono"]))
    flow.append(Paragraph(
        "Attention: &nbsp; SMEM = BM*D*2 + 2*BN*D*2 * (num_stages - 1)", st["mono"]))
    flow.append(Paragraph(
        "Replacing (num_stages - 1) with num_stages matches 0 of 33 GEMM cases and overestimates "
        "by 45,428 B on average: the -1 is Triton's actual buffer count, not a fitted constant. "
        "With the hardware limit of 101,376 B measured from Triton's own error text, feasibility "
        "is decided before compilation.", st["body"]))

    flow += fig(FIG / "fig1_feasibility_wall.png", W * 0.92,
                "Fig. 1 - Predicted on-chip footprint vs. outcome, 297 GEMM and attention "
                "configurations. Every feasible configuration falls left of the 99 KiB hardware "
                "limit; every out-of-resource decision falls right of it.", st)

    flow.append(Paragraph("Key numbers at a glance", st["h2"]))
    key = [
        ["Configurations measured", "369 across 4 kernel families (327 feasible, 42 out-of-resource, 0 OOM)"],
        ["Feasibility model", "42/42 decisions exact, mean error 0.0 B (two closed forms)"],
        ["Bandwidth, device-resident", "325-345 GB/s"],
        ["Bandwidth past free-memory zero", "11-33 GB/s, with no error signal"],
        ["Allocation before OOM", "14 GiB on a 7.96 GiB device"],
        ["Autotune vs. oracle", "-2.4%, -3.7%, +3.7% across three sizes: within run noise"],
    ]
    kt = Table(key, colWidths=[52 * mm, W - 52 * mm])
    kt.setStyle(TableStyle([
        ("FONT", (0, 0), (0, -1), "Helvetica-Bold", 8.0),
        ("FONT", (1, 0), (1, -1), "Helvetica", 8.0),
        ("TEXTCOLOR", (0, 0), (0, -1), ACCENT),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("LINEBELOW", (0, 0), (-1, -2), 0.25, colors.HexColor("#dddddd")),
    ]))
    flow.append(kt)

    flow.append(PageBreak())

    # ---------------- 第 2 页 ----------------
    flow.append(Paragraph("The VRAM wall is soft, and the cliff is silent", st["h2"]))
    flow.append(Paragraph(
        "No configuration in the sweep exhausted global memory (peak 768 MiB). Pushing further, "
        "the device accepts allocations far past its nominal capacity: 14 GiB is held on a "
        "7.96 GiB device before OOM. The cost is not an error but a collapse in bandwidth, "
        "measured block by block while the allocation grew.", st["body"]))

    flow += fig(FIG / "fig5_silent_cliff.png", W * 0.86,
                "Fig. 2 - Copy bandwidth while holding an increasing amount on an 8 GiB device. "
                "The cliff begins when free memory reaches zero (~7 GiB), before the nominal "
                "limit, and settles at 11-33 GB/s. No error is raised at any point.", st)

    flow.append(Paragraph("Where the 8 GiB actually binds", st["h2"]))
    flow.append(Paragraph(
        "For a two-projection MLP (hidden = 4096), peak memory rises from 456 MiB at 16k tokens "
        "to 6,216 MiB at 262k tokens; 524k tokens raises OOM. Single-kernel tuning never "
        "approaches this, which is why the nominal capacity is the wrong thing to tune against.",
        st["body"]))

    flow.append(Paragraph("Autotune is not the problem", st["h2"]))
    flow.append(Paragraph(
        "Comparing Triton's autotuner against the measured oracle over 76 configurations: "
        "autotune is 2.4% faster at 1024^3, 3.7% faster at 2048^3, and 3.7% slower at 4096^3 - "
        "all within run-to-run noise. Its real cost is 8-18 s of search and opacity: rejected "
        "candidates are dropped silently, so the feasible set cannot be audited. Our formulas "
        "make that set visible before compilation.", st["body"]))

    flow.append(Paragraph("Contributions", st["h2"]))
    for b in [
        "A decomposition of 'is small memory the bottleneck?' into three barriers of different "
        "nature - on-chip, nominal capacity, and a silent bandwidth cliff - each quantified.",
        "Byte-exact feasibility models for GEMM and attention, each derived from the kernel body, "
        "matching 42 of 42 out-of-resource decisions with zero error.",
        "Quantified evidence of silent oversubscription on WSL2: 14 GiB held on a 7.96 GiB "
        "device, and a 10-30x bandwidth collapse with no error signal.",
        "A reproducible harness (369 configurations, raw data, plotting and analysis scripts) "
        "plus documentation of two calibration traps that cause 3x and 15% measurement errors.",
    ]:
        flow.append(Paragraph(b, st["bullet"], bulletText="\u2022"))

    flow.append(Paragraph("Availability", st["h2"]))
    flow.append(Paragraph(
        "All scripts, raw measurement records and figure-generation code are released with this "
        "abstract. Reproducing every figure requires only a single consumer GPU and the two "
        "environment tiers tested here (CUDA 12.8 and 13.0); both pass all six capability probes.",
        st["body"]))

    doc.build(flow)
    print(f"PDF written: {Path(out_path).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(build(sys.argv[1] if len(sys.argv) > 1 else "supplement.pdf"))
