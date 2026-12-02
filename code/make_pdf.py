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
                               fontSize=9.0, leading=12.6, alignment=4, spaceAfter=4),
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
                            title="Three Walls and a Silent Cliff: An Architecture-Independent "
                                  "Feasibility Model for Triton Kernel Configurations",
                            author="Yichen Li")
    W = doc.width
    flow = []

    # ---------------- 第 1 页 ----------------
    flow.append(Paragraph(
        "Three Walls and a Silent Cliff: An Architecture-Independent Feasibility "
        "Model for Triton Kernel Configurations", st["title"]))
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
    flow.append(Paragraph(
        "No configuration in the sweep exhausted global memory (peak 768 MiB). Pushing further, "
        "the device accepts allocations far past its nominal capacity: 14 GiB is held on a "
        "7.96 GiB device before OOM. The cost is not an error but a collapse in bandwidth - from "
        "345 to 11-33 GB/s, an order of magnitude, with nothing raised - measured block by block "
        "while the allocation grew. The cliff starts when free memory reaches zero, before the "
        "nominal limit. In realistic MLP shapes (hidden = 4096, two projections) the binding "
        "point is 262k tokens.", st["body"]))

    flow.append(Paragraph("One number replaced: the model transfers", st["h2"]))
    flow.append(Paragraph(
        "The model's only device-specific input is the limit Triton prints. On sm_120 that is "
        "101,376 B; on an A100 (sm_80) it is 166,912 B. Substituting that single number, and "
        "without refitting anything, we predicted the fate of 14 configurations that Triton had "
        "rejected on sm_120 - before touching the machine. All 14 predictions held. The eight "
        "that remained infeasible on the A100 reported exactly the same required footprint as on "
        "sm_120, byte for byte, from the second device's own error text; the six that fit there "
        "compiled and ran unchanged. The two configurations nearest the boundary miss it by 0.6% "
        "and 3%, which makes this a boundary test rather than a margin.", st["body"]))
    flow += fig(FIG / "fig7_two_limits.png", W * 0.70,
                "Fig. 2 - Fourteen configurations rejected on sm_120 (10 distinct footprints; "
                "w4/w8 variants share one), re-tested on an A100. Footprints for the eight still "
                "rejected were re-read from the A100's own error text and matched byte for byte; "
                "the two dashed lines are the measured limits.", st)

    flow.append(Paragraph("Extending the table", st["h2"]))
    flow.append(Paragraph(
        "Because the limit is printed by Triton itself, measuring it on an unfamiliar accelerator "
        "takes one deliberately oversized launch:", st["body"]))
    flow.append(Paragraph(
        "try: kernel[(1,)](..., BLOCK_M=256, BLOCK_N=256, BLOCK_K=64, num_stages=6)", st["mono"]))
    flow.append(Paragraph(
        "except Exception as e: print(e)   # -> 'Hardware limit: 166912'", st["mono"]))
    tbl = [
        ["devices", "limit (B)", "source", "validated"],
        ["sm_120, RTX 5070 Laptop", "101,376", "error text", "42/42 rejections, 297/297 classification"],
        ["sm_80, A100-PCIE-40GB", "166,912", "error text", "14/14 held-out predictions"],
        ["your accelerator", "?", "one launch", "-"],
    ]
    t2 = Table(tbl, colWidths=[42 * mm, 20 * mm, 22 * mm, W - 84 * mm])
    t2.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.0),
        ("FONT", (0, 1), (-1, -1), "Helvetica", 8.0),
        ("TEXTCOLOR", (0, 0), (-1, 0), ACCENT),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("LINEBELOW", (0, 0), (-1, -2), 0.25, colors.HexColor("#dddddd")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3f8")),
    ]))
    flow.append(Spacer(1, 4))
    flow.append(t2)

    flow.append(Paragraph("Contributions", st["h2"]))
    for b in [
        "Three barriers of different nature - on-chip, nominal capacity, and a silent bandwidth "
        "cliff - each quantified.",
        "Byte-exact feasibility models for GEMM and attention, matching 42/42 rejections; held "
        "out on an A100, 14/14 predictions held and six rejected configurations ran.",
        "Silent oversubscription on WSL2: 14 GiB held on a 7.96 GiB device, with a 10-30x "
        "bandwidth collapse and no error signal.",
        "A reproducible harness (369 configurations, raw data, scripts) plus two calibration "
        "traps that cause 3x and 15% errors.",
    ]:
        flow.append(Paragraph(b, st["bullet"], bulletText="\u2022"))

    flow.append(Paragraph("Availability", st["h2"]))
    flow.append(Paragraph(
        "All scripts, raw data and figure code are released under DOI 10.5281/zenodo.24745888 "
        "(https://github.com/lizibusuan2007/tritonnext2027-8gb-wall, SHA256SUMS at the root). "
        "Reproducing every figure needs one consumer GPU. Both CUDA tiers tested here (12.8 and "
        "13.0) pass all six capability probes.", st["body"]))

    doc.build(flow)
    print(f"PDF written: {Path(out_path).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(build(sys.argv[1] if len(sys.argv) > 1 else "supplement.pdf"))
