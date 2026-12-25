# Compiler-Reported On-Chip Budgets Predict the Feasibility of Four Triton Kernel Templates Across Three Vendors

Artifact for the IEEE CAL submission and the TritonNext 2027 Poster 15,
*Three Walls and a Silent Cliff*.

**Author:** Yichen Li, Liaoning Police College — ORCID [0009-0008-0854-0147](https://orcid.org/0009-0008-0854-0147)  
**Concept DOI:** [10.5281/zenodo.24745887](https://doi.org/10.5281/zenodo.24745887)  
**Code:** <https://github.com/lizibusuan2007/tritonnext2027-8gb-wall>

## Release state

- `v1.6.0` (commit `59d1b39`, 17 Dec 2026) is the data snapshot cited by the submitted CAL manuscript and the submission manifest.
- The current `main` is the **reconciled release**: it keeps the later v1.4.0 corrections (A100 record, feasible-region evidence, corrected bandwidth numbers), merges the v1.5/v1.6 MTT and second-Ascend-session records, and fixes documentation that lagged behind the data. It is tagged `v1.6.1` (25 Dec 2026).
- `SHA256SUMS` covers every tracked file except itself. Run `sha256sum -c SHA256SUMS` from the repository root.
- The A100 script `code/a100_prediction_test.py` was not in the v1.6.0 snapshot; it was restored on `main` from the v1.4.0 line and is also supplied separately with the submission.

The predictive claim is the **on-chip budget**. Device-memory behavior and the bandwidth cliff are measured context from the poster; they are not part of the closed-form feasibility rule and the final CAL Letter does not model them.

## What is claimed

| Setting | Evidence |
|---|---|
| RTX 5070 Laptop, sm_120 | 369 configurations: 54 elementwise, 18 reduction, 237 GEMM, 60 attention. 327 compiled and ran; 42 were refused; none ran out of device memory. |
| GEMM + attention closed forms (NVIDIA) | 297 in-scope configurations = 255 that ran + 42 rejected. The forms reproduce the compiler-reported requirement byte for byte for all 42 rejections and make no classification error on the 297 cases. |
| Lower-bound caveat | Among 84 compiled configurations with recorded shared-memory allocations, 69 equal the prediction and 15 exceed it (largest gap 20,480 B). This is an empirical criterion, not a theorem; the form is a lower bound in the feasible region. |
| A100-PCIE-40GB, sm_80 | Changing only the budget (101,376 B -> 166,912 B) predicted all 14 held-out laptop-refused configurations; six then compiled and ran. |
| Ascend 910B4 | Three budgets: 131,072 B accumulator (cc), 524,288 B operand circular buffer (cbuf), 196,608 B unified buffer (ub); fixed two-deep operand ring. 25 held-out + 38 sweep = 63 pre-registered temporal-validation GEMM predictions, all in agreement. This is not an independent out-of-sample claim; an earlier Ascend session (33 shapes + 8 held-out) is not counted because its raw log and 33-shape list were lost. |
| MTT S4000 | 369 sweep configurations all compile, including the 42 refused on the laptop. 16-bit GEMM is 2*max(a,b); fp32 GEMM is a+b (seven tiles measured); 16-bit attention is 4*BM*max(BN,D); fp32 attention is untested. At the boundary, the compiler reports 73,728 B, but `muFuncSetAttribute` accepts at most 73,472 B; eight distinct fp32 tiles that require exactly 73,728 B compile and then fail at launch. The largest requirement observed to run is 69,632 B. |

Not claimed: necessity of the rule in general, an Ascend attention model, or an fp32-attention model. Elementwise 2–4-input forms cost 4 B per input array per element (8, 12, 16 B per element); a one-input copy is bounded by 6 B per element and its store term is not resolved. For softmax the reported 196,640 B = 6*32,768 + 32: the 32 B offset is a single-boundary calibration constant, not a derived structural constant.

## Two other walls (poster context only)

In a separate oversubscription probe the WSL2 device held up to 14 GiB on a 7.96 GiB GPU. With zero free memory, copy bandwidth falls from about 301–303 GB/s to 11.6–17.4 GB/s (17–26× slower) before an OOM at 14 GiB; no error is raised in the slow zone. These observations motivate the poster's "silent cliff"; they are not used by the feasibility rule or by the CAL model.

| memory held | copy bandwidth (GB/s) |
|---|---:|
| 2–5 GiB | 300.9–303.2 |
| 6 GiB | 176.3 |
| 7 GiB (free = 0) | 15.0 |
| 8–13 GiB | 11.6–17.4 |
| 14 GiB | OOM |

## Repository layout

```text
code/            NVIDIA sweep and analysis; code/mtt_probes/ for MTT
data/            raw JSON/JSONL records: NVIDIA, A100, ascend2/, mtt/
data/feasible_region.jsonl   84-row allocation check (69 exact, 15 lower)
figures/         print-resolution figures
results/         saved console outputs
tritonnext2027_supplement.pdf  artifact supplement
environment.txt, environment-mtt.txt
```

Key entry points: `code/sweep.py`, `code/verify_formula.py`,
`code/feasible_region_check.py`, `code/a100_prediction_test.py`,
`data/ascend2/ascend2_probe.py`, `code/mtt_probes/02_sweep.py`,
`code/mtt_probes/05_replay42.py`, and `code/mtt_probes/08_deep.py`.
The detailed command list and number-to-record map are in
`cal2027/supplement_manifest.md` in the submission package.

## Reproducing (NVIDIA sweep)

Tested on WSL2 Ubuntu 26.04, Python 3.14.4, PyTorch 2.11.0+cu128,
Triton 3.6.0, RTX 5070 Laptop GPU (sm_120).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install triton numpy matplotlib reportlab pymupdf

python code/calibrate.py
python code/e1_probe.py --label "mine"
python code/sweep.py --out data/sweep.jsonl
python code/verify_formula.py data/sweep.jsonl
python code/plot.py data/sweep.jsonl figures
```

Expected: 327 feasible / 42 out-of-resource / 0 OOM over 369 configurations;
`verify_formula.py` reports 42/42 exact. Raw records are append-only JSONL.
Timings use `do_bench` medians with L2 flushing; absolute paths were sanitized
(`<home>`), never measured values.

## Citing and license

See `CITATION.cff`. Cite the concept DOI rather than a commit hash. Code is MIT
(`LICENSE`); data and figures are CC BY 4.0 (`LICENSE-data`).

## Data notes that matter

- The v1.6.0 **tag** is retained unchanged for the manuscript's citation record. This `main` includes the complementary v1.4.0 files and two evidence files (`data/feasible_region.jsonl`, `code/feasible_region_check.py`) that the submission manifest referenced but the tagged snapshot lacked; see `v1.6.1`.
- `data/ascend_final.md` is the earlier Ascend session and is kept only as a historical record; it is not counted in the final validation. The pre-registered result is in `data/ascend2/RESULTS.md`.
- Reported limits are compiler-reported bytes, not vendor datasheet values. The v1.6.0 and v1.6.1 tags have the same raw measurements; v1.6.1 only reconciles files and documentation.
