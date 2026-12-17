# Pre-registration — Ascend 910B4 re-measurement

Written 2026-12-18, before the session. Nothing in this file was computed from data
taken in the session it announces. The predictions below are the paper's, carried in
unchanged.

## Why this session exists

1. The 33 GEMM shapes of the first Ascend session were never archived. `data/ascend_final.md`
   records the budgets, the criterion and the eight held-out configurations, but says
   explicitly that the raw per-shape log is not archived. This session re-measures a GEMM
   set under the same protocol so the raw records exist.
2. The held-out set was n = 8 (Table 5). This session adds 25 configurations whose
   predictions are fixed in this file.
3. The attention kernel was characterised only by its compile boundary (BM=128, BN=64
   compiles; 128×128 does not) and by numerical agreement. This session adds an exploratory
   3×3×3 grid in (BM, BN, D).
4. The elementwise / softmax boundaries were reported as unit costs (12 B/element,
   6 B/element + 32 B); this session scans BLOCK to locate them.

## Device and stack expected

Huawei Ascend 910B4 (Atlas A2), 32 GiB HBM, CANN 8.3.RC1, triton-ascend 3.2.0, bf16.
The actual versions and the `npu-smi info` output are written to `environment.json`.
If they differ from the line above, the session is reported as a different stack and the
budgets are re-read rather than assumed.

## Predictions carried in (from the paper)

| | prediction | source |
|---|---|---|
| P1 | budget `cc overflow` = 131,072 B, `cbuf overflow` = 524,288 B, `ub overflow` = 196,608 B | §4.1 |
| P2 | GEMM compiles iff `BM·BN·4 ≤ 131,072` **and** `2·(BM·BK + BK·BN)·S ≤ 524,288`, S = 2 | §4.1 |
| P3 | `num_stages` is ignored: the reported requirement is the same at stages 1, 2, 4, 8 | §4.1 |
| P4 | elementwise is bounded at 12 B per element against 196,608 B (boundary between BLOCK 16,384 and 32,768) | §4.3 |
| P5 | softmax is bounded at 6 B per element + 32 B (16,384 → 98,336 B fits; 32,768 → 196,640 B fails) | §4.3 |

## The held-out list (25 configurations, fixed now)

Pool: BM, BN ∈ {32, 64, 128, 256}; BK ∈ {32, 64, 128, 256, 512}; s is left at the
launch default (the criterion has no s on this device, P3). From this pool the eight
configurations already published in Table 5 were **excluded**. All remaining configs that
fail the criterion were taken; eight feasible ones were drawn with `random.seed(20261218)`
from the rest. Each prediction below follows from P2 only.

| id | BM×BN×BK | acc B | operand B | predicted | binds |
|---|---|---:|---:|---|---|
| H01 | 256×256×32 | 262,144 | 65,536 | reject | acc |
| H02 | 256×256×64 | 262,144 | 131,072 | reject | acc |
| H03 | 256×256×128 | 262,144 | 262,144 | reject | acc |
| H04 | 256×256×256 | 262,144 | 524,288 | reject | acc |
| H05 | 256×256×512 | 262,144 | 1,048,576 | reject | acc |
| H06 | 128×256×32 | 131,072 | 49,152 | ok | - |
| H07 | 128×256×64 | 131,072 | 98,304 | ok | - |
| H08 | 128×256×128 | 131,072 | 196,608 | ok | - |
| H09 | 128×256×256 | 131,072 | 393,216 | ok | - |
| H10 | 256×128×32 | 131,072 | 49,152 | ok | - |
| H11 | 256×128×128 | 131,072 | 196,608 | ok | - |
| H12 | 256×128×256 | 131,072 | 393,216 | ok | - |
| H13 | 128×128×512 | 65,536 | 524,288 | ok | - |
| H14 | 32×32×32 | 4,096 | 8,192 | ok | - |
| H15 | 32×32×128 | 4,096 | 32,768 | ok | - |
| H16 | 32×256×256 | 32,768 | 294,912 | ok | - |
| H17 | 64×32×32 | 8,192 | 12,288 | ok | - |
| H18 | 64×64×64 | 16,384 | 32,768 | ok | - |
| H19 | 128×32×32 | 16,384 | 20,480 | ok | - |
| H20 | 256×32×128 | 32,768 | 147,456 | ok | - |
| H21 | 256×64×32 | 65,536 | 40,960 | ok | - |
| H22 | 128×256×512 | 131,072 | 786,432 | reject | ope |
| H23 | 256×32×512 | 32,768 | 589,824 | reject | ope |
| H24 | 256×64×512 | 65,536 | 655,360 | reject | ope |
| H25 | 256×128×512 | 131,072 | 786,432 | reject | ope |

Boundary cases inside the list: H06–H12 have `acc = 131,072` **exactly** (predicted to
compile, since the comparison is non-strict); H13 has `operand = 524,288` exactly
(predicted to compile); H04 has `operand = 524,288` exactly but `acc` over (predicted to
be rejected on the accumulator).

### A caveat that must be stated

The list of the original 33 shapes was lost, so an overlap between these 25 and it cannot
be excluded. What can be said is that none of these 25 appears in Table 5 (the published
held-out eight) or in any recorded list from the first session, and their predictions come
only from P2. In the paper they are reported as a **new** held-out set, not as a
replication of the old one.

## Decision rules

* **H-held**: all 25 predicted outcomes are matched. This is a confirmation of P2 on a new
  set. If it fails, the mismatches are reported and the criterion is wrong as stated.
* **No revision**: predictions are not changed after the fact. A mismatch is a finding.
* The budget re-read (P1) is recorded whatever it is; if it differs from the above, the
  session is flagged as a different stack and the paper's constants are not silently kept.
* `match` is computed per record by the probe script and written next to the outcome.

## Exploratory, no directional prediction

* **Attention grid**: seq = 1024; D ∈ {64, 128, 256}; BM ∈ {64, 128, 256}; BN ∈ {64, 128, 256}.
  We have no Ascend attention form to test. The grid is exploratory and will be reported as
  such. (The MTT form 4·BM·max(BN, D) is a different vendor and is not transferred here.)
* **Sweep**: 38 further GEMM configurations (16 predicted ok, 22 predicted reject), drawn
  with `random.seed(4242)` from a pool that allows BM, BN ∈ {32..512}; same criterion.
  They are a second sample, reported separately from the held-out 25.
