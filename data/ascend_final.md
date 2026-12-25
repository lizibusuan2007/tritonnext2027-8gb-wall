> **Historical record — NOT counted in the final validation.** This is the earlier Ascend 910B4 session (33 shapes + eight held-out probes). No raw log or list of the 33 survives, so overlap cannot be excluded. The final CAL manuscript does not count the 8/8; the pre-registered 25 + 38 validation is in `data/ascend2/RESULTS.md`. The notes below are kept for provenance only and are superseded by the final records.
>
> Early exploratory family notes below are likewise superseded by `data/ascend2/` and the final supplement.

# Ascend 910B4 session record

Device: Huawei Ascend 910B4 (Atlas A2), 32 GiB HBM.
Stack: CANN 8.3.RC1, triton-ascend 3.2.0.

## Budgets, as printed by the compiler (bits in the message, bytes here)

| message       | budget                | resource                          |
|---------------|-----------------------|-----------------------------------|
| cc overflow   | 131,072 B (128 KiB)   | fp32 accumulator tile             |
| cbuf overflow | 524,288 B (512 KiB)   | operand circular buffer           |
| ub overflow   | 196,608 B (192 KiB)   | unified buffer, kernels without tl.dot |

## Criterion for GEMM

    BM·BN·4 <= 131,072 B   and   2·(BM·BK + BK·BN)·S <= 524,288 B       (S = 2, bf16)

The number of operand buffers is two (a circular buffer, `cbuf`), not
`num_stages - 1`. Passing `num_stages` at launch is ignored: the reported
requirement is identical at stages 1, 2, 4 and 8.

## Eight held-out configurations (predicted before compilation)

| BM  | BN  | BK   | BM·BN·4 (B) | 2·(BM·BK+BK·BN)·2 (B) | predicted | measured |
|-----|-----|------|-------------|------------------------|-----------|----------|
| 64  | 256 | 512  | 65,536      | 655,360                | reject    | rejected |
| 32  | 256 | 512  | 32,768      | 589,824                | reject    | rejected |
| 128 | 64  | 1024 | 32,768      | 786,432                | reject    | rejected |
| 512 | 512 | 8    | 1,048,576   | 32,768                 | reject    | rejected |
| 64  | 128 | 512  | 32,768      | 393,216                | fits      | ran      |
| 256 | 64  | 64   | 65,536      | 81,920                 | fits      | ran      |
| 32  | 32  | 512  | 4,096       | 131,072                | fits      | ran      |
| 256 | 128 | 64   | 131,072     | 98,304                 | fits      | ran      |

The last row sits exactly on the 131,072 B accumulator budget and still
compiles: the comparison is non-strict.

## Other kernel families

* Elementwise kernels over a vector tile of BLOCK elements: bounded at
  12 bytes per element (unified buffer, `ub overflow`).
* Softmax: 6 bytes per element plus 32 bytes.
* Attention kernel: compiled and ran at BM=128, BN=64; failed from
  BM=128, BN=128. Against a full-precision reference: cosine similarity
  0.999999, mean relative error 0.00138.

## Scope of this record

Thirty-three shapes were measured with the two-term criterion and all 33 followed; the raw per-shape log of those 33 is not archived. This record holds the budgets, the criterion, the eight early held-out probes and the notes above. They are kept as provenance only: the final validation uses the pre-registered 25 + 38 sets in `data/ascend2/`. The probe script is `code/ascend_probe.py`.
