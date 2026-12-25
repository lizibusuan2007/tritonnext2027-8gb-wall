# Ascend 910B4 session — results (2026-12-17, evening)

Machine: Huawei Cloud ModelArts, spec `ascend-snt9b1`, npu-smi 25.5.1, device name **Ascend910B4**,
30,196 MB, 20 cube cores / 40 vector cores, L2 96 MB.
Stack: CANN 8.3.RC1, triton-ascend 3.2.0 (pip; after `pip uninstall triton` 3.6.0),
torch 2.7.1+cpu, torch_npu 2.7.1.post2, Python 3.11.10.
Environment record: `ascend2_out/environment.json`.

## Two build hurdles, both fixed

1. The image ships `triton 3.6.0`; it must be removed before `triton-ascend 3.2.0` can be imported
   (same trap as the first session). Done.
2. System `gcc` is 7.3.0, below torch's minimum of 9. Every kernel failed with
   "You're trying to build PyTorch with a too old version of GCC".
   Installed `gcc_linux-aarch64=13 gxx_linux-aarch64=13` from conda-forge (13.4.0) and set
   `CC`/`CXX` to the `aarch64-conda-linux-gnu-gcc/g++` in the env. After that everything compiles.
   (This is an environment fix, not a data point; first 25 error records were deleted before the rerun.)

## Results

| test | n | predicted | observed |
|---|---:|---|---|
| **held-out, pre-registered** | 25 | 16 ok / 9 reject | **25 / 25 match** (got 16 ok) |
| **sweep, pre-registered** | 38 | 16 ok / 22 reject | **38 / 38 match** (got 16 ok) |
| num_stages | 2 tiles × 4 | P3 | 128×128×64 compiles at s=1,2,4,8; 256×256×64 fails at all four with the identical `cc overflow, requires 2097152 bits while 1048576 bits available` (131,072 B budget) |
| elementwise BLOCK | 8 | P4: 12 B/elem | **8 B/elem — P4 FAILED** (see below) |
| softmax BLOCK_N | 5 | 6 B/elem + 32 | confirmed: 32768 → 1,573,120 bits = 196,640 B = 6×32768+32 > 1,572,864 bits (196,608); 16384 and below compile |
| attention grid | 27 | exploratory | 0 compiled: all `MLIRCompilationError`, first error `hivm.hir.vcast op Unsupported op for finding the root alloc` — this kernel body is not compilable on triton-ascend 3.2.0; **not a budget result** |

### Held-out rejects: the reported requirement equals the criterion byte for byte

| id | BM×BN×BK | message | bits → bytes | equals |
|---|---|---|---|---|
| H01 | 256×256×32 | cc overflow, requires 2097152 bits while 1048576 | 262,144 B | BM·BN·4 ✓ |
| H02 | 256×256×64 | cc overflow, 2097152 bits | 262,144 B | ✓ |
| H03 | 256×256×128 | cc overflow, 2097152 bits | 262,144 B | ✓ |
| H04 | 256×256×256 | cc overflow, 2097152 bits | 262,144 B | ✓ |
| H05 | 256×256×512 | cbuf overflow, requires 8388608 bits while 4194304 | 1,048,576 B | 2·(BM·BK+BK·BN)·2 ✓ |
| H22 | 128×256×512 | cbuf overflow, 6291456 bits | 786,432 B | ✓ |
| H23 | 256×32×512 | cbuf overflow, 4718592 bits | 589,824 B | ✓ |
| H24 | 256×64×512 | cbuf overflow, 5242880 bits | 655,360 B | ✓ |
| H25 | 256×128×512 | cbuf overflow, 6291456 bits | 786,432 B | ✓ |

H05 violates both terms and the compiler reports cbuf; the others match their predicted binding term
(4 acc, 4 operand). Budgets re-read: cc 1,048,576 bits = **131,072 B**; cbuf 4,194,304 bits = **524,288 B**;
ub 1,572,864 bits = **196,608 B** — all three P1 values confirmed on this machine.

### P4 failed: elementwise is 8 B/element, not 12

The kernel is a plain vector add over `x`, `y`, `out` (all fp32), `n = 1<<20`:

* BLOCK = 24,576 compiles (8×24,576 = 196,608 B = the budget);
* BLOCK = 32,768 → `ub overflow, requires 2097152 bits while 1572864 bits available` → **262,144 B = 8×32,768**;
* BLOCK = 49,152 → 3,145,728 bits = **393,216 B = 8×49,152**.

So the measured coefficient is 8 B per element (two fp32 tiles), not the 12 B (three tiles) the
paper's Table 1 and §4.3 state. This has to be reconciled with the first session's record (not
archived) — the text may need to change to 8 B/element, or the 12 B must be shown to belong to a
different kernel body. *(follow-up below resolves this; the paper has been updated)*

### attention

All 27 grid points (D ∈ {64,128,256} × BM ∈ {64,128,256} × BN ∈ {64,128,256}, seq = 1024) fail in
the front end: `hivm.hir.vcast op Unsupported op for finding the root alloc`. The NVIDIA-style
online-softmax kernel used for the sweep is not compilable by triton-ascend 3.2.0. The earlier
attention boundary (BM=128,BN=64 compiles; 128×128 fails) was measured with a different kernel body
that is not in this repository. No attention claim is added from today's grid.

## Files

`ascend2_out/{environment.json, heldout.jsonl, sweeplist.jsonl, stages.jsonl, elementwise.jsonl,
softmax.jsonl, attention.jsonl}`; source `heldout.json`, `sweeplist.json`, `PREREG.md`,
`ascend2_probe.py`. Rerun with `python ascend2_probe.py <phase>`; the script skips ids already recorded.


## Follow-up (same session, 22:33): the coefficient is per input array

`elem2.py` runs kernels with k = 1, 2, 3, 4 input arrays (all fp32, n = 1<<20):

| k | result | reading |
|---:|---|---|
| 1 (copy) | 8192–32768 all ok (4×32768 = 131,072 B, fits) | 4 B/element |
| 2 (add) | 32768 → 2,097,152 bits = 262,144 B | 8 B/element |
| 3 | 16384 ok (196,608 B exactly); 24576 → 2,359,296 bits = 294,912 B | 12 B/element |
| 4 | 16384 → 2,097,152 bits = 262,144 B; 32768 → 4,194,304 bits | 16 B/element |

**requirement = 4 B × (number of input arrays) × BLOCK; the store is not charged.**
The 12 bytes/element recorded earlier is the three-input case. Table 1's old wording
(counting x, y, out as three tiles) was the error; the rule in the paper is now
`k·BLOCK·b_work`, b_work = 4 B per loaded tile (Section 4.3).
