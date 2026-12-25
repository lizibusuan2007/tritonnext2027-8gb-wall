# Ascend 910B4 re-measurement — runbook

Folder contents (all fixed before the session):

| file | what |
|---|---|
| `PREREG.md` | pre-registration: predictions, held-out list, decision rules |
| `heldout.json` | the 25 held-out configs with their predicted outcome |
| `sweeplist.json` | 38 further sweep configs (predicted) |
| `ascend2_probe.py` | the probe; writes JSONL, resumable |

## On the rented machine

```bash
npu-smi info | head -30
python -c "import torch, torch_npu, triton; print(torch.__version__, torch_npu.__version__, triton.__version__, triton.__file__)"
```

### The stack trap (cost us an hour last time)

The image ships a `triton` whose version shadows `triton-ascend`. Before importing:

```bash
pip list | grep -i triton
pip uninstall -y triton          # then install triton-ascend 3.2.0 if missing
```

Last session worked on: CANN 8.3.RC1, triton-ascend 3.2.0, 32 GiB HBM, bf16.
If the platform's image differs, record it — do not change the constants by hand.

### Run

```bash
cd ascend2
python ascend2_probe.py env              # environment.json (do this first)
python ascend2_probe.py heldout          # 25 held-out -> heldout.jsonl
python ascend2_probe.py sweep            # 38 sweep   -> sweep.jsonl
python ascend2_probe.py stages           # num_stages 1/2/4/8 on two tiles
python ascend2_probe.py elem             # elementwise BLOCK scan
python ascend2_probe.py softmax          # softmax BLOCK_N scan
python ascend2_probe.py attn             # exploratory 3x3x3 grid
python ascend2_probe.py summary
```

or simply `python ascend2_probe.py all --out ascend2_out | tee run.log`
(the script skips ids already present, so an interrupted run can be re-started).

Each record: `id, BM, BN, BK, acc_bytes, operand_bytes, predicted, status, error, sec, match`.
`status` is `ok` or `err`; the raw exception text (up to 4000 chars) is kept in `error`.

### Bring back

```bash
tar czf ascend2_out.tgz ascend2_out run.log
```

Then in the archive: `data/ascend2/{environment.json,heldout.jsonl,sweep.jsonl,stages.jsonl,elementwise.jsonl,softmax.jsonl,attention.jsonl,summary.json}`,
refresh `SHA256SUMS`, tag, and update the paper's §4 numbers.

## Reading the result

* `summary.json` has `match` counts for heldout and sweep.
* Budgets: search the `error` strings for `cc overflow`, `cbuf overflow`, `ub overflow`;
  each message carries the requirement and the budget in bits.
* `required` values from error text are the check for "byte-exact"; the predicate
  prediction (`match`) is the check for the criterion.
* Attention and the sweep are reported separately (PREREG §Exploratory).
