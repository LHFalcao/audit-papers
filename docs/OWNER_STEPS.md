# Steps only the owner can take

In order. The commands are for PowerShell, inside the project folder.

## Done

- **Tests on the owner's machine.** Windows 11, Python 3.13, Docker Desktop running: the
  suite passes (316 tests, 5 skipped) on the merged review.
- **Dataset.** ETTh1 downloaded from the official source on 2026-11-30 and pinned by
  SHA-256 in `dataset_manifest.yaml`. On another machine `uv run auditpapers data fetch`
  downloads it again and refuses a file with a different hash.
- **Independent review.** Merged before any run on real data. See `docs/AUDIT_REVIEW.md`.

After pulling new code, refresh the environment and re-run the suite:

```
uv sync --locked --extra dev --extra figures
uv run python -m unittest discover -s tests -t tests
```

## 1. Decide four things before signing

Signing freezes these. Changing any of them afterwards un-signs the protocol, and after
a result has been seen it also turns the run into an exploratory one.

**a. The target values, their page and the PDF digest.** Open
`https://arxiv.org/pdf/2205.13504v3`, Table 2, row ETTh1, horizon 96:

| Cell | Value in the manifest |
|---|---|
| DLinear MSE | 0.375 |
| DLinear MAE | 0.399 |
| Repeat MSE | 1.295 |
| Repeat MAE | 0.713 |

Two assistants read these from extracted text and they match. Your check on the rendered
PDF is what counts. Then, in `protocols/dlinear-etth1-h96/paper_manifest.yaml`, fill in
`page` and set `human_verified: true`, and pin the PDF:

```
uv run auditpapers paper fetch
```

**b. The split.** The protocol uses the first 14,400 of the 17,420 rows: 8,640 for
training, 2,880 for validation and 2,880 for test, in order. The last 3,020 rows are not
used. With lookback 336 and horizon 96 this gives 8,209 training windows and 2,785
validation and test windows each. The paper defers to "the experimental setting of
previous work" and does not restate the split; this is the 12/4/4-month split the draft
took from prior knowledge of the public code.

**c. The aggregation over seeds.** The protocol compares the **mean of five seeds**
(2021 to 2025) with the published value. The paper does not say how Table 2 aggregated
runs; its five-run experiment is about shuffling. A single seed, or a different rule, is
also defensible. The report shows the minimum and maximum across seeds either way.

**d. The tolerances. Decided on 2026-11-30 (ADR-011).** 4% of the published value on
DLinear, the two central cells: MSE 0.360 to 0.390 and MAE 0.38304 to 0.41496. ±0.005 in
absolute terms on Repeat, which is deterministic, so its tolerance only has to absorb
differences in the evaluation windows. If Repeat misses, the verdict is `inconclusive`,
whatever DLinear does.

To change b or c, or to revise d, edit `protocols/dlinear-etth1-h96/protocol.yaml` (and
`spec.md` to match) before signing.

## 2. Read and sign the protocol

Read `protocols/dlinear-etth1-h96/protocol.yaml` and `spec.md`. If you agree:

```
uv run auditpapers protocol sign
```

## 3. Run the pilot

Commit and push the signature first. The signed protocol then has a public timestamp
that precedes the result, and the run is tied to a clean commit:

```
git add .
git commit -m "Sign the pilot protocol"
git push
git status
uv run auditpapers pilot run --extras
```

`git status` should report a clean tree before the run.

It trains the baseline, the five seeds, the ablation without decomposition and the
seasonal baseline. Expect a few minutes on CPU. The report is written to `var/reports/`.
The result may be "not reproduced" or "inconclusive": that is a scientific result, not a
system failure. Run it once; a second run after seeing the first is exploratory.

## 4. Decide

- Proposals P-01 to P-24 and the open decisions in `DECISIONS.md`.
- The budget ceiling in `budget.yaml` (fill in `decided_by`), then `uv run auditpapers budget apply`.
- Whether stages 1 and 2 are accepted.

## 5. Before using agents

- The sandbox escape tests pass on this machine. They have never run code written by an
  agent, and the time limit of a job depends on the submitting process staying alive.
- The Claude Code, Codex and gateway adapters need their first real test, with your
  credentials and a budget.
- Keep a copy of the `private/` folder (reserved split of the reviewer benchmark) outside
  the project. It is not in the repository; if it is lost, the reserved split is lost.
