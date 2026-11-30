# Steps only the owner can take

In order. The commands are for PowerShell, inside the project folder.

## 1. Install and run the tests on your machine

```
uv sync --extra dev --extra figures
uv lock
uv run python -m unittest discover -s tests -t tests
uv run auditpapers init
uv run auditpapers pilot run --smoke --extras
```

If a test fails here, stop and record it: the code has only been executed in an
environment without `pyarrow`, without Docker and without Postgres.

## 2. Download the dataset

```
uv run auditpapers data fetch
```

It writes the SHA-256 to the manifest. The license (CC BY-ND 4.0) was already checked in
the `LICENSE` file of the source. **Done on 2026-11-30**: the hash is pinned in
`dataset_manifest.yaml`. On another machine the same command downloads the file again and
refuses it if the hash differs.

## 3. Check the target values

Open the PDF `https://arxiv.org/pdf/2205.13504v3`, Table 2, row ETTh1, horizon 96:

| Cell | Value in the manifest |
|---|---|
| DLinear MSE | 0.375 |
| DLinear MAE | 0.399 |
| Repeat MSE | 1.295 |
| Repeat MAE | 0.713 |

The values already match the text extracted from the PDF. Your own check on the rendered
PDF is missing. Then, in `protocols/dlinear-etth1-h96/paper_manifest.yaml`: fill in
`page` and change `human_verified` to `true`. Optional: `uv run auditpapers paper fetch`
pins the PDF hash.

## 4. Read and sign the protocol

Read `protocols/dlinear-etth1-h96/protocol.yaml` and `spec.md`. If you agree:

```
uv run auditpapers protocol sign
```

Editing the protocol after that un-signs it.

## 5. Run the pilot

```
uv run auditpapers pilot run --extras
```

Estimate: in a test on synthetic data of the real size (14,400 rows, lookback 336,
horizon 96), each run took about 35 s with 2 epochs, most of it writing CSV. With five
seeds and up to 10 epochs, expect a few minutes on CPU. With `pyarrow` installed the
predictions are written as Parquet; as CSV each prediction table is about 170 MB.

The report is written to `var/reports/`. The result may be "not reproduced": that is a
scientific result, not a system failure.

## 6. Decide

- Proposals P-01 to P-18 and the open decisions in `DECISIONS.md`.
- The budget ceiling in `budget.yaml` (fill in `decided_by`), then `uv run auditpapers budget apply`.
- Whether stages 1 and 2 are accepted.

## 7. Publish

```
git init -b main
git config user.name  "<the public name you choose>"
git config user.email "<your GitHub noreply address>"
git add .
git commit -m "audit.papers: stages 1 and 2, core of stages 3 to 5"
```

Create the empty repository on GitHub and `git push`. Then: `pre-commit install`.

The `private/` folder (reserved split of the reviewer benchmark) does not go to GitHub.
Keep a copy of it outside the project: if it is lost, the reserved split is lost.

## 8. Before using agents

On a machine with Docker:

```
uv run python -m unittest discover -s tests -t tests -p "test_executors.py"
```

The sandbox escape tests must pass before any agent-generated code runs. The Claude
Code, Codex and gateway adapters also need their first real test, with your credentials.
