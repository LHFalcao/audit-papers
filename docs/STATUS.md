# Delivery status

Three states, nothing in between:

- **Tested** — the code exists and was executed by automated tests in the environment where it was written.
- **Written, not verified** — the code or file exists but has never been executed.
- **Pending** — not done, or waiting for a decision or action by the owner.

The environment where the code was written had no internet access from the terminal, no
Docker, no Postgres, and no `pyarrow`, `scipy`, `pytest`, `ruff` or `bandit`; `uv` could
not reach a package index. Everything that depends on those is marked "not verified".
The tests ran with `unittest`: 272 tests, 263 passed and 9 were skipped (7 Docker sandbox,
1 Parquet, 1 comparison with SciPy). In a clone of the public repository, without the
reserved benchmark split, 10 are skipped.

Since the first push, CI on GitHub-hosted runners (Ubuntu, Python 3.10 and 3.12, with
Docker and `pyarrow`) runs the same suite: there the Docker sandbox, Parquet and figure
tests execute, and 3 tests are skipped (reserved split, CSV opt-in, SciPy comparison).

The suite also passes on the owner's machine (Windows 11, Python 3.13, dependencies
installed with `uv`, Docker Desktop running), with 3 tests skipped (CSV opt-in, SciPy
comparison, and the Slurm syntax check, which needs a native bash). There the reserved
benchmark split is present, so its tests run too.

**No stage has been accepted.** Acceptance belongs to the project owner.

## What was not executed (read this before trusting anything)

1. **The pilot on real data.** No model has been trained or evaluated on ETTh1, so there
   is no reproduction number at all. The dataset is downloaded and pinned, and the data
   pipeline was checked on the real file (row count, split, scaling, leakage detector),
   but results wait for the signed protocol. Only the cycle on synthetic data ran.
2. **The paper's target values** (DLinear MSE 0.375 and MAE 0.399; Repeat 1.295 and
   0.713) were checked by the assistant against the text extracted from the v3 PDF and
   they match. The owner's check on the rendered PDF is missing; the table page and the
   PDF hash are still empty and `human_verified` is still `false`.
3. **The ETTh1 license** was read in the `LICENSE` file of the source: CC BY-ND 4.0. The
   file is used as published and never redistributed.
4. **The Docker sandbox** passes its seven escape tests in CI and on the owner's machine.
   It has never run code written by an agent.
5. **Postgres**: portable schema, guards written, nothing executed.
6. **Parquet**: exercised in CI, where `pyarrow` is installed. Local development runs
   used the CSV fallback.
7. **Claude Code, Codex, gateway and Kaggle adapters**: written from documentation, never executed.
8. **semgrep, pytest, `Dockerfile` and `docker-compose.yml`**: never executed. `uv.lock`
   is committed. gitleaks runs in CI and found no leaks. ruff and bandit run in CI
   without blocking, and their output has not been reviewed. The skill in `skills/` was
   never loaded by a client.
9. **Windows notification**: written, never executed.

## Stage 1 — Consolidate and choose

| ID | Requirement | State | Note |
|---|---|---|---|
| E1-01 | Repository and index | Written | Local folder created. **Pending owner:** `git init`, publish |
| E1-02 | Pilot paper and small result | Done | Confirmed by the owner (ADR-008) |
| E1-03 | Pre-registered protocol | Written, **not signed** | Contract validated by test. Signing is the owner's act |
| E1-04 | Paper provenance | Partial | Version v3 and the four values checked by the assistant on extracted text; **owner's check, page and PDF hash missing**; human specification is a draft |
| E1-05 | Versioned dataset | Done | Downloaded from the official source and pinned by SHA-256 in the manifest; 17,420 rows and 7 series confirmed; license checked. The file itself stays out of the repository |
| E1-06 | Budget | Pending owner | `budget.yaml` at zero blocks all spending until decided |
| E1-07 | Threat model v0 | Written | `docs/threat-model.md` |
| E1-08 | Secrets out of git | Tested in CI | gitleaks in CI found no leaks; the pre-commit hook is not installed yet |
| E1-09 | Data rules as acceptance | Partly tested | `docs/data-rules.md` lists the test behind each rule |

## Stage 2 — Scientific cycle without agents

| ID | Requirement | State | Note |
|---|---|---|---|
| E2-01 | Reproducible environment | Tested | Dependencies locked in `uv.lock`; one command runs the pilot (so far on synthetic data) |
| E2-02 | Pilot experiment | Tested on synthetic data only | Gradient checked by finite differences. Ran at real scale (14,400 rows, lookback 336, horizon 96) on synthetic data. **Real data: not executed** |
| E2-03 | Metrics by tested code | Tested | Recomputed from saved predictions |
| E2-04 | Structured storage | Tested on SQLite | **Postgres not verified** (proposal P-01) |
| E2-05 | Tars study | Done, without the code | README, `how-tars-works.md` and DECISIONS (phases 0 to 2) read; source code not read |
| E2-06 | Lineage of a conclusion | Tested | Single query + `lineage verify` |
| E2-07 | Four kinds of information | Tested | |
| E2-08 | Leakage detector | Tested | Three planted variants detected, on synthetic data and on the real ETTh1 pipeline; the clean pipeline passes on both |
| E2-09 | One-page report | Tested on synthetic data only | |
| E2-10 | Public demo | Pending | Depends on the real run and on publishing |

## Stage 3 — Planner, programmer and reviewer (core only)

| ID | Requirement | State | Note |
|---|---|---|---|
| E3-01 | Three provider interfaces | Tested with fake providers | |
| E3-02 | Backends tested one by one | **Written, not verified** | Quota and invalid output tested with a fake provider only; real timeout and cancellation, no |
| E3-03 | Shared instructions | Written, not verified | `AGENTS.md`, `CLAUDE.md` and one skill with origin and version; never loaded by a client |
| E3-04 | Sandbox | Tested | Restricted container runs in CI and on the owner's machine; never yet with agent-written code |
| E3-05 | Sandbox escape tests | Tested | Seven tests (network, files, credentials, user, time and memory); skipped where there is no Docker |
| E3-06 | Planner | Tested with a fake provider | |
| E3-07 | Programmer | Tested with a fake code agent | |
| E3-08 | Blind reviewer | Tested | Deterministic part; model part with a fake provider only |
| E3-09 | Approval bound to the artifact | Tested | |
| E3-10 | States and idempotency | Tested | Stale approval, duplicate resume, crash after submission and cancellation |
| E3-11 | Approval inbox | Tested, except the notification | Minutes per gate and per experiment |
| E3-12 | Reviewer benchmark v0 | Tested | 14 buggy scripts and 6 correct ones. Only the development split (9 scripts) is in the repository; the reserved split (11) is kept outside, in a git-ignored folder |
| E3-13 | Cross-family hypothesis | **Pending** | Only the harness exists; no comparison with models was made |
| E3-14 | Extra layers | Partial | Delimiting and the README with a hidden instruction tested; bandit runs in CI without blocking (output not reviewed); semgrep rules written, **not executed** |
| E3-15 | Audit log | Tested | |

### Reviewer benchmark result (deterministic checklist only)

| Split | Recall | Recall on critical | Precision | False positives on correct scripts |
|---|---|---|---|---|
| Development | 100% | 100% | 100% | 0 |
| Reserved | 75% | 71% | 100% | 0 |

Benchmark verdict: **failed, critical leak not detected**. The checklist recognizes
patterns by name and misses two cases of the reserved split: a scaler fitted on a
variable with a misleading name, and an off-by-one error in the window slice. The
development split was used to tune the rules, so its 100% measures nothing. Twenty
scripts is a small sample.

The reserved split is not published, so that no reviewer, human or model, has seen it
beforehand. Anyone who clones the repository runs the development split only, and the
benchmark report says so. The reserved-split numbers above were measured on the
development machine and cannot be reproduced from the public repository.

## Stage 4 — Execute and recover (core only)

| ID | Requirement | State | Note |
|---|---|---|---|
| E4-01 | Executor contract | Tested with a fake executor | |
| E4-02 | First remote target | **Written, not verified** | Kaggle skeleton. Open decision no. 5 |
| E4-03 | Manual Apuana package | Tested | Slurm script checked for syntax only; never submitted |
| E4-04 | Second target | Not applicable now | |
| E4-05 | One owner per store | **Pending** | MLflow and Phoenix not integrated |
| E4-06 | Invalidation of dependents | Tested | |
| E4-07 | Data quality contracts | Tested | JSON Schema (proposal P-02); quarantine |
| E4-08 | Bronze layer | Partial | Content-addressed on local disk. **MinIO and DuckDB not integrated** |
| E4-09 | Cost ledger | Tested | |
| E4-10 | Budget and queue | Tested | Ceilings, active-project limit and priority queue. Nothing consumes the queue automatically yet |
| E4-11 | Observability | **Pending** | |

## Stage 5 — Demonstrate rigor (core only)

| ID | Requirement | State | Note |
|---|---|---|---|
| E5-01 | Statistics by contract | Tested | Table values and the worked example of Demšar (2006) |
| E5-02 | Confirmatory vs exploratory | Tested | |
| E5-03 | Devil's advocate | Partly tested | Uses the ablation without decomposition and the seasonal baseline from `pilot run --extras`; runs no seeds beyond the protocol's |
| E5-04 | Conclusions gate | Tested | |
| E5-05 | Full benchmark | **Pending** | v0 only |
| E5-06 | Governed lessons | Tested | Similarity threshold not calibrated |
| E5-07 | Incremental red team | Tested | 19 attacks, 6 OWASP categories; against stand-ins, not against real models |
| E5-08 | Standard figures | Tested | A figure is an artifact tied to its metrics and predictions; correcting the metric marks it stale |
| E5-09 | Threat model v1 | Partial | |

## Not started

MCP bridges, LangGraph, semantic search and pgvector, stages 6 to 10.

## Next steps for the owner

They are in [OWNER_STEPS.md](OWNER_STEPS.md), in order and with the commands.
