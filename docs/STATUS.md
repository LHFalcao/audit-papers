# Delivery status

## Verification of the independent review, 2026-11-30

The review started from `0f9c67f` and was merged into `main` as `05466d0` through pull request #1. The owner reported that hosted Ubuntu CI passed on the review branch before the merge, and that the merged suite passes on Windows 11 / Python 3.13 with Docker Desktop running (316 tests, 5 skipped). The table below records what the reviewer executed on its own machines before the merge. No stage has been accepted by the owner.

The scientific findings, reproductions, code locations and pre-signature decisions are in the [audit report](AUDIT_REVIEW.md). Testing used a public-only checkout and synthetic pilot inputs. The reserved benchmark was absent from that checkout.

| Execution | Command or entry point | Observed result |
|---|---|---|
| Windows 11, CPython 3.10 and 3.12, pyarrow, SciPy, Docker Desktop and PostgreSQL 17 | `python -m pytest -q -ra --tb=short` and `python -m unittest discover -s tests -t tests -v` | Each interpreter passed 312 tests with four skips under pytest. Unittest ran the same 316 tests per interpreter with four skips and no failures. The seven Docker isolation tests, Parquet reads/writes, SciPy comparison and real database guard tests ran. |
| Linux container, CPython 3.10 | `python -m pytest -p no:cacheprovider -q -ra --tb=short` | 305 passed, 11 skipped. |
| Linux container, CPython 3.12 | Same pytest command | 306 passed, 10 skipped. The SciPy comparison ran. |
| Disposable PostgreSQL 17 on Windows | `python -m pytest -q tests/test_postgres.py` with an explicit test URL | Passed. Ran migrations twice, a synthetic pilot, exact metric read-back, seven prohibited updates/deletes and four concurrent audit writers. An initial matrix invocation used an incorrect database role and failed authentication. The corrected role passed. |
| Windows package environment | `uv lock --check` and `uv sync --locked --inexact --extra dev --extra figures --extra postgres` | The committed lock validated. Both Windows environments installed successfully. |
| Windows static checks | `ruff check src tests` and `bandit -c pyproject.toml -r src -q` | Ruff passed. Bandit reported no findings under the project configuration. Its diagnostic stream includes annotations that did not suppress a finding. Both checks are required by the revised workflow. |
| Synthetic command-line pilot on Windows | `auditpapers pilot run --smoke` | Technical checks passed. Scientific verdict was inconclusive. |
| Windows CLI gates | `auditpapers redteam run --fail-on-regression` and `auditpapers review benchmark --fail-on-regression` | Both exited zero. Development reviewer identified all six planted bugs across nine cases with zero false positives on clean scripts. Stand-in defenses passed their controls. |
| Docker Desktop, Linux guest | `docker build -t auditpapers-verification:review .`, then `docker run --rm --network none auditpapers-verification:review pilot run --smoke` and the same image with `review benchmark --fail-on-regression` | The installed image completed both commands offline. The external controller used Docker Desktop 29.9.2 for the seven sandbox tests. |
| Compose | `docker compose config --quiet` with disposable verification values | Configuration resolved. The multi-service stack was not started. |
| Semgrep | `semgrep scan --metrics off --disable-version-check --config .semgrep/experiment-code.yml benchmarks/reviewer_v0/cases` | Scanned nine development scripts. One finding identified the planted whole-data scaler. This was a rules execution, not a measurement on the reserved split. |
| Gitleaks | `gitleaks git --redact --no-banner --config .gitleaks.toml .` | No leaks reported in the scanned history. |
| Windows notifier and manual cluster package | `notify`, package generation, return fixtures, Linux Bash syntax check | The Windows child exited zero. Visual delivery was not inspected. Package validation and quoting ran locally. No cluster submission was made. |

Windows used CPython 3.10.21 / NumPy 2.2.6 / pyarrow 25.0.1 / SciPy 1.15.3 and CPython 3.12.14 / NumPy 2.5.5 / pyarrow 26.0.1 / SciPy 1.18.1. Both used pandas 2.3.3. The separate Windows/Linux replay comparison on the reviewed code reproduced the same-file metrics exactly and found a one-ULP cross-platform training difference for seed 2022.

Windows skips cover the missing reserved benchmark, the no-pyarrow-only opt-in test, native Bash syntax and POSIX mount permissions. Forced CSV round-trip fixtures still ran. In the Linux images, seven Docker tests lacked a nested daemon, PostgreSQL lacked a test URL, the reserved split was absent and pyarrow was installed. Python 3.10 also lacked SciPy. Linux did execute the POSIX mode test and native Bash syntax check. The local Linux matrix is distinct from a hosted Actions run.

## Evidence limits and owner decisions

- ETTh1 was pinned and its data-only leakage checks were exercised upstream. This review used the recorded manifest and synthetic inputs. The real-data pilot remains unrun. The draft protocol and the four target cells are unchanged.
- The Table 2 comparison used the paper text. The owner's PDF page, PDF digest, split endpoints and choice of aggregation are still open. See the [audit report](AUDIT_REVIEW.md#paper-and-protocol).
- Live Claude Code, Codex, gateway and Kaggle provider calls remain unverified. Fake providers and contract fixtures ran. No external budget or credentials were used. Apuana is manual-only.
- The public reviewer benchmark covers nine development cases. The reserved figures below are historical. This review did not access that split. A Windows integration check terminated the submitting process during a synthetic Docker job, recovered the original job and collected its output. A second live run verified cancellation. Agent-generated workloads were not tested. The wall-clock timeout is enforced by the submitting client, so a controller outage that outlasts a job deadline is still a limitation.
- Historical formula digests can differ after the metric repair. A PostgreSQL column migration cannot recover bits already rounded in storage. Retain original artifacts and supersede affected metrics by replay before using old claims. This review ran migrations only in a disposable schema.
- The production service stack, deployment roles, visual desktop notifications and live assistant-client loading of the project skill remain unverified. Proposals P-01 through P-18 remain for the owner.

## Stage 1 — Consolidate and choose

| ID | Requirement | State | Note |
|---|---|---|---|
| E1-01 | Repository and index | Verified | Public repository and baseline CI verified |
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
| E2-04 | Structured storage | Tested on SQLite and disposable PostgreSQL 17 | Deployment choice remains open (P-01) |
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
| E3-11 | Approval inbox | Tested, including Windows child launch | Minutes per gate and per experiment. Visual notification delivery unverified |
| E3-12 | Reviewer benchmark v0 | Tested | 14 buggy scripts and 6 correct ones. Only the development split (9 scripts) is in the repository; the reserved split (11) is kept outside, in a git-ignored folder |
| E3-13 | Cross-family hypothesis | **Pending** | Only the harness exists; no comparison with models was made |
| E3-14 | Extra layers | Partial | Delimiting and the README with a hidden instruction tested; Bandit reviewed, Semgrep executed on the public development cases |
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
