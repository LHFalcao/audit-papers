# Decisions

Short record of architecture decisions (ADR). Three groups:

- **In force**: they came from the project plan or were confirmed by the owner.
- **Proposals**: choices made during implementation that change or complete the plan.
  They are in the code, but **await the owner's confirmation** and can be reverted.
- **Open**: decisions the plan reserves for the owner and that have not been made.

Format: decision, reason, consequence.

## In force

### ADR-001 — Public repository, Apache-2.0
Origin: plan. The core is open from the first commit. Data, PDFs, the local database and
secrets never enter the repository (`.gitignore`, `tests/test_hygiene.py`).

### ADR-002 — Four kinds of information kept apart in the schema
Origin: plan. Original evidence (`artifact`, `metric`), proposed interpretation
(`claim`), human decision (`decision`) and lesson (`lesson`) are separate tables.
Approving writes a row in `decision` and changes neither the claim nor the evidence
(test `test_approving_a_conclusion_does_not_turn_it_into_evidence`).

### ADR-003 — Every write carries provenance; least privilege per actor
Origin: plan. Every row carries `actor` (`human:`, `agent:` or `tool:`), `source`,
`run_ref` and `created_at`. A write without provenance is refused by the code and by the
database. Agents only write proposals; decisions, budgets and lesson tombstones are
human-only. The owner always appears as `human:owner`, never by name.

### ADR-004 — Arithmetic in deterministic, tested code
Origin: plan. Metrics, hashes, statistics, tolerances and validations are tested
functions. Metrics are recomputed from the saved predictions, never read from a training
log. The language model does no arithmetic.

### ADR-005 — Approval bound to the exact artifact; the author never approves
Origin: plan. An approval stores the hashes of code, data and configuration, the cost
ceiling, the approver and the protocol version. Any change cancels the approval.

### ADR-006 — Limits on automation
Origin: plan. Apuana cluster: only a package for manual submission, with the return
validated by hash. Paywalled papers: only manual registration of a PDF downloaded by
hand. Official code of the target paper: blocked to agents in evaluation mode.

### ADR-007 — System acceptance separate from the scientific result
Origin: plan. The report gives the two answers in separate sections. The system can be
accepted while the paper is not reproduced.

### ADR-008 — Pilot: DLinear, ETTh1, horizon 96, lookback 336, against Repeat
Origin: open decision no. 1, **confirmed by the owner**. Time series, public data, fits
on CPU, clear table, official code exists, well-cited paper.

### ADR-009 — Everything in English
Origin: open decision no. 2. The owner first chose documentation in Portuguese with code
in English, then **changed it to English throughout** before the first public commit:
code, comments, tests, documentation, reports and the vocabulary stored in the database.

### ADR-010 — Pilot model in plain NumPy
**Confirmed by the owner.** Deviation from the planned stack (PyTorch Lightning). Reason:
DLinear is two linear layers; in NumPy the pilot runs on CPU with no heavy dependency and
the hand-written gradient is checked against finite differences. Consequence: it is not
the authors' implementation, and the protocol lists that as a deviation. A model that
needs a GPU goes back to the planned stack.

### ADR-011 — Tolerance of the pilot: 4% on the model, ±0.005 on the baseline
**Decided by the owner** before the protocol was signed and before any run on real data.
A DLinear cell counts as reproduced when the mean over the five seeds is within 4% of
the published value (MSE 0.360 to 0.390, MAE 0.38304 to 0.41496, limits included). The
draft had ±0.010, about 2.7%. The owner's general position is that a deviation of 5 to
10% from a published value is acceptable in a reproduction; 4% was chosen for this pilot
because the result is a single cell of a simple model.
The Repeat baseline keeps ±0.005 in absolute terms. It has no training and no
randomness, so a larger miss would mean the data handling differs from the paper's, and
then the verdict is `inconclusive` (P-22).
The split (first 14,400 rows: 8,640 / 2,880 / 2,880) and the comparison of the mean of
five seeds stay as drafted; signing the protocol confirms them.

## Proposals (awaiting confirmation)

### P-01 — SQLite for development, tests and CI; PostgreSQL as the production target
The plan asks for Postgres. The schema (`sql/core/001_core.sql`) is portable DDL and the
immutability guards live in one file per database. Reason: tests with no external
service. The independent review ran the migrations and the immutability guards on a
disposable PostgreSQL 17 and found that metric values were stored in single precision
there, a loss the SQLite tests could not show; the column is now double precision.
**Limit:** the PostgreSQL tests run only where `AUDITPAPERS_TEST_DB_URL` is set, which
hosted CI does not do, and production roles and permissions are unverified.

### P-02 — JSON Schema as the single contract format
Instead of Pydantic, Pandera and instructor. One format serves the manifests, the
protocol and the structured output of models, and can be sent to a provider as a schema.
Prediction tables have their own checks (columns, types, duplicates, horizon). Cost:
less friendly error messages and no static typing of the objects.

### P-03 — A small state machine instead of LangGraph, for now
The current flows (approval, submission, resume) are linear and fit in functions with
state in the database. LangGraph comes in when a flow needs it and a measurement shows
the gain, as the plan requires for any new integration.

### P-04 — Statistics without SciPy
t, chi-square and F distributions through incomplete beta and gamma functions, checked
against table values and, where SciPy is installed, against it. Reason: one dependency
fewer in the core. If SciPy comes in for another reason, these functions can be swapped.

### P-05 — Behavioural leakage test
Besides the three checks the plan asks for (scaler fit, split overlap, future feature),
the detector changes the future data and requires the model inputs to stay the same. It
catches leaks that do not show in variable names.

### P-06 — `lineage verify`
The lineage query shows the chain. `verify` goes further: it re-reads the files, checks
hashes, recomputes the metric and compares it with the stored value.

### P-07 — Source-tree hash when there is no clean commit
Every run stores the commit and, always, the SHA-256 of the source files. Without a git
repository, or with uncommitted changes, the run is tied to the tree hash and the report
says so.

### P-08 — Hash pinned on first use
The first download of the dataset or the PDF writes its SHA-256 to the manifest. From
then on, a different file is refused and nothing is stored. Accepting a new version is a
recorded decision.

### P-09 — Protocol signature through a lock file
`protocol sign` writes `protocol.lock.json` with the content hash and the signer (human
only). Editing the protocol changes the hash and un-signs it. A run that is unsigned,
has changed parameters, uses synthetic data or shows leakage comes out as
`inconclusive`, and its statistical analysis as exploratory.

### P-10 — Tombstones for rejected and revoked lessons
Rejecting or revoking writes a tombstone with the words of the lesson. A new proposal
with Jaccard similarity of 0.6 or more to a tombstone is refused, through any scope.
Reopening needs an explicit human decision. The 0.6 threshold is a first guess, not measured.

### P-11 — Hash-chained audit log
Every entry stores the hash of the previous one. `audit verify` points at the first
altered entry. Details are minimized (long texts become hashes) and go through the
secret filter before they are written.

### P-12 — Budget denies by default
Without a ceiling set by a human, every paid call is refused, globally and per project.
The repository's `budget.yaml` ships with API and GPU at zero.

### P-13 — Fallback only on exhausted quota
Switching providers happens only when the first reports exhausted quota, needs a new
budget authorization and is logged. Invalid output never falls back to a paid provider.
Private data only goes to a provider that declares it does not train on the content.

### P-14 — Parquet as the format of record, CSV only by explicit opt-in
Without `pyarrow`, writing fails unless `AUDITPAPERS_ALLOW_CSV=1`. The format actually
used is stored in the artifact row.

### P-15 — Reviewer benchmark with a regression baseline; reserved split outside the repository
The checklist result is versioned. CI fails if a bug that used to be caught no longer
is. The reserved split lives in `private/`, outside the public repository, so that it
does not enter model training data and is not seen by whoever tunes the rules. Cost: the
reserved-split numbers cannot be reproduced by third parties. The two critical misses on
that split remain declared in `docs/STATUS.md`.

### P-16 — Lessons enter through a tool, not through a direct agent write
Agents have no write permission on the lesson table. A proposal goes through the
function that checks evidence, conditions and tombstones.

### P-17 — Pilot registered as "assisted" mode
The hyper-parameters the paper text does not state came from prior knowledge of the
public implementation. So the pilot cannot count as evaluation mode.

### P-18 — Extra pilot runs are always exploratory
`pilot run --extras` runs DLinear without the decomposition (ablation) and a baseline
that repeats the last day. These runs keep predictions and metrics like any other, but
they never feed a target cell or back a claim, and they are recorded as an exploratory
analysis with the reason. The seasonal baseline counts as a "naive baseline" for the
devil's advocate.

### P-19 — A stored metric is re-checked by exact equality, against the saved file
Introduced by the independent review (`docs/AUDIT_REVIEW.md`). `lineage verify` and
`metrics recompute` compare the recomputed value with the stored one bit for bit, and
also check the run identity, the row count, the configuration hash and the formula
reference. The earlier relative tolerance accepted a one-ULP change. Consequence: the
evidence of record is the saved prediction file. Replaying that file gives the same
metric on Windows and on Linux; training again on another machine does not give the same
predictions in the last bit, and nothing in the system claims it does.

### P-20 — Metrics are summed in row order with exactly rounded sums
MSE, MAE and the scale of MASE convert inputs to binary64 and add the terms with
`math.fsum`, so the result no longer depends on the memory layout of the array. The
formula digest stored with each metric now covers the helper functions too. Consequence:
digests recorded before this change differ; no real-data metric existed at that point.

### P-21 — Tolerances are inclusive decimal bounds on the reported value
A target is within tolerance when the decimal value of the result differs from the
published decimal by at most the registered decimal limit. This removes the case where a
value exactly on the boundary failed because of binary rounding.

### P-22 — Repeat gates the verdict
The protocol notes already said that, if Repeat misses its target, the DLinear numbers
cannot be interpreted. The code now applies it: the verdict is `inconclusive`, and it is
also `inconclusive` whenever a system check fails. Before, a run could be classified as
reproduced with a failed baseline or a failed integrity check.

### P-23 — Execution is authorized only by gate 3 and is bound to the original job
`authorize_execution` accepts only an approved gate-3 request with a finite, non-negative
cost. A submission stores the digest of its job specification; a retry or a recovery with
a different specification, executor, bundle, protocol or cost is refused. An intent
recorded before this change can adopt its existing remote job but cannot be resent.

### P-24 — Life cycle of a local Docker job
The container and its directory are named after the digest of the whole idempotency key
(the first 24 characters used before could collide). The job is reserved before launch,
the container is kept until its final state is recorded, a confirmed cancellation is
recorded separately so a late exit code cannot overwrite it, and symbolic links in the
output are refused. The docker client now inherits the host environment, because an empty
one could fail to start Docker on Windows; the container still receives only the two
variables listed in the command. **Known limit:** the time limit is enforced by the
submitting process, so a job outlives its deadline if that process dies.

## Open (owner's decision)

| No. | Decision | State in the code |
|---|---|---|
| 3 | API gateway and default models per role | Gateway adapter written, no model fixed, **not executed** |
| 4 | Sandbox technology | Restricted `docker run` command; escape tests pass in CI and on the owner's machine (P-24) |
| 5 | First remote executor (default: Kaggle) | Kaggle skeleton marked as not verified |
| 6 | Embedding model | Nothing implemented; depends on the retrieval benchmark |
| 7 | Monthly budget ceiling | `budget.yaml` at zero, `decided_by: null` |
| 8 | Monetization | Out of scope until v1.0 |

Also up to the owner, before signing the protocol (`docs/OWNER_STEPS.md`): the check of
the target values on the rendered PDF, with its page and digest; the aggregation over
five seeds; the tolerances; and the split that ends at row 14,400 of 17,420. The ETTh1
license (CC BY-ND 4.0) was checked at the source.
