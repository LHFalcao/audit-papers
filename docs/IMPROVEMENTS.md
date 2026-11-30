# What was done differently from the plan

The request allowed replacing a step with a better solution, as long as it was made
clear. This page lists every difference. All of them are in `DECISIONS.md` as proposals
and can be reverted.

## Additions (the plan did not ask for them)

| What | Why | Proposal |
|---|---|---|
| `lineage verify`: re-reads the files, checks hashes and recomputes the metric | Showing the chain does not prove it is still true | P-06 |
| Behavioural leakage test: changes the future and requires identical inputs | Catches leaks that do not show in variable names | P-05 |
| Source-tree hash on every run | Without a clean commit, the run is still tied to the exact code | P-07 |
| Hash pinned on first download | Detects a file swapped at the source | P-08 |
| Protocol signature with a lock; real data needs a signature | Makes pre-registration verifiable, not just declared | P-09 |
| Lesson tombstones with word comparison | The plan requires that a rejected lesson never comes back; the mechanism was missing | P-10 |
| Hash-chained audit log | "Append-only" becomes checkable | P-11 |
| Budget that denies by default, globally and per project | Forgetting to set a ceiling does not release spending | P-12 |
| Regression baseline in the reviewer benchmark | CI reports when a rule gets worse | P-15 |
| `pilot run --extras`: ablation without decomposition and a seasonal baseline, always exploratory | Gives the devil's advocate something to compare, without touching the protocol cells | P-18 |
| Figures as artifacts with dependencies | Correcting a metric marks the figure stale | — |
| Red-team battery with a naive "before" stand-in | The plan asks for a before and after rate; without a "before" there is no comparison | — |
| Numerical fix in Diebold–Mariano | The p-value collapsed to zero by cancellation in extreme tails | — |
| Exact-precision CSV reading | The default reader was off by one ulp and the recomputed metric differed from the stored one | — |

## Swaps (the plan asked for something else)

| Plan | Done | Why | Cost | Proposal |
|---|---|---|---|---|
| PostgreSQL | SQLite in tests, Postgres as the target | Tests with no external service | Postgres guards not verified | P-01 |
| Pydantic, Pandera, instructor | JSON Schema | One format for manifests, protocol and model output | No static typing | P-02 |
| LangGraph | Functions with state in the database | Flows are still linear | Rewrite if the flows branch | P-03 |
| PyTorch Lightning | NumPy | Linear model, CPU | Not the authors' code | ADR-010 (confirmed) |
| SciPy (implicit) | Own functions | Fewer dependencies | Numerical code to maintain | P-04 |
| Agent proposes a lesson | Proposal goes through a tool | Least privilege | One more step | P-16 |
| Parquet always | Parquet, CSV by explicit opt-in | Environment without `pyarrow` | Two read paths | P-14 |
| Whole reviewer benchmark in the repository | Reserved split kept private | A public holdout stops being a holdout | Not reproducible by third parties | P-15 |

## Reductions (less than the plan asks for)

See `docs/STATUS.md`. The main ones: MLflow, Phoenix, MinIO, DuckDB, MCP bridges and the
cross-family comparison were not done; the external adapters, the sandbox, the semgrep
rules and the skill were written and not executed.

## Defects found by an independent review

Before the first run on real data, a second model reviewed the code on a branch, with
this repository's rules, and its changes were merged after hosted CI passed. The full
list, with file and line, is in [AUDIT_REVIEW.md](AUDIT_REVIEW.md). The ones that could
have corrupted a result or a guarantee:

- The verdict could come out as reproduced after the Repeat baseline or an integrity check failed.
- Lineage accepted a metric that differed in the last bit, and did not check run identity,
  row count or configuration hash.
- PostgreSQL stored metric values in single precision. The SQLite tests hid it.
- MSE and MASE depended on the memory layout of the array; integer inputs could overflow.
- A prediction table with missing steps or an incomplete test period passed validation.
- Execution could be authorized by the wrong gate, and a recovery could use a changed job.
- An interrupted Docker submission could start a second job.
- Friedman's statistic ignored ties; DLinear could return its initial weights after a
  non-finite validation loss.
- Several tests could pass without testing anything (zero probes, empty loops, a red-team
  control that did not show the behaviour it was meant to catch).

The decisions that came out of it are P-19 to P-24 in `DECISIONS.md`.

## Defects found by the project's own tests

Recorded because they show where the code has already been wrong:

- A stale approval stayed "approved": the cancellation was rolled back with the transaction.
- A lesson rejected in one project came back through the global scope.
- The secret filter erased token counters from the log and treated YAML keys as secrets.
- Claims about synthetic data were compared with the published values.
- The checklist flagged shuffling inside a batching function.
- The `.gitignore` pattern for the data folder also excluded the `data` package from the repository.
- The scaling statistics depended on the memory layout of the array in their last bits. On the
  real ETTh1 file, which pandas returns in column-major order, the leakage detector reported a
  leak that did not exist. Synthetic data never showed it. The loader and the scaler now fix the
  layout, and the CSV is parsed to the exact nearest double.
- Three sandbox tests were wrong, not the sandbox: one tripped on a variable the Python image
  defines itself, one looked for a string the script already contained, and one database
  connection was left open, which only Windows refuses.
