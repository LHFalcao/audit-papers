# audit.papers

Multi-agent system for auditable scientific research in time-series forecasting.
Agents plan, code and review experiments; humans approve each gate; every claim traces
back, through a chain you can query, to the predictions, the formula, the configuration,
the dataset hash and the code behind it.

It **produces** research. It is not a paper grader. Apache-2.0.

> **Current state.** The scientific cycle without agents (stages 1 and 2) is implemented
> and awaiting acceptance. The deterministic core of the agent stages (3 to 5) is written
> and tested: approval gates, lineage, audit log, executors, statistics, red team. The
> three agents have only run against scripted fake providers, not against real models.
> An independent review of the scientific core was merged before any run on real data
> ([docs/AUDIT_REVIEW.md](docs/AUDIT_REVIEW.md)).
> The pilot has **not yet been run on real data**: the dataset is pinned, and the owner
> still has to confirm the target values against the PDF and sign the protocol.
> What was executed, what was only written and what awaits a decision is in
> [docs/STATUS.md](docs/STATUS.md).

## Index

| Document | Content |
|---|---|
| [docs/OWNER_STEPS.md](docs/OWNER_STEPS.md) | What only the owner can do, in order, with the commands |
| [docs/STATUS.md](docs/STATUS.md) | State of every roadmap requirement (E1-01 to E5-09) |
| [DECISIONS.md](DECISIONS.md) | Decisions in force, proposals awaiting confirmation and open decisions |
| [docs/IMPROVEMENTS.md](docs/IMPROVEMENTS.md) | What was done differently from the original plan, and why |
| [docs/AUDIT_REVIEW.md](docs/AUDIT_REVIEW.md) | Independent review before the first run on real data: findings and fixes |
| [protocols/dlinear-etth1-h96/](protocols/dlinear-etth1-h96/) | Pre-registered protocol, paper and dataset manifests, human specification and rubric |
| [SECURITY.md](SECURITY.md) · [docs/threat-model.md](docs/threat-model.md) | Security policy and threat model |
| [docs/data-rules.md](docs/data-rules.md) | Data rules that count as acceptance criteria |
| [docs/tars-study.md](docs/tars-study.md) | Study of the Tars project: what was adopted, adapted and avoided |
| [AGENTS.md](AGENTS.md) | Instructions for coding agents (single source; `CLAUDE.md` points to it) |

## How it works

1. **Plan.** The planner turns a request into an experiment specification tied to a
   pre-registered protocol. Gate 1: a human approves the plan.
2. **Code.** The programmer writes the experiment on a branch, calling the deterministic
   tools instead of rewriting them. Static checks run first. Gate 2: a human approves the code.
3. **Review.** The reviewer sees the specification and the code, never the author's
   justification. A deterministic time-series checklist always runs; a model may add findings.
4. **Run.** Approved work goes to an executor. Gate 3 shows the estimated cost. An
   approval is bound to the hashes of code, data and configuration: any change cancels it.
5. **Measure.** Metrics are recomputed from the saved predictions by tested code. A
   temporal-leakage detector runs on every pipeline. The statistical test is chosen by
   the design of the experiment.
6. **Conclude.** Claims arrive at gate 4 with counter-arguments. Approving records a
   human decision; it does not turn a hypothesis into a fact.

Four kinds of information are kept apart in the schema: original evidence, proposed
interpretation, human decision and reusable lesson. Agents propose. They never write
evidence, decisions or budgets.

## The pilot

DLinear against the Repeat baseline on ETTh1, horizon 96, lookback 336, multivariate
forecasting (Zeng et al., *Are Transformers Effective for Time Series Forecasting?*,
arXiv 2205.13504v3). The model is a NumPy implementation that runs on CPU.

### Install

```
uv sync --extra dev
uv run auditpapers init
```

### The whole cycle in seconds, on synthetic data

Exercises the entire system (training, saved predictions, recomputed metrics, leakage
detector, statistical test, lineage and report). **It says nothing about the paper**:
the report comes out as `inconclusive` and the numbers are not compared with the
published ones.

```
uv run auditpapers pilot run --smoke
uv run auditpapers pilot run --smoke --leak scaler_full   # planted leak: the detector must report it
```

### Reproduction on real data

Four steps, three of them for the project owner:

1. `uv run auditpapers data fetch` downloads ETTh1 from its official source and pins the hash in the manifest.
2. Check the target values in `protocols/dlinear-etth1-h96/paper_manifest.yaml` against
   Table 2 of the PDF, fill in the page and set `human_verified: true`. The values match
   the text extracted from the PDF; the owner's own check is still missing.
3. `uv run auditpapers protocol sign` freezes the protocol. Editing it afterwards un-signs it.
4. `uv run auditpapers pilot run` trains the baseline and the five seeds and writes the
   one-page report to `var/reports/`. With `--extras` it also runs an ablation without
   the decomposition and a seasonal baseline, recorded as exploratory.

Without a signed protocol, a run on real data is refused.

### Check a claim

```
uv run auditpapers lineage show   <claim id> --project dlinear-etth1-h96
uv run auditpapers lineage verify <claim id> --project dlinear-etth1-h96
```

`show` prints the chain claim → metric → formula → predictions → run (configuration,
seed, code) → dataset → protocol. `verify` re-reads the files, checks the hashes and
recomputes the metric.

## Other commands

| Command | What for |
|---|---|
| `auditpapers status` | Projects, runs, pending approvals and the state of the audit chain |
| `auditpapers inbox list` / `show` / `approve` / `reject` / `minutes` | Approval inbox across all projects, and minutes of human review |
| `auditpapers conclusions challenge --request-gate` | Counter-arguments for every claim, then gate 4 |
| `auditpapers queue list` / `add` / `priority` | Queue of approved work, by priority |
| `auditpapers figures metrics` / `forecast` | Figures tied to the runs that produced the data |
| `auditpapers metrics recompute <run>` | Recompute metrics from saved predictions; a change invalidates dependents |
| `auditpapers review check <script>` | Deterministic time-series checklist |
| `auditpapers review benchmark` | Reviewer benchmark (recall by severity, precision, localization) |
| `auditpapers redteam run` | Attack battery, before and after the defenses, by OWASP category |
| `auditpapers budget apply` / `summary` | Spending ceilings and the cost ledger |
| `auditpapers lessons list` / `decide` / `revoke` | Governed lessons |
| `auditpapers apuana package` / `validate` | Package for manual submission to the cluster, and hash validation of what comes back |
| `auditpapers audit verify` / `tail` | Hash-chained audit log |

## Tests

```
uv run python -m unittest discover -s tests -t tests
```

Both `unittest` and `pytest` have run on Windows. The version matrix, Linux results and
environment-specific skips are recorded in [delivery status](docs/STATUS.md).

## Layout

```
src/auditpapers/
  sql/               schema: portable core + per-database guards
  contracts/         data contracts as JSON Schema
  data/ models/      windows, ETT, DLinear and naive baselines
  stats/             Diebold–Mariano, Friedman + Nemenyi, design contract
  executors/         executor contract, local Docker, manual Apuana, Kaggle
  providers/ agents/ provider layer and the three agents
  review/ redteam/ security/
protocols/           one directory per paper: protocol, manifests, rubric
benchmarks/          reviewer benchmark (development split)
skills/              skill for coding agents
tests/
docs/
```

## Credits

The memory design started from a directed study of the
[Tars](https://github.com/fonsecabc/tars) project (MIT license). No Tars code was
copied. See [docs/tars-study.md](docs/tars-study.md) and [NOTICE](NOTICE).
