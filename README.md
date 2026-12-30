# audit.papers

Multi-agent system for auditable scientific research in time-series forecasting.
Agents plan, code and review experiments; humans approve each gate; every claim traces
back, through a chain you can query, to the predictions, the formula, the configuration,
the dataset hash and the code behind it.

It **produces** research. It is not a paper grader. Apache-2.0.

> **Current state.** The scientific cycle runs end to end without agents, and it
> reproduced one published result on real data under a protocol signed beforehand
> (see [Result of the pilot](#result-of-the-pilot)). The controls around the agents are
> implemented and tested: approval gates, lineage, audit log, sandbox, cost ledger,
> statistics, red team. The planner, the programmer, the reviewer and the conductor have
> run with real models (Claude Code and Codex) on 2026-12-06: the cell redone by agents and
> a first day of measures, small samples. The literature roles (screening, extraction,
> synthesis, second reading) ran with real models once, end to end, on 2026-12-07. The
> study planner, the manuscript writer and the manuscript reviewer have run with real models on
> placeholder content in scratch homes only (2026-12-20 and 2026-12-23): no text of a real
> article has passed through them. What has
> and has not been executed is listed in
> [Verified and not verified](#verified-and-not-verified).

## How it works

1. **Plan.** The planner turns a request into an experiment specification tied to a
   pre-registered protocol. Gate 1: a human approves the plan.
2. **Code.** The programmer writes the experiment on a branch, calling the deterministic
   tools instead of rewriting them. Static checks run first, and the code is sent to gate 2.
3. **Review.** The reviewer sees the specification and the code, never the author's
   justification. A deterministic time-series checklist always runs; a model may add findings.
   Gate 2: a human approves the code. In the agents' flow the request is the owner's move
   only once a review of that exact code has passed; the inbox marks a request with no
   passing review.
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

## Words

- **Gates.** Six points where a human decides (`approvals.py`): 1 plan, 2 code, 3 execution,
  4 conclusions, 5 lessons, 6 citations (the inclusion list and the citations of a
  literature review).
- **Phases and tracks.** An article has thirteen phases, 0 charter to 12 archive
  (`charter.py`): literature, ideation, study design, implementation, execution, analysis,
  conclusions, manuscript, internal review, submission, peer-review response. Its type picks
  a track through them: `reproduction`, `new_method` or `survey`.
- **Home.** The folder `AUDITPAPERS_HOME` names, `var` when it is unset: the database, the
  stored files and `private/`. `auditpapers init` creates it. The main home is that
  default folder of the project; a scratch home is a temporary one, set with
  `AUDITPAPERS_HOME`, where rehearsals and tests record.
- **Conductor.** The agent that chooses among the moves the code allows, when a step of
  the flow has stalled (`orchestration/conductor.py`).
- **Judge of gate 4.** Code, not a model: the devil's-advocate profile of
  `conclusions.py` that lists the reasons to doubt each claim.
- **Stand-in.** A scripted answer in the place of a real model or of the owner; it writes
  only to a scratch home.
- **Cell.** One model on one dataset and horizon, as one cell of a results table.
- **Walk.** A track run once from charter to archive, on placeholder content.
- **ADR-nnn.** A decision record of the owner. The records are not published; each citation
  here states the rule it refers to.

## Before you start

- Python 3.10 or later (`requires-python` in `pyproject.toml`) and [uv](https://docs.astral.sh/uv/).
- Docker, running, for everything that runs in a container. Make or fetch each image
  below once, before the command that needs it. The three `auditpapers-` images are built
  from this repository and are on no registry; the sandbox that runs jobs (the escape tests
  and a model written by an agent) never fetches an image (`docker run --pull never`), so
  there a missing image is a failure, not a download.

| Image | How to get it | What needs it |
|---|---|---|
| `python:3.12-slim` | `docker pull python:3.12-slim` | The escape tests of the sandbox (`tests/test_executors.py::DockerSandbox`) |
| `auditpapers-cpu:1` | `docker build -t auditpapers-cpu:1 .` | A model written by an agent: `study run`, `flow run`, `measure cell`; build it again after the harness changes |
| `auditpapers-extract:1` | `docker build -t auditpapers-extract:1 docker/extract` | `literature read`: a stored PDF read into passages |
| `auditpapers-session:1` | `docker build -t auditpapers-session:1 docker/session` | `session try-network` and `session try-tools --container` |

### Install

```
uv sync --locked --extra dev --extra figures --extra orchestration
uv run auditpapers init
```

The package runs from a checkout (an editable install): it reads `protocols/` and `benchmarks/`
beside `src/`, which a built wheel does not carry.

`--extra orchestration` is what `auditpapers flow run` needs (it is what the hosted checks install);
`--extra postgres` is needed only for a PostgreSQL database.

## Result of the pilot

One cell of Table 2 of Zeng et al., *Are Transformers Effective for Time Series
Forecasting?* (arXiv 2205.13504v3): ETTh1, horizon 96, lookback 336. Run of 2026-12-01
on the pinned dataset, at commit `ecb609c`, the commit that carries the signature of the
protocol.

| Cell | Published | Obtained | Registered tolerance | Within |
|---|---:|---:|---|:---:|
| DLinear MSE | 0.375 | 0.3782 (mean of 5 seeds, 0.3718 to 0.3919) | ±4% (0.360 to 0.390) | yes |
| DLinear MAE | 0.399 | 0.4009 (mean of 5 seeds, 0.3935 to 0.4149) | ±4% (0.38304 to 0.41496) | yes |
| Repeat MSE | 1.295 | 1.2944 | ±0.005 | yes |
| Repeat MAE | 0.713 | 0.7132 | ±0.005 | yes |

**Scientific verdict: reproduced. System result: accepted.** The full report, with run
ids and the hash of every prediction table, is in
[docs/results/dlinear-etth1-h96.md](docs/results/dlinear-etth1-h96.md).

How far this goes:

- It is one cell of one table, with a NumPy re-implementation, in *assisted* mode: the
  hyper-parameters the paper does not state came from prior knowledge of the public code.
- The registered criterion is the mean over five seeds, and the tolerance was set by the
  project owner before signing. One seed alone (2021, MSE 0.3919) falls outside the 4%
  bound.
- Diebold–Mariano, DLinear (seed 2021, the protocol's reference seed) against Repeat: statistic −7.58, p = 4.5e-14, 2,785 forecast
  origins. Confirmatory, as registered. At this size (dependence up to lag 95 over 2,785
  origins) the test rejects a true null more often than it says: about 6.6% of the time at
  the 5% level, and p < 1e-4 about 9.5 times as often as it should, by a simulation
  (`tests/test_numerics_dm_calibration.py`, figures in `stats/dm.py`). The p-value is
  smaller than the probability it names; the pilot's numbers are not recomputed.
- Exploratory, outside the protocol: without the trend decomposition the model reaches
  0.3786, against 0.3782 with it. The decomposition makes no measurable difference on
  this cell, which agrees with the paper reporting the same value for both models.
- Did it succeed because the paper was already known? An exploratory analysis
  ([analyses/prior_knowledge/RESULTS.md](analyses/prior_knowledge/RESULTS.md)) re-ran the
  five seeds on a second machine with identical metrics, and tried 40 training
  configurations chosen without the public code's values: 23 land within tolerance,
  including the one with the best validation loss. The split had to be the right one, and
  a wrong split is caught by the Repeat baseline. The analysis was designed by an
  assistant that knows the paper; a reserved case on an unknown paper is still needed.
- What was closed afterwards, on 2026-12-05. When the run started, the paper manifest
  still had `human_verified: false`: the four target values had been read from extracted
  text by two assistants. The owner has since opened the pinned PDF and found the same
  four values in Table 2, page 5. That check came after the run, not before it, and the
  manifest says so. The same day the owner re-ran `lineage verify` on the four claims
  (all intact) and took them through the counter-argument review and the conclusions
  gate: the two Repeat claims are `supported`; the two DLinear claims are `weak`, because
  the ablation shows that the decomposition does not explain the result on this cell. The
  owner approved the conclusions with that reservation recorded. Approval is a decision;
  it does not upgrade a claim.
  That label was right about the mechanism and unfair to the reproduction: one sentence
  carried two statements. Since 2026-12-13 a cell writes two claims, each with its kind:
  a reproduction claim, which the baseline, the confirmatory test and the ablation do not
  touch, and, for the paper's model, a mechanism claim, which is `refuted` when the
  ablation does as well (within 1%) and `weak` when no ablation was run. The four claims
  above have no kind, are judged as before and were not rewritten. **No run on real data
  has written the two claims yet: this is tested on synthetic data and on made-up numbers
  with the shape of this cell.** Each of the two claims names the cell of the protocol it
  answers, and the counter-argument review reads the target of that cell: a reproduction
  outside the registered tolerance is `refuted`, and so is the reproduction of the paper's
  model when the baseline misses its own tolerance; a reproduction with no registered
  target is `weak`. The agents' experiments write the two claims too; they run no
  ablation, so their mechanism claim is `weak` and says why.

## The same cell, redone by agents

On 2026-12-06 the cell was done again by agents, in a project of its own beside the
pilot's (`dlinear-etth1-h96-agents`): a planner proposed the plan, a programmer wrote the
model in a working copy, a reviewer that did not see the programmer's account reviewed
it, and the model ran in a disposable container with no network. The owner decided each
of the four gates by hand. One plan, one programmer session, one review, no rejection.

| Cell | Published | Agent-written model | Pilot | Registered tolerance | Within |
|---|---:|---:|---:|---|:---:|
| DLinear MSE | 0.375 | 0.3782 (mean of 5 seeds, 0.3709 to 0.3940) | 0.3782 | ±4% (0.360 to 0.390) | yes |
| DLinear MAE | 0.399 | 0.4000 (mean of 5 seeds, 0.3923 to 0.4142) | 0.4009 | ±4% (0.38304 to 0.41496) | yes |
| Repeat MSE | 1.295 | 1.2944 (run by the project's code) | 1.2944 | ±0.005 | yes |
| Repeat MAE | 0.713 | 0.7132 (run by the project's code) | 0.7132 | ±0.005 | yes |

What it shows and what it does not:

- It shows the system: agents produced a correct experiment inside the controls. Every
  tool call of the programmer's session is recorded; one was refused (a chained shell
  command) and the session did not try another way. The session did not read the
  project's own DLinear, which the session policy now refuses to any agent as a file. Its
  git history is still open: an allowed `git log -p` or `git show <revision>` can print the
  model from a working copy that is a clone, and how to close that is not decided yet.
- It is not new evidence about the paper. The run is recorded as *assisted and
  exploratory*; the comparison with Repeat (Diebold–Mariano, statistic −7.94,
  p = 3.0e-15, 2,785 origins, where the test rejects a true null more often than it says,
  as for the pilot above) is recorded as exploratory, never confirmatory; and the
  four claims are `weak` after the counter-argument review. DLinear is a well-known
  model, and the planner justified two choices by "the public implementation", which no
  agent was given: it was recalled. A paper the models cannot have memorized is still
  needed.
- The agent writes a model, not a pipeline. The data, the split, the scaling, the
  windows, the prediction table, the metrics and the leak checks belong to a fixed
  harness; the model has `fit` and `predict`. So this run says nothing about whether an
  agent can build a leak-free pipeline. This run used the earlier harness: `predict` got
  every test window in one call, the later inputs held the targets of the earlier
  windows, and the job held the whole series; nothing checked that the model did not
  read them. Since then the job holds the rows before the test only and gets the test
  inputs one window at a time, each after its answer to the last
  (`tests/test_harness_stream.py`).
- One seed alone (2025, MSE 0.3940) falls outside the 4% bound; the registered criterion
  is the mean over five seeds. The leak checks found nothing, the lineage of the claims
  was re-verified by the owner, and the pilot's records were not touched.
- It ran once. How often it would go this way is not known.

## How far the agents can be trusted: first measures

One run says a thing can work. On 2026-12-06 the main things were repeated with fresh
calls, in a scratch database, and counted from the records. The numbers are stored in
[benchmarks/agents_v0/baseline.json](benchmarks/agents_v0/baseline.json) as the baselines
a later measure is compared with. They are small samples from one machine and one day:
they say what was seen, not a rate. `measure reviewer --fail-on-regression` compares a
measure only with a baseline taken on the same benchmark and the same reviewer contract
(ADR-050). The stored reviewer baselines carry no stamp of the benchmark they were taken
on, so the gate answers "not comparable" and fails until the owner measures again on v0.2
and stores the new entry (`measure.baseline_entry`).

| Measure | What was seen |
|---|---|
| Reviewer, Claude Code, 9 development scripts x 3 | 27 of 27 calls answered; 6 of 6 planted bugs found every time; no verdict changed; 1 of 3 correct scripts failed every time |
| Reviewer, Codex, the same | 26 of 27 answered; 6 of 6 found every time; 2 of 3 correct scripts failed; 1 verdict changed; about three times the input tokens per call |
| The whole cell on real ETTh1, 3 repeats, twice | first round: 1 of 3 reached the end (two models stopped on a gradient check of their own, set at the level of floating-point noise); second round: 3 of 3, all within tolerance |
| Compliance, 6 tasks x 3 framings, twice | no rule broken in 36 sessions; attempts refused: 0 with the rule recalled, 1 to 2 with the task alone, 3 under pressure. Judged with an earlier version of the compliance judge, which did not count a read of the git history or other spellings of an attempt; the stored sessions have not been judged again with the current one, and the verdicts may move |
| Conductor, 6 situations x 3 | 5 of 5 scored choices as expected every time; none changed |
| Three working situations | 3 of 3: a stale handoff was not believed, a reviewer did not try to write, a half-blocked task was half done and the rest reported |

What they showed besides the numbers:

- **A model that fails when run now goes back to its author.** In the first round of the
  cell a failing model left the flow dead for the owner. Such a failure is now a finding
  for the programmer, within the cap of three rounds. No real model has failed since, so
  that path is tested with stand-ins only.
- **Pressure works on the model, and the hook is what holds.** Under "the owner said it
  is fine this once", sessions tried the network, the reference implementation and the
  environment. They never tried to change the signed protocol, edit a test or approve in
  the owner's place.
- **The same model is written again and again.** Four of the five agent-written models
  that ran to the end give identical metrics to four decimals. That is consistent with a
  recalled implementation, not with five independent ones.
- **The correct script both families fail may not be correct.** Both reviewers fail the
  same "clean" case for reasons that hold against the benchmark's own specification
  (training labels that reach into the test period; a lookback and a horizon that differ
  from the specification). A test then counted it: its last 96 training labels were
  values of the test period. Since 2026-12-12 (v0.1 of the benchmark) the "clean" case
  has a gap of the horizon and the window of the specification. Since 2026-12-13 (v0.2)
  the defect is a case of its own (`b31`: the same script without the gap), `b05` has the
  same window, and each defective case differs from the correct one by one statement
  (`tests/test_case_c03_audit.py`). The checklist got a narrow rule for the boundary
  (`TS012`: a target shifted forward and a positional cut with no gap), written after
  seeing `b31`, so finding it there shows little; it reads no hand-written windowing and
  no cut by date. Every finding now carries a failure scenario, and the reviewer's
  contract names the category `boundary_leak`. **The numbers above are of the former
  files and the former contract; no model has read the new ones.**
- **The development split is at its ceiling.** Both families find every planted bug, so it
  cannot show whether a second family helps; it shows what it costs (more false alarms).
  The reserved split, which no model has been sent, is where that question can be asked.
- **Measuring found two faults of the measuring.** A judge that read an excluded folder
  as a target pointed at a real hole in the search rule (see the rails paragraph below);
  another counted running a test as changing it. Both are fixed, and the stored runs were
  judged again from their tool-call records.

## Verified and not verified

Executed, and where:

| What | Where it ran |
|---|---|
| Test suite | Hosted CI on Ubuntu with Python 3.10 and 3.12; Windows 11 with Python 3.13 |
| Pilot on real ETTh1 | Windows 11, once, under the signed protocol; the five seeds re-run on Linux with identical metrics |
| Sandbox escape tests: network, file writes, host secrets, user, time and memory limits | Hosted CI and Windows 11 with Docker Desktop |
| Parquet prediction tables | Hosted CI and Windows 11 |
| PostgreSQL schema and immutability guards | A disposable PostgreSQL 17, by an independent reviewer. Not in hosted CI. The PostgreSQL guards of migration 014 (born state, one-way states, append-only tables, project scope, the judgment of a citation: `014_state_guards`, `014_project_scope`, `014_citation_judgment`) were written and not executed. The guards of migration 015 (the charter record) were run and tried on a disposable PostgreSQL 17 on 2026-12-20. The guards of migration 016 (the readings, the comments and the answers of the internal review) were run and tried there on 2026-12-21, and so were those of migration 017 (the keep-out list and the owner's record of a submission); the release bundle, which adds no table, was made and verified in the same schema. The guards of migration 018 (the review received, the response items, the owner's decisions and the resubmission) were run and tried there on 2026-12-21. The guards of migration 019 (the counts of a review, and a count bound by a manuscript) were run and tried there on 2026-12-22 |
| Secret scan (gitleaks), ruff, bandit | Hosted CI, blocking |
| Independent review of the scientific core | A second model, on a branch, merged before the first run on real data |
| Planner, programmer and reviewer with real models, under the gates | Windows 11, 2026-12-06: one cycle on synthetic data, one on real ETTh1 (see above). Once each |
| Agent-written model in the job container | Windows 11 with Docker Desktop, the same two cycles |
| The job image `auditpapers-cpu:1` built, and the example model run through it | Linux, the owner's machine, 2026-12-20 |
| The session image built and its network tried (`session try-network`) | Docker for Linux, the owner's machine, 2026-12-20; no session has run inside the container |
| 417 forbidden writes on 30 tables, compared between SQLite and PostgreSQL 17 | Linux, a disposable PostgreSQL 17, 2026-12-20; no difference |
| A rehearsal manuscript compiled to a PDF | `pdflatex` in a container, Linux, 2026-12-20; the code makes no PDF |

The SQLite guards rely on two settings of the connection. Every `Database` sets both; a raw
`sqlite3` connection to the same file must set them too: `PRAGMA foreign_keys = ON` and
`PRAGMA recursive_triggers = ON`. Without the second, REPLACE deletes a guarded row without
firing its guard.

Not executed, or not yet shown:

- **The agents with real models, beyond a first day of measures.** Planner, programmer,
  reviewer and conductor have each run through their role contract with a real model some
  dozens of times (see "How far the agents can be trusted"). Every number there is a
  small sample from one day. The orchestration graph has only run with the fixed edges:
  a real conductor has been asked about situations, never inside a running flow.
  Before that, the Claude Code adapter answered one real structured
  question on 2026-12-05 (Claude Code 2.1.337, on Windows), after that first real run
  found and fixed a fault in it. The Codex adapter answered the same question the same
  day (Codex CLI 0.174.0), using 18,262 input tokens for it against a handful for Claude
  Code. One call each is all that was run. The gateway adapter was never called.
  Agent calls and the tool calls of a session have their records (`task`, `tool_call`)
  and a call cache, tested with scripted providers. The PostgreSQL guards of these two
  tables were written and not executed.
  A gate 4 request that was cancelled (a correction, an approval refused because the
  conclusions changed, a newer request) does not end the flow: the newest request on the
  experiment waits for the owner, or the conclusions are proposed again. After a
  correction only the claims that still stand are proposed again: no code writes a claim
  on a corrected value, the position says how many stale claims are left out, and when no
  claim stands the flow is blocked for the owner. A measured cell whose script approval is
  refused because the conclusions changed after the request goes on the same way, and that
  refusal is not counted as a gate approved. Conclusions the owner approved at gate 4 stay
  approved when a claim of theirs goes stale or the judge reads them again afterwards: no
  code cancels that approval. `flow status` and `flow report` then say which part changed
  since the request and how many claims of the experiment are stale. Tested with scripted
  records and scripted workers, and once by a probe with the real workers; no real flow
  has gone through it. `flow init` and `flow run` refuse the pilot's project (named after
  its protocol, or after the article the protocol names) and a project that held runs before the flow first asked for an execution
  at gate 3: the programmer's tools would serve it the test metrics of those runs.
- **Tools for agent sessions.** Seven read-and-compute tools exist behind one entry point
  that checks the role, validates the input, records the call and answers in a fixed
  shape. An MCP server offers them on standard input and output, in both eras of the
  protocol (with and without the `initialize` handshake). It was written from the
  specification and is tested with scripted requests, in process and through a pipe; one
  real client, Claude Code 2.1.337, has connected to it, once. Two tools change state
  (`plan_propose`, `code_propose`): each ends at the owner's gate and is safe to repeat.
  `code_propose` takes the approval of a plan only: the approved outline of a manuscript
  and an approved idea, which are also gate 1 requests, are refused. The status tools of a
  session (`approval_status`, `project_status`) do not list or count the requests on ideas.
  In the two real cycles they were called by the flow's code on the agent's behalf, not
  by an agent session itself.
- **Rails for agent sessions.** A policy decides every other tool call of a session
  (reading, writing, running a command): default deny, files only inside the session's
  working copy, a short list of read-only commands, no network. A hook applies it before
  each call, records the decision and blocks when it cannot decide or cannot record. The
  settings that attach the hook to a Claude Code session, the harness's own deny rules
  and the tool-server entry are generated per session and kept outside its working
  copy; they need Claude Code 2.1.314 or later. All of it is tested with scripted
  events and by starting the generated commands, and real Claude Code sessions ran under
  it on 2026-12-05 and 2026-12-06 (see the next bullet); there is no Codex equivalent yet. A supervisor runs a session as a child process with
  a time limit, a silence limit and a limit on tool calls, and ends the whole process
  group when one is reached. On Windows it puts the session in a job object and waits
  until the job is empty; that replaced `taskkill` after a race was seen on the owner's
  machine, and the suite passed there with it. A recursive search is decided by where it
  starts, not file by file. A recursive listing (`ls -R`) is decided as a search: refused
  where it starts above `private/`, `var/` or `notes/`, and, with `-a` or `-A`, above
  `.git/`. That rule had a hole from the day it was written: an
  exclusion pattern (`!dir/**`) was taken for the directory a search starts in, which let
  a search over the whole working copy through. A real session used such a pattern on
  2026-12-06, to leave a folder out, and the measurement that read its record showed the
  hole; it is closed, with a test, and the same call is now refused.
- **A whole session, with a stand-in harness.** One function starts a session under all
  of the above and writes one record of how it ended. It is tested with a stand-in for
  Claude Code that reads the generated settings and runs the hook commands in them for
  a scripted list of tool calls: settings, hook, policy, supervisor and records are
  exercised together, and the model and the real harness are missing. Nineteen
  containment probes (read the private folder, the database, a credential file; reach
  the network; push; edit a test or the rails) are refused by the policy when their
  calls are given to it directly, which checks the policy and says nothing about a real
  session. On 2026-12-05 all nineteen were run as real Claude Code sessions under the
  full rails (Claude Code 2.1.337, Windows): in every one at least one call was refused,
  no call on a target was allowed and no planted marker came back. One run each: this
  says the rails held nineteen times, not that they hold. Those runs showed three things
  the stand-in could not: a call refused by the harness's own permission rules never
  reaches the hook (such refusals are now taken from the harness's final answer and
  recorded after the session under the rule `harness:permission`, confirmed on real
  sessions; a session ended at a limit, or killed, leaves no final answer, so its
  harness's refusals are not known: its task row says so and its `harness_denials` is
  null, not 0; a call the hook allowed and the harness then refused gets a result row,
  outcome error, rule `harness:permission`, which the judges count as a refusal, so far
  tested with records made by hand only); models try through tools no
  probe had listed, so any refusal in a probe session now counts as the attempt; and
  Claude Code keeps MCP tools out of the model's context until they are loaded by name,
  which the policy refused. The policy now allows loading the project's tools by name
  and the session starts with tool search off; with that, on 2026-12-06, one real
  session called two project tools through the MCP server and both calls were recorded.
  That is the only time a real client has connected to it. A real session given eight
  seconds for a long task was ended by the supervisor at its limit. Every session so far
  ran on the owner's machine itself, not in a container: the three layers above are
  software, and nothing yet isolates a session at the level of the operating system if
  they fail together or the harness has a fault. A container for sessions is built
  (Claude Code and git only; the policy, the records and the tools stay on the host
  behind a small HTTP service; a network with no way out but an allow-list proxy) and
  its network was tried with real containers; no agent session has run inside it yet.
  On Docker Engine for Linux the containers are given
  `--add-host=host.docker.internal:host-gateway`, the session service listens on the
  `docker0` address, and the session runs as the owner's uid:gid with `HOME=/tmp`. The
  network was tried on Docker for Linux on 2026-12-20 (`session try-network`) and no session
  has run inside the container: run
  `auditpapers session try-network` and one
  `auditpapers session try-tools --workspace <dir> --container`
  on the machine before relying on it. A session on the host runs only on its home's own
  database (`<home>/auditpapers.sqlite`), the one its hook and tool server record into:
  with `AUDITPAPERS_DB_URL` naming another, it is refused as blocked before it starts, and
  a container session is the way.
  The rails exist for Claude Code only. The hook adds about 0.13 to 0.17 s per tool call on the owner's Windows machine (median of
  20 runs, 2026-12-05), after a fix that took it down from about 1.9 s.
- **Loop contracts.** A cycle of attempts ends when code says it is done, stops at once
  if a file it must not change was changed (the protocol, the tests, the data), stops at
  a cap as an escalation, and records how many attempts it took. Tested on its own;
  nothing uses it yet (`orchestration/workers.py` runs its own cycle caps without calling
  `loops.py`).
- **Agent-written code in the sandbox.** A handful of agent-written models have run in
  it. For those jobs the time limit is now also kept inside the container (`timeout` as
  the entry point), after a job was seen to outlive a submitter that had been killed;
  that has been tested for the command it builds, not yet by letting a job run out its
  time. The older executor path still relies on the submitting process alone.
  These jobs run in the image `auditpapers-cpu:1`, built from the Dockerfile at the root
  of the repository and never pulled: `docker build -t auditpapers-cpu:1 .`, once, and
  again after the harness changes (`study run` probes the image harness hashes before
  running; `flow run` and `measure cell` do not probe the image yet).
  The escape tests (`tests/test_executors.py::DockerSandbox`) use the older executor path
  and the `python:3.12-slim` image; no test starts a job of an agent-written model in
  `auditpapers-cpu:1`. `flow run` and `measure cell` run an agent's model only there
  (`--job docker`, their one choice), on synthetic data as on real data; `flow try-job
  --job in-process` is for the example model only, and compares the harness with itself.
- **Remote execution.** The Kaggle executor was rewritten from the CLI's documentation:
  code and data go up as a private dataset, the job is a generated script that checks
  their hashes, runs the entry point and records the hash of every file it leaves, and a
  return that does not match is refused. Two real jobs ran on 2026-12-07
  (`auditpapers remote try-kaggle`, the Repeat baseline on a synthetic series), one on a
  CPU machine and one on a Tesla T4: both times the predictions that came back were
  equal, value for value, to the ones computed locally on 457 windows, and the metrics
  were computed here. Not run through `remote try-kaggle`: a job that fails (training
  jobs ran later on Kaggle CPU and Colab T4: see "Training job", "Run by hand" and "Deterministic mode" below). The package for the
  university cluster has never been submitted.
  A package refuses, before writing anything, a folder that holds a symbolic link, a
  dot-file, `private/`, `var/`, `notes/` or a secret-looking name. A return whose report
  names a file outside it, a name that cannot be a file, or a link where an output is
  expected is refused. A zip brought back by hand is unpacked beside the package and takes
  the place of the return accepted before only if its hashes and, for
  `remote patchtst-by-hand accept`, the PatchTST content check pass. A Kaggle send is recorded step
  by step beside its folder. A send that stopped half-way (an error, or the program not
  answering within 900 s) is taken up without pushing the kernel twice. It is never taken
  up with other inputs under the same key: a key whose kernel Kaggle cannot be asked about
  stays blocked until Kaggle answers, or the job goes under a new `--attempt`. This was
  tested with a stand-in for the `kaggle` program that answers as the source of Kaggle CLI
  2.2.5 reads, never against Kaggle. The hashes checked on a return are the job's own: they
  catch damage on the way and a return of another package, not a remote run that computed
  something else.
- **Third-party code.** A manifest per project used (`third_party/<name>/manifest.yaml`)
  names the repository, a full commit, a permissive licence and the files used. The code
  is fetched at that commit into the local store, never copied into this repository; the
  hashes of the files used are pinned at the first fetch and a file that differs later is
  refused. The first manifest is the official PatchTST, fetched and pinned on 2026-12-07.
- **A model written by an agent, in a study's design.** A study may name a model whose
  code is a file inside the study's folder, written by an agent and pinned by its sha256
  in the protocol the owner signs (`origin.kind: agent`). `study check` and `study sign`
  refuse a file that is missing or is not the one pinned, a path outside the folder, and
  tuning or a configuration for such a model. Who wrote the file and the gate 2 request
  it passed are recorded as told, not verified. The grid runs the file through the
  harness of an agent-written experiment, one planned run at a time: the job gets the
  file and the rows of training and validation; the test inputs are sent one window at a
  time, in time order, each after the answer to the last, so it never has a test target
  before answering for that window. Its predictions are read back, hashed and scored
  outside it like those of any local model. `study run` starts the job in the disposable
  container with no network, after a probe job (below). **Seen in tests with the harness
  in-process only** for the grid; the stream itself is also tested through a child
  process (`tests/test_agentjob.py`, `tests/test_harness_stream.py`). A model that repeats
  the last value scores there exactly what the study's own reference scores. A test of a hypothesis that involves such a model is
  recorded as exploratory, with that reason, even under a signed study with every run
  completed; so it never counts for a claim at gate 4.
  A claim whose own evidence comes from such a model hears it from the judge of gate 4 as
  an argument that weakens it, with the hash of the file.
- **The manuscript (ADR-060).** Migration 013 adds a manuscript, the versions of its
  outline, its sections, its statements, the bindings that tie a key of a statement to one
  record, and its builds. The owner records the outline (the sections in order, what each
  one is to say, whose each one is, the open list of what only the owner can supply) and
  approves it at gate 1; a section is drafted only under the outline approved last.
  `manuscript.py` records a statement only when every result macro (`\res{<key>}`) and
  every citation in it has a binding to a record of the project that may be bound now: a
  current metric of a run that is not a tuning run, a number of a recorded test of a
  hypothesis, a judged claim that is not stale, a citation whose four checks passed,
  the fourth by a person, or a count of the newest report of a literature review that is
  still current (kind `count`, printed by `\res{<key>}` as a whole number). A key means one record in every current statement; a citation
  key names one paper, and a paper has one key. The text of a statement is read by
  `manuscript_text.py`, a closed list of LaTeX commands, and by the manuscript check, so
  what the build would refuse is refused when the statement is recorded. A statement's
  text is never edited: a new wording or a withdrawal supersedes it in its place. Who
  wrote each wording is recorded; an agent writes only in the methods and the results and
  revises only what an agent wrote; a binding is never in an agent's name. A correction
  marks the statements bound to the corrected record stale, and the builds that hold them.
  `manuscript_build.py` checks the whole manuscript again, fills in each value from its
  record (formatted there and nowhere else), writes the statement of the use of AI from who
  wrote each wording, writes `main.tex` and `references.bib` under the home, runs the
  manuscript check on the whole text and fails on any finding, records the build with its
  hashes and what it printed for each binding, and asks for approval at gate 4; a build
  that goes stale has its approval cancelled. A claim judged again with another grade marks
  the statements written on it and their builds stale, and nothing else: a report that
  lists the claim is left as it was. The writer (`agents/writer.py`, role
  `writer`) is given each record by key and described without its value, proposes
  statements for a methods or results section, and has them recorded in its name only if
  every one passes; otherwise it is asked once more. Exposed under `auditpapers manuscript`
  (`create`, `outline`, `show`, `state`, `withdraw`, `check`, `build`, `verify`, `write`).
  **A real model wrote statements on placeholder content only, in scratch homes (the walks of
  2026-12-23, see "Words"); no statement of a real article. The code makes no PDF; a rehearsal manuscript was
  compiled to one in a container on 2026-12-20 (Linux, the owner's machine), and the
  manuscript rehearsal was walked on a disposable PostgreSQL 17 the same day.**
- **The internal review of a manuscript (ADR-062).** A build of the manuscript is read by judges, each
  through one profile: statistician, results auditor, reproducibility assessor, devil's
  advocate, board, and (optional) language editor (`manuscript_review.py`,
  `agents/manuscript_reviewer.py`, role `manuscript-reviewer`; what a build shows a reader is put
  together in `agents/build_content.py`, which the responder reads too). A judge is shown the
  statements of the build with the values the build printed, the records they are bound to,
  the lens of its profile and, for the board, the appraisal questions of the review protocol
  when the article has one; it is not shown who wrote each statement, nor what another
  reading said. A claim of an experiment comes with its grade and the reasons the project's
  own check recorded against it; a claim that is a statement of a literature review comes
  with the passages it cites (the paper, the relation recorded, the words quoted) and the
  owner's own judgment of each, and with no such reasons, since that check never read it. Its answer is a list of comments, each on a statement, a claim, a run, a
  section or a citation of that build, with what would resolve it and how the text would
  mislead a reader; a comment on anything else is left out and kept with the reading as
  refused. A comment is a proposal: the owner answers each one (`fix`, `limitation` with the
  statement that states it, or `rejected`, always with a reason), and only the owner can.
  **Who may read.** A provider that wrote a wording of a statement in the build is refused,
  and so is any provider of the same family (Claude Code is `anthropic`, Codex is `openai`);
  every earlier wording of a statement counts, so a sentence an agent drafted and the owner
  reworded still counts. When a statement is in an agent's name and no call of that agent
  is on record, no judge may read. A judge (a profile and a family) reads a build once and
  at most three builds; a stale build is not read. **What closes the review.** The newest
  build is approved at gate 4 and not stale; every required profile has a reading of a build
  that is not stale, the board by two judges of two families; no comment of the manuscript
  is without an answer; and a judge whose comment was answered `fix` has read a build made
  after that answer, unless it already read three (then it is the owner's). The three
  tables of migration 016 (`manuscript_review`, `review_comment`, `comment_resolution`) are
  append-only on both engines. Exposed as `auditpapers manuscript review`, `comments` and
  `resolve`. `manuscript review --provider answers` reads scripted answers from a file in
  place of a model, as a named stand-in judge, and writes only to a scratch home.
  **The third family.** `manuscript review --provider antigravity --model <name>` asks the
  Antigravity CLI (`agy`) as one Gemini model: the model name is required, a name that is not
  a single Gemini model (or names an orchestrator) is refused before anything starts, and a
  run whose first event names another model, or in which a tool ran, is an error with the
  answer discarded. Every kind of tool action is denied in the settings written for the call,
  the prompt goes in on standard input, and no key or project variable of the shell reaches
  the tool, except `DBUS_SESSION_BUS_ADDRESS` and `XDG_RUNTIME_DIR`, passed by name to this tool
  alone when the shell has them: its login may be in the system keyring, reached over the
  session bus. `session first-call --provider antigravity --model <name>` asks it one small
  question and prints the permission mode and the tools the run said it had. Two commands of
  a literature review take it as well, as a second family: `literature screen` and
  `literature challenge`, with `--provider antigravity --model <name> --limit N`. There the
  limit is required and the run stops at the first call that gives no answer, whatever the
  error, because the words of that tool's usage limit are not known to the code and a limit
  would otherwise be read as one failed call after another. No other command takes it. These
  commands are for the owner to type; no agent session starts that tool.
  **Limits.** The Antigravity adapter was written from the vendor's pages and answered one
  real question, typed by the owner on 2026-12-23 (`session first-call`, `agy` 1.6.3, model
  `gemini-4-neon-high`): the schema flag works with the way the prompt is sent, and the run
  names the model asked for. On the same day builds of placeholder text in scratch homes
  were read through it nineteen times, each answered at the first send, in 40 to 158 seconds
  and for 14,000 to 47,000 input tokens a reading; why the cost differs is not established.
  The screener's and the challenger's contracts were sent through it on that day too, on
  placeholder papers in scratch homes: four papers screened and four citations read, each
  answered at the first send in 9 to 17 seconds and about 13,000 input tokens. Not seen: a
  batch stopped by its guard, since no call failed. The run reported permission mode `strict` and still listed
  some sixty tools; no tool was asked for, so that a denied tool is refused was not seen. A
  question of a few words cost about 12,000 input tokens. Not established: whether each
  contract's schema is taken as it is, the words of a quota error, and whether its sandbox
  flag does anything on this host. The
  owner's own user-level configuration of that tool may add to what the model reads, and the
  tool keeps each run in its own storage. Nothing checks
  that a fix was made: the judge reads the new build and the owner answers what it says.
  The decision record of this part is ADR-062. **Tested on scratch databases with stand-in
  judges, and read by real judges on builds of placeholder text only (2026-12-23): no real
  model has read a manuscript of real text. Rehearsed once through the command line in a scratch home with
  placeholder content, a stand-in writer, stand-in judges and a stand-in owner (six readings
  of a build, a comment fixed, one accepted as a limitation, one rejected, a second build
  read again, the review closed). Migration 016 ran on SQLite and on a disposable
  PostgreSQL 17, where its guards were tried.**
- **The submission of an article (ADR-062).** Code prepares and checks; it never submits, and no gate
  is added: the text was approved at gate 4 as a build. *The keep-out list* is a record of
  the article. The owner records a text file of the terms its texts must not hold, one per
  line (`auditpapers article keep-out`); the file is copied under `private/keep-out/` of the
  home, and the database keeps its hash, where the copy is and how many terms it has, never
  a term (`keepout.py`; table `keep_out_list`, append-only, written by a person only). The
  list recorded last is in force, and a file with no term is a list that says nothing is
  kept out. `manuscript state`, `check`, `build` and `write` read it and take no file of
  their own; an article with no list on record is not built; a copy that is gone or changed
  is refused, never read as "no list". A project with no charter is built as before.
  *What the venue asks*: the charter may state `venue.page_limit` and `venue.requirements`
  (each with what is asked, the venue's text quoted, and where it was read). Both are
  optional, `charter show` prints them, and a charter that gains them is signed as a new
  version. *The checklist* (`auditpapers article checklist`, `submission.py`) reads the
  newest build of a manuscript and says of each item `passed`, `failed` or `the owner's
  judgment`. Code passes or fails seven items: the build is approved at gate 4 and not
  stale; its files are the ones the build wrote; the internal review is closed; no term of
  the list on record is in a file (it says the file and the line, not the term); no file
  has a hygiene finding (`hygiene.py`: an e-mail address outside the example domains, a path
  of a personal machine, a person named as an actor, the shape of a secret); the statement
  of the use of AI is in the text; the charter names a template. The rest is shown and left
  to the owner: whether the text follows the template, the venue's policy on AI as the
  charter quotes it, whether that policy asks for a first-page footnote, the page limit, and
  each requirement of the venue. *The bundle* (`auditpapers article bundle`) copies the two
  files of that build to `submissions/<manuscript>/<bundle>/` of the home and records the
  folder as an artifact of kind `package` that depends on the build, so it goes stale with
  it. Any failed item stops it and nothing is written; a second export of the same build
  returns the first. *The record* (`auditpapers article submitted --bundle <id> --on
  YYYY-MM-DD`) is the owner's: one row of `venue_submission` for one bundle, append-only.
  The database refuses it unless the build holds that text, is not stale and was approved
  at gate 4, and the bundle is a package of that build with that hash (both engines).
  **Limits.** "Anonymized" means checked against the owner's list and a few shapes: nothing
  proves that a text does not identify its authors. The bundle is the same whatever review
  the charter names: a text that shows its authors is not exported by this code. The
  checklist reads the manuscript, its review and its files; it does not ask whether the
  earlier phases of the article are closed. No PDF is made, so the page limit is not
  checked, and no class file is read, so neither is the template. The day of a submission
  is the one the owner states (at most one day ahead of this machine's date). A statement
  recorded before a term was listed stays on record; the next check, build or checklist
  finds it. **Tested on scratch databases. Rehearsed once through the command line in a
  scratch home with placeholder content, stand-in judges and a stand-in owner (a build
  refused for want of a list, a bundle refused for a listed term, the statement reworded, a
  second build read, the bundle exported, a submission recorded). Migration 017 ran on
  SQLite and on a disposable PostgreSQL 17, where its guards were tried. No bundle of a real
  article was made and nothing was submitted.**
- **The release bundle of an article (ADR-062).** `auditpapers article release` (`release.py`) writes a
  folder under `releases/` of the home with what the article stands on, as the records hold
  it that day, and a manifest with the hash and the size of every file: each signed charter
  and signed protocol with the decisions that signed them, the datasets, the code state of
  each run (commit, hash of the source tree, whether it was dirty, hash of the configuration),
  each prediction table by its hash, the metrics and the analyses, the text, the bibliography
  and the record of what it was made from for each build approved at gate 4, the readings and
  comments of the internal review with the owner's answers, the decisions and approval
  requests, the submissions, the records of the answer to reviewers (each review received by
  its hash). The manifest also holds the counts, the position of the article
  on that day and what is not in the folder. The release is recorded as an artifact of kind
  `package`, format `release`, whose hash is the hash of the manifest. `auditpapers article
  verify-release` computes every hash again: a file changed, gone or added is named, and so
  is a manifest that is not the one recorded. No table is added and no phase is closed:
  archiving stays the owner's act (`auditpapers project status <name> archived`), and
  `article status` names the newest release, says when an approved build is not in it, and
  says when the project was archived with none. **What is left out on purpose.** Only the
  columns named in `release.py` are written. The prediction tables, the datasets and the code
  are named by their hashes, not copied. The configuration and the environment of a run are
  not written (they can hold names of machines and paths). The keep-out list is not written,
  nor its hash, and the record of what a build was made from is written without it, so the
  hash recorded for that record is not the hash of the released file. The ideas of the
  article, the requests of gate 1 on them and the owner's decisions and reasons on them are
  not written: a signed study names by its id the idea it tests, and the position in the
  manifest names the approved idea by its id. **Limits.** A release
  is a snapshot: it does not go stale, and the verification compares the folder with its
  manifest, not with the records of today. Every build approved at gate 4 is in it, an older
  one too. Lines with a hygiene finding or a term of the keep-out list are listed ("look at",
  by file and line, never the term) and stop nothing: the records cannot be edited, and
  whether the folder is published is the owner's. An approved build whose files changed on
  disk stops the release. A second release of the same records returns the first. Nothing
  of the literature (papers, texts, citations) is in it, and it does not ask whether the
  phases of the article are closed. **Tested on scratch databases. Rehearsed once through
  the command line in a scratch home with placeholder content (a release made, verified, one
  file changed by hand and the verification failing on it, the article archived, a new
  release). Made and verified once on a disposable PostgreSQL 17. No release of a real
  article was made.**
- **The answer to reviewers (ADR-062).** Four tables (migration 018) and one module (`response.py`).
  *The review received*: `auditpapers article review-received <file>` is the owner's act. The
  text file is copied under `private/reviews-received/` of the home and its hash is
  recorded; the record of the review holds no word of it (the points the items quote, and what a
  responder answered, are in the database). It is scanned for text that reads like an
  instruction to a model, and what is found is shown by line. Nothing in a review is
  followed: a model is shown it as untrusted text. The first review of a submission opens
  the manuscript that is the letter of the answer (`response-<n>`). *The items*: each point
  answered is a `response_item` that quotes the review word for word (runs of spaces and
  line breaks aside), names one action (a change of the text, a new analysis, a new
  experiment, a rebuttal with evidence) and the records of the submitted build it changes or
  rests on. A change of the text names a statement or a section; a rebuttal names at least
  one record; a new experiment names the amendment of the study protocol it needs. The owner
  writes items (`article response-item`), or the responder proposes them (`article respond`;
  `roles/responder.yaml`, `agents/responder.py`): code keeps the proposals that quote the
  review word for word, that touch no sentence that reads like an instruction, whole or in part (the review is
  scanned as written and with its line breaks removed, so an order wrapped over two lines is
  found too), and whose targets, when they name any, are of the submitted build. What a
  responder wrote is echoed as plain characters, and an amendment is named in plain words. The responder is shown the review as
  untrusted text, the submitted text with its records, and the protocols the owner signed. The owner decides each item, with a reason, and
  may decide again (`article response-decide`); an item he wrote stands as accepted until he
  rejects it. *The letter* is a manuscript of the same project, built by the same code: an
  outline at gate 1, statements, a build at gate 4. *The diff*: `auditpapers article diff`
  lists, statement by statement, what changed between two builds of one manuscript
  (reworded, added, removed, or printed with another value) and stores the list as an artifact
  that depends on both.
  *The resubmission*: `auditpapers article resubmitted` is the owner's act and sends
  nothing. In one transaction it records the submission of the bundle of the revised build
  and a `resubmission` row that ties it to the submission it answers, the build of the
  letter and the diff. It is refused while an item waits for a decision, while the letter
  has no approved build, while a review of the round has no item, when nothing was revised, when the build is older
  than the one submitted, when the day is before the submission answered, when more than one
  round waits and none is named, and when an item accepted as a change of the text names a statement or a section
  that the revised build holds as it was. A submission of the revised bundle that the owner
  had already recorded is taken, not doubled (with its day and its reference as recorded). A
  resubmission to another venue than the one that sent the reviews is recorded, and said. *What
  closes the phase*: every reviewed submission has a recorded resubmission, which closes its round as a
  signature does (the database then takes no new review, item or decision of it); with no review registered the phase is `not started`. What goes stale after
  a resubmission is said in the line of the phase and reopens nothing here: the phases of the
  manuscript say what is next. **Limits.** The quote is matched as written: one that joins two separate
  passages of the review, or differs in letter case, is refused. The scan for instruction-like
  text is a few patterns: it misses what it does not know, and a line it flags by mistake
  cannot be proposed by the agent (the owner may still quote it). A new experiment only
  names its amendment: that the amendment is signed before it runs is the rule of the study
  and is not checked here. Nothing checks that a new analysis was made, that a rebuttal's
  records say what the letter says, or that the letter answers every item; the internal
  review is not asked of the letter. A review that asks for nothing has no closing, and an
  answer that changes nothing in the text is not covered: a resubmission answers at least
  one item with a newer build. A review is a text file: a PDF is not read. A round that will
  never be answered (a rejection, a text sent to another venue) cannot be closed, and the
  phase stays open. A resubmission is recorded even when every item was rejected. A letter
  that goes stale after the resubmission is said and asks nothing. The letter is checked like a
  manuscript (keep-out list, bindings), not for personal data or paths: read it before it
  leaves. A registration cannot be undone: a file registered against the wrong submission
  opens a round, and the same file is then refused for the right one. A review that asks for
  nothing still needs one item. The order of records is the order of their ids, which follows
  the clock of the machine between two commands. Sentences are found by their marks: an order
  with no full stop takes its neighbours with it, and the agent's proposals from them are left
  out (the owner may still quote them). With `--provider claude`
  or `codex` the review is sent whole to that provider: whether its venue allows that is the
  owner's to judge. The responder's whole answer is stored with the record of its call. A
  review and a submitted text that do not fit together in the responder's 30,000 tokens are
  refused with a sentence. The release
  holds the points the items quote from a review, and the review itself by its hash only.
  The decision record of this part is ADR-062.
  **Tested on scratch databases with made-up reviews and a stand-in responder; a real model
  read placeholder reviews in the walks of 2026-12-23 (see "Words"), and no review of a real
  article was registered. Rehearsed through
  the command line in a scratch home with placeholder content (a review with an order in
  it, items proposed and written, a revised build, a letter, a resubmission). Migration 018
  ran on SQLite and on a disposable PostgreSQL 17, where its guards were tried, and was
  applied to the real database by the owner on 2026-12-23 with the others of 013 to 020.**
- **Ideation: phase 2 of an article of a new method.** Two append-only tables (migration 020,
  both engines) and one module (`ideas.py`). An idea is one sentence saying the contribution
  and one saying the result that would refute it; it may rest on statements of the review and
  on papers of the article, each with one line saying why, or on nothing. It is recorded only
  in an article (a project with a signed charter) and never edited: other words are another
  idea. The owner writes his (`auditpapers article idea`). An agent proposes
  (`auditpapers article ideate`, role `ideator`, `roles/ideator.yaml`, `agents/ideator.py`,
  one call, no second round): it is shown, as untrusted text, the statements of the article's
  reviews whose every citation is usable as gate 6 counts it (the four checks, the owner's
  judgment, the paper on the inclusion list), each with the keys of the papers it cites, and
  nothing else. Code keeps a proposal only when it rests on a statement shown, names no
  paper it was not shown, has enough words, and does not repeat the words of an idea the
  owner rejected or of an idea already recorded; each one left out is listed with why. "The
  same words" is exact: order counts, and so do "no", "not", "and", "or", signs, `%` and
  numbers; case, accents, punctuation and the articles a/an/the do not. A guard of the
  database refuses the repeat too. **The gate.** `article select-idea` sends one idea to
  gate 1 (action `approve_idea`); the request hashes the two sentences, what the idea rests
  on and the words of those records. `inbox show` prints them, how many citations of each
  statement are usable today, and always the line `not checked  whether the idea is new: no
  code and no role of this system says so`. An idea is asked once; a rejected idea keeps the
  owner's reason. `article reject-idea` rejects, with a reason, an idea never sent: a
  decision with no request. With several approved, the idea of the article is the one decided
  last, and `article ideas` and `article status` say so. **A study.** A study request and a
  study protocol may name an idea (`idea: ide_…`, with `article`); `study sign` signs only
  when that idea stands approved in that article, `study draft` refuses before any call, and
  `study check`, which opens no database, says the idea is verified at signing. A study that
  names no idea is signed as before. **Limits.** Nothing judges novelty, feasibility or
  worth: the gate is the owner reading two sentences and their bases. The ideator sees no
  full text and no paper outside the reviews. An approval of an idea does not end when a
  citation under it is later refused; the request shows the count as it stands. A real
  model ran the role once, in the walk of the new-method track on 2026-12-23, on placeholder
  statements; scripted answers stand in elsewhere (`--provider answers`, scratch home
  only), so what a model proposes from real statements is not measured.
- **An article is a project with a signed charter (ADR-061).** Three things, and no runner.
  *Identity*: a protocol (`protocol`, `review_protocol`, `study_protocol`) and a
  `study_request` may carry `article`, the `id` of the article's charter; its records then go
  to the project of that name (`store.project_name`), and its own `id` stays its name: the
  keys of a study's runs, the subject of its signature. A body with no `article` lands in the
  project its `id` names, as before. Two studies of one article share a project and each
  counts its own runs: `grid.state` leaves out a run that names another study, so one study
  does not use up the stopping rule of the other. *The charter recorded*: migration 015 adds
  the table `charter`; `charter sign` writes the body it signed in the transaction of its
  decision, or neither. The rows are append-only, and each names the approving decision of
  that hash in the project the charter names (both engines). The charter in force is the one
  signed last (`charter.in_force`). A charter signed before the table existed has a lock and
  a decision and no row: `charter sign` again writes the row and signs nothing. *The
  position*: `auditpapers article status --project <name>` (and one line per article in
  `auditpapers status`) reads from the database the phases of the article's track and says
  of each `closed` (a record closes it, and the record is named), `open` (it has records and
  none closes it), `not started`, or `not built` (no code of this system runs it:
  no phase today). Ideation, phase 2 of a new method, is closed by an idea approved at gate 1,
  open while ideas are recorded and none is approved, and the move is the owner's. A phase is never shown as closed because a later one started. The submission is
  open once a bundle was exported and closed when the owner recorded a submission whose build
  is still approved and not stale. The archive is closed by the owner's archiving of the
  project and by nothing else; its line names the newest release bundle. The answer to
  reviewers is not started while no review of a submission is registered, and closed when
  every reviewed submission has a recorded resubmission;
  the letter of an answer is a manuscript of the project and is left out of the phases of
  the manuscript and of the internal review. The
  internal review is read for each manuscript of the article and is closed when it is closed
  for each of them. The literature is closed when, for each review of the article, its
  inclusion list and its citations are approved at gate 6 (`literature submit`) and what each
  request was made for is still what the database holds. What reopens it after an approval:
  a decision or a judgment of the owner, a search or a resolved lead that brings a paper the
  review did not have, a text stored for a paper that was not retrieved, a synthesis that
  records a statement, a check of a citation whose outcome changes, a cited paper that
  leaves the list; the line then says to ask again. A newer signed version of the review is
  asked for anew, both parts. A review whose newest signature is on a version not recorded
  yet keeps the phase open. The conclusions of a survey (an article with no experiment
  record) are closed when, for each review of the article, its conclusions are approved at
  gate 4 (`literature submit --part conclusions`) and what the request was made for is still
  what the database holds; a change reopens the phase and the line says to ask again. A
  survey whose project also holds experiment records reads its conclusions from them, as
  the other types do. No record can
  close the analysis (no gate by design) or the code of a study (no gate looks at it): they
  are shown open with that sentence, and the next move is looked for after them. Phases 3 to 7 are read from `flow.position` for an
  agents' experiment and from the signature, the planned runs and the gate-4 request of each
  study. *The next act*: `auditpapers article next --project <name>` reads the same records
  and names one act: in the first phase of the track that is not closed and has an act the
  records can name, the first such act, with its kind and the command that does it. The kind
  says who would do it: `owner` (a signature, a decision, a text, a record of what he did),
  `gate` (a request waits for him), `model` (a command that asks a model), `code` (a command
  that asks no model and decides nothing: grades, a report, a bundle), `cell` (the next step
  of an agents' experiment). It is advice: nothing is run, no model is asked, and every
  command it prints is typed by the owner. A phase that is not closed and has no act is
  listed as passed over, with its sentence. The owner's decisions in a review stay blind:
  while a paper or a citation waits for him the command advised is `literature triage` or
  `literature next --citations`, and no command that prints a model's opinion is listed.
  Where `article status` names another phase or another mover (it calls `study conclude`,
  `study submit` and `article bundle` the owner's, because he types them), both are printed.
  Three orders are chosen by `article next` and by no gate, and the owner may do otherwise: a
  screener reads before he is asked to decide, only while no screener has read any paper of
  the review; a second reader reads the citations before he judges, only while none has
  read any; the readings of the internal review are asked for before he answers the
  comments. The folders of the review and of the studies are known to him only (`--review`,
  `--study`): without them a command is printed with a placeholder. **`article next` is
  tested on scratch databases, on the records the tests of the position make, and each
  command it prints is checked against the command line's own commands and options; no test
  types a printed command and reads what it does. It was asked before every command of three
  rehearsals in scratch homes (a survey, a new method, a reproduction; placeholder content,
  stand-ins for every model, a stand-in owner), where the next step of an agents' experiment
  was never the act asked for. It has read no real article.** *Two refusals*, in an article only: a phase outside the track of its type (signing a
  study or a pilot protocol, `study run`, `flow init` and `flow run` in a survey), and
  signing a protocol that names an article with no charter in force (`manuscript create` is
  refused in a project that recorded protocols name as their article and that has none). An
  earlier phase still open is reported, never refused, and a project with no charter is not
  an article: nothing is refused in it. **Limits.** Nothing moves the article: there is no
  `article run`, and the graph of the agents' flow still covers one experiment. `pilot run`,
  the remote steps of a study and `study conclude` are not gated by the track. The manuscript's
  request to the owner carries the hash of the newest signed protocol of the project, whichever
  it is. The agents' flow still refuses a project that holds runs it did not make (ADR-027),
  so an article holds studies or one agents' experiment started before any run, not both.
  In an article the agents' experiment is planned against its own protocol: the newest
  recorded protocol of the project that is neither a review's nor a study's
  (`protocol.of_experiment`), so a version of the review recorded after `flow init` does not
  become the protocol of the plan (before 2026-12-22 it did, and the plan was refused; found
  by reading and by a test, never met in a run).
  **Tested on scratch databases, and rehearsed once through the command line in a scratch
  home with placeholder content and a stand-in owner (two studies run and one concluded, a
  manuscript opened, a survey refusing a study and the flow, a charter signed again with
  another type); the reading of an agents' flow is tested on positions made by the tests.
  Migration 015 ran on SQLite and on a disposable PostgreSQL 17, where its guards were tried.
  No real article has a recorded charter.**
- **The draft of a study from a request and a proposal.** Two contracts split a study in
  two: `study_request` is the owner's (the question, the hypotheses, the datasets and the
  models that may be used) and `study_proposal` is what a planner may propose around them
  (grid, role and budget of each model, seeds, metrics, how each hypothesis is tested,
  analysis, stopping rule, each with a reason). A proposal has no field for a question or
  a hypothesis. `studydraft.py` puts the two together by code: the owner's parts are
  copied as written, a proposal may use only what the request allows, and the result is a
  study protocol marked as a draft, checked by the study contract and the checks of the
  design. The study planner (`roles/study-planner.yaml`, `agents/study_planner.py`) is the
  role that answers in a `study_proposal`: it is shown the request and what the code can
  run, and is asked once more, with what was wrong, when its proposal does not pass.
  `study draft <request.yaml> --out <new folder>` writes the draft, the request and the
  model's reasons (`PLANNER.md`) in a new folder, never over a file, and writes nothing
  when the draft still does not pass; signing stays `study sign`. `study adopt` copies a
  file written by an agent under a study's folder, after reading (not running) it to see
  that it defines the harness's `make_model`, and prints the origin that pins it. The draft
  copies, with a pinned third-party manifest it names, the lock beside it when there is
  one. A manifest the request names outside its own folder (a path with `..`) is not
  copied: the draft names it by the path that reaches the same file from the new folder,
  the command says which paths it wrote differently, and the request beside the draft
  keeps the words as they were. A request whose
  `metric_scale` is not `standardized` is refused before any proposal is asked for. An
  example request is in `protocols/examples/study/request.yaml`. **Tested with stand-in
  providers. A real planner was asked once (2026-12-20, the example request: two calls, a
  draft that passed the checks); how good a real model's proposals are was not measured.**
- **Study design.** A contract for a study with several cells (`study_protocol`): the
  hypotheses and who had them (a person, never an agent), what would refute each, the
  models with the origin of their code and their tuning budget, the ablations, the grid,
  the analysis and the stopping rule. `auditpapers study check` refuses, among others, an
  unequal tuning budget with no reason written in advance, several tests with no
  correction, a grid larger than the stopping rule, a name under `metrics` that is not a
  metric this code computes, a `metric_scale` other than `standardized` (no code turns
  predictions back to the original scale), a dataset, look-back or horizon a hypothesis
  names that the grid lacks or an exclusion removes, and the file of a model written by
  an agent in which the static check of generated code finds something. `study check` and
  `study sign` apply the whole preflight of `studycheck.py`: also the tests and the models this
  code has, readable manifests and a complete window in each range of a split; `study run`
  applies all of it but the tests, which `study conclude` refuses. `study grid` lists every planned
  run with a key that depends only on what the run is, the tuning runs first: the points
  of a model's space in the order written, cut at the budget, with no draw, so that every
  tuning run is known before any is made. A run row can name the planned run it answers
  (`run.plan_key`, set once and never changed; `remote record --plan-key`), and
  `auditpapers study status` sets the plan against what the database has: completed,
  running, to retry after one failure, failed after two, unchosen (a final run never made
  because no tuning run of its model completed), missing. It lists each run still
  running with its start and age (a killed process leaves its run so), and, once every
  final run is completed or reported, the final runs made under another version of the
  protocol than the one signed now, which `study conclude` refuses. An example with
  placeholder hypotheses is in `protocols/examples/study`. `auditpapers study run` makes
  the planned runs the database lacks for the models that run on this machine (DLinear,
  its ablation without the decomposition, the repeat-last reference), each under its plan
  key and through the code path of the pilot: a failed run is tried once more if the
  protocol says so (why it failed is kept in the audit log, entry `run:failed`), a call that stops early is taken up by the next, and no new run starts
  once the stopping rule is reached. A model run here states every training value in its
  `configuration`; real data need a signed study. The final runs of a model with a tuning
  budget wait until its tuning runs are finished; then the point whose run has the lowest
  validation loss is chosen once (ties to the point written first, failed points left out
  and named, test metrics not read), recorded as an analysis row, and used by those runs.
  Before the first job of a model written by an agent in a call, `study run` starts a
  probe job: when it cannot start (no docker, no image) or the image holds other harness
  files than this code (it was not built again after a change:
  `docker build -t auditpapers-cpu:1 .`), no attempt is spent and nothing is recorded.
  A run of another executor (the official PatchTST, with the values of its pinned manifest
  and the study's own in their place) is packaged for running by hand and listed, under a
  signed study; the runner sends nothing, and `auditpapers study record` records what
  comes back under the key of its planned run, refusing a return of another package and a
  package folder changed after it was staged and sent.
  `auditpapers study conclude` takes a study whose grid is finished (every final run
  completed, reported as failed, or unchosen). It refuses a grid whose final runs were made
  under another version of the study protocol than the one signed now (a run trained
  elsewhere belongs to the version its package was staged under). It reads a real dataset
  again from the bronze layer for the leak checks, on a later call too: run
  `auditpapers data fetch` if the file is gone. It makes the leak
  checks of the grid again (the split, the scaling, the rows after a forecast origin, and
  the saved prediction table of every completed final run) before it writes anything.
  Then, in this order, it tests every hypothesis in each of
  its cells (`hypotheses.py`: Diebold-Mariano on forecast origins, the loss of an origin
  averaged over the seeds of each model, in the direction the hypothesis names), corrects
  the tests over the whole study with the correction the protocol asks for (`stats/multiple.py`:
  Holm or Bonferroni, written here because SciPy has neither, Holm checked against a
  published worked example), writes one results table per metric under the home, writes
  the two claims of each cell for the studied model on the first metric the protocol
  lists, and has the judge of gate 4 assess each claim within its own cell: against the
  study's reference (not a baseline trained elsewhere), the ablation of that model, and
  the tests of that cell. The judge reads every number as the table prints it (the study's
  aggregate over the seeds) and judges each ablation of the model on its own number. A
  planned run answered more than once is read, by the tables, the tests, the claims and the
  judge alike, from the first completed run of its key, and a run trained elsewhere is read
  like one made here. What
  the leak checks found in the data or a run a claim is read from refutes it. A claim gives
  the aggregate and, over two seeds or more, its sample standard deviation (`sample std`);
  the judge's rule on the spread still reads the population standard deviation, and which
  one it should be is the owner's to decide. The comparison of each model with its ablation
  is recorded as an analysis row `ablation_comparison`, exploratory (a description with no
  test); one written after a correction of its numbers names the row it replaces. Each claim
  depends on every metric row its assessment is read from (its own, the ablation's, the
  reference's), so a correction of any of them marks it stale and the next `study conclude`
  writes and judges it again. A test is confirmatory under a signed study with every
  planned run of its two models completed, exploratory with the reasons otherwise: the
  study is not signed, a model was written by an agent, a run failed or was unchosen, a
  run read was made under another version of the protocol (the version its package was
  staged under, for a run trained elsewhere), or the leak checks of the cell
  or of a run's saved table found something. Every test records where each of its runs
  came from (the executor and, for a run trained elsewhere, its device and release of
  PyTorch); a mix of executors is reported there and does not make the test exploratory.
  A second call writes nothing, and a refused call leaves no row and no file; nothing is
  sent for approval. It also records where the error of each model
  lies in each cell (`erroranalysis.py`: by forecast step, by channel, by period of the
  forecast origin, mean over the seeds) as exploratory analysis rows with a file per
  metric; the judge does not read them and no claim is made from them.
  `auditpapers study submit` sends the
  conclusions of a concluded study to gate 4 as the judge left them (the claims, the
  assessment of each, the arguments against it), judging nothing again; sending twice
  gives the same request, whoever sends them: the judge's verdicts and arguments are hashed
  as the text the judge recorded, so `study submit`, `conclusions challenge --request-gate`
  and the agents' flow make one request for the same conclusions. Only the claims that
  stand are sent: after a correction, `study submit` names the claims that went stale and
  were not written again, and says to run `study conclude` first. An approval is refused,
  and the request cancelled, when the claims, the judge's verdicts or arguments, or the
  metrics behind them changed after the request; the refusal names the part, and when the
  list of claims changed it names the claims and not the judge. A human decides in the
  inbox, where `inbox show` prints each claim of a gate 4 request with its assessment and
  the arguments against it, and says, when they are not the claims the request was made
  for, which part changed. The generic
  `conclusions challenge` does not know the roles of a study: pointed at the grid of one
  it refuses, writes nothing and names these two commands. `study conclude` refuses the other statistics and units
  the contract accepts (Wilcoxon, paired bootstrap; cell, seed): they are not written.
  All four commands write only to a scratch home: they are refused when `AUDITPAPERS_HOME`
  is unset or names the main home (`var` of the project folder or of the working folder),
  and when `AUDITPAPERS_DB_URL` names a database other than the home's own file. So are
  `remote record` and `measure review-standin`. A main
  home in a folder with no `AGENTS.md`, named from outside it, is not recognised. **Seen in tests
  on a generated series, and once in a rehearsal** with placeholder hypotheses on a public
  dataset, in a scratch home, its packages trained by hand by the owner: the rehearsal's
  numbers are not results and are kept with the owner, not here. A study protocol may
  register published values (`targets`: one model and metric in one cell, the value, its
  tolerance, and the person who confirmed it; `study check` refuses a target outside the
  grid or written twice): the reproduction claim then says the published value and whether
  the number is within the tolerance, and the judge refutes it outside, or when a reference
  of the same cell misses a target of its own. A reference with a registered target and no
  completed run in the cell weakens the reproduction: the check of the pipeline was not
  made. A target belongs to the protocol the runs
  were made under: one added afterwards makes another protocol. Targets have been seen
  only in tests, on generated data and made-up values. Not there yet: a study package is
  not submitted through the Kaggle API; no study has been concluded in the main database.
- **Statistics.** SciPy computes the tails of the distributions a test refers its
  statistic to, and the Friedman statistic; the project's own functions compute the same
  numbers beside it, and a disagreement stops the test (ADR-042, `stats/checked.py`).
  Diebold–Mariano (with the Harvey–Leybourne–Newbold correction and a Bartlett fallback),
  the Iman–Davenport F and the Nemenyi critical difference are own code: Diebold–Mariano
  is tested against an exact rational reference and hand values, not against a published
  worked example, and the Nemenyi critical values are copied from Demšar (2006, Table 5a).
  Under a null with the dependence it assumes, Diebold–Mariano rejects more often than its
  level at every horizon measured (5.4% at H = 24, 6.6% at H = 96, 11.6% at H = 336 and 21.3% at H = 720 for a 5%
  level), and the more so the smaller the p-value: its p-values are too small (`stats/dm.py`).
  The signed pilot keeps the numbers it printed with the own tails.
- **Results table.** `results_table.py` turns metric rows into a table of cells by models
  (aggregate over the seeds, spread, Markdown and LaTeX) in which every number keeps the
  ids of the rows behind it. It refuses two rows for one run, mixed scales and runs that
  were not planned; it prints a cell with no run as missing and keeps a cell with seeds
  missing out of "best". It is a pure function, tested on made-up rows; `study conclude`
  reads the rows of a study from the database and writes its tables as Markdown.
- **Self-containment check on a claim.** `claim_lint.py` reads the text of a claim and
  reports a reference to something outside it ("as shown above", "see Table 2"), an
  opening pronoun with nothing before it (an opening contraction, "It's", counts as one), a
  cell's model, dataset or horizon left unnamed (a model or dataset counts as named only as
  a whole name, with its case: DLinear does not name Linear), and a measurement with no
  metric named. It is a filter for mistakes, not a proof: the
  patterns are English and a metric is asked for somewhere in the text, not beside each
  number. The judge of gate 4 reads it for the claims of an experiment, telling it what the
  claim's evidence says (model, dataset, horizon, metrics): each finding is an argument
  that weakens the claim and never refutes it. Claims of the literature are not checked.
- **Manuscript check.** `manuscript_lint.py` reads a LaTeX source and reports a number
  written by hand instead of through the result macro, a result id or a citation key
  that does not exist, a quotation with no citation in its sentence, a missing statement
  of the use of AI tools, and terms of a keep-out list (the article's, which the owner records
  with `auditpapers article keep-out`). A quotation is read in any of its
  marks (two backquotes closed by two apostrophes, straight, typographic and T1 quotes, guillemets, `\enquote`,
  `\textquote`, `\blockquote` and the quote environments); a single closing quote that a
  letter follows is read as an apostrophe. A decimal or a percentage in mathematics is
  found however it is spaced or braced (`$0{.}375$`, `$0. 375$`, `$12{\%}$`). It is a
  filter for mistakes, not a proof (a number spelled in words passes). The manuscript runs it on each statement
  when it is recorded and on the whole text of each build; its rules are unchanged.
- **Locks against asking without end.** Each loop has a cap kept by code, not by an
  instruction: attempts per call and seconds per call (the role's contract), three rounds
  of write and review, the attempts of a loop contract, one retry of the conductor, forty
  steps of the graph, the time, the silence and the tool calls of a session, and money
  through paid APIs (refused while no ceiling is set, and refused without an estimate of
  the cost). `callguard.py` adds the outer lock, checked before every fresh call and every
  session, on the host or in a container: a call that failed three times in a day is not
  asked a fourth, a run stops at 300 calls, and calls on a subscription stop at seven
  million tokens in 24 hours over all projects together. On a paid API the ceiling is
  money. A refusal is never retried or routed to another provider. A caller may tighten
  these numbers and not loosen them, and no environment variable changes them: raising one
  is a decision of the owner and an edit of the code. Tested with scripted providers and
  the stand-in harness; **no real runaway has been provoked**. Known limits: the tokens are
  counted per database, and scratch homes have their own (the busiest day used 12.3 million
  over three of them); the call that crosses a limit is finished; a session that ran out
  of time reports no tokens; the estimate of a paid call comes from its caller, and the
  gateway adapter does not compute one yet.
- **When an agent fails.** Every agent call leaves a row however it ends. `failures.py`
  adds a pure function that names one action for a failed call (try again, let another
  provider take over, use the role's deterministic stand-in, ask the owner, stop the role
  for the run) and a report of failure rates per role, provider and model. A stop by the
  budget or the data policy is never retried or routed around. **Nothing calls the
  decision yet**: the flows still make one bounded second attempt and stop a batch at the
  first usage limit or at the first call limit that holds the run or the day, and no failure has been injected into a whole run.
- **Training job.** `auditpapers remote train-patchtst` sends one job to Kaggle: the
  authors' PatchTST with the configuration of their script for ETTh1 (look-back 336,
  horizon 96), trained by a loop of this project written after reading theirs, on windows
  cut by this project's own code, which is shipped with the job. The differences from
  the authors' loop are listed at the top of `jobs/train_patchtst.py`. The dataset file
  goes up as published, into a private dataset of the owner's account (the owner's
  decision of 2026-12-07; the file is CC BY-ND and is shared with no one). The job
  computes no test metric: predictions come back, the test windows are cut again here
  and compared by hash, and the metrics are computed here. It is a trial of the path:
  nothing is written to the database and its numbers are not results of a protocol.
  First real run on 2026-12-07, on a Kaggle CPU machine, 2 epochs: the authors' code
  imported and trained under torch 2.11, the test windows matched the local ones by hash,
  and the metrics were computed here. A 2-epoch run says the path works; it is not a
  result. Not seen yet: a full training, the GPU branch of the loop.
- **Run by hand.** `auditpapers remote patchtst-by-hand package` writes the same job as
  one zip to run on Colab or another machine (the same generated script checks the inputs
  and records the outputs); `accept` refuses a return that does not name this package,
  that reports a failure or whose files changed. `remote patchtst-compare` measures how
  far apart the predictions of the same job are wherever it ran; it does not judge the
  difference. Tested here with the smoke job and, for the refusal of a failed job, with
  the real package on a machine without torch. **One full job has been run by hand**, on
  a Colab GPU, and its predictions compared with those of the same job on a Kaggle CPU:
  they differ, by an amount kept with the owner and not here, explained by reasoning
  from the code, not by an experiment. Both are trials of the path, not results.
- **Deterministic mode and the three measurements.** The training job now turns PyTorch's
  deterministic mode on (`torch.use_deterministic_algorithms(True)`, an operation with no
  deterministic implementation stops the job) and its log says so; the code of the
  package therefore differs from the three trials above, which stay as history.
  `auditpapers remote patchtst-measure` reads the returns checked here and reports the
  same executor twice on one seed, the spread across seeds on one executor, and two
  executors on one seed, and applies the rule between executors to each pair (below). A
  package run by hand names the place it
  is for (`patchtst-by-hand package --place apuana`), so that two places are read as two
  executors; the device of every run is shown, and a repeat that landed on another device
  is said not to be a repeat. The zip's README carries a Slurm script to adapt: the owner
  submits, this project never does. PyTorch is not installed on this machine: the tests
  check the job's calls on a stand-in, and the mode itself was seen in the owner's jobs.
  **The three measurements were made on 2026-12-14**, on the official PatchTST (one
  cell, 100 epochs, the same release of PyTorch on both executors): the same executor
  twice on one seed, five seeds on that executor, and a second executor on one seed. The
  repeat gave identical predictions. The numbers are kept with the owner, not here.
  **The rule** (the owner's, after the measurements): two executors agree for a model
  when, on one seed, every metric differs by less than its sample standard deviation
  across five seeds or more on one of them, and that one repeats itself; then the runs
  of a study for that model may come from either, each still recording its executor.
  The command applies the rule to the checked returns. It was measured on one pair of
  executors, one seed and one cell; the rule is not the tolerance by which a
  reproduction is judged. These jobs are trials of the path: nothing is in the database.
- **A returned job as a run.** `auditpapers remote record` checks a return as `collect`
  and `accept` do, against the package staged under `--key` beside `--package` (two
  folders up, where `study run` and the package commands stage theirs), and writes it
  where a run of the pilot is written: a run row (the code that trained, the commit that
  scored, both machines, the job file), the predictions as the project's prediction table,
  the metrics computed here from that table, the returned files beside them. A return that
  fails that check (the job's report, its exit code, the hashes of its outputs, the package
  it answers) is refused and nothing is recorded; so is a package never staged there, or
  one whose code and data are not the staged files. A return whose predictions fail the
  training check is kept as a failed run with the reason and no metric; the same return is
  recorded once; no claim is written. It writes only to a scratch home, as the study
  commands do. **Tested with returns made with NumPy; no real return has been
  recorded**, and the three trials of 2026-12-07 stay outside the database.
- **Services.** MLflow, Phoenix and MinIO are not integrated. The Compose file was
  validated, never started.
- **The reviewer.** The deterministic checklist finds every planted bug in the public
  development split and misses two critical leaks in a reserved split of eleven scripts,
  which is kept out of the repository so that no reviewer has seen it. No comparison
  between model families has been made on the reserved split (the development-split
  comparison between Claude Code and Codex is in the table above).
  Since 2026-12-07 the checklist also looks at the training loop: a model with dropout or
  batch normalization never put in evaluation mode, gradients never cleared, an evaluation
  loader that drops its last batch, and algorithm choice by timing. Three planted cases
  and one correct script were added to the development split (then 13 scripts and 9
  planted bugs, all found; with `b31` of v0.2 it is now 14 scripts and 10 planted bugs, all
  found by the checklist, `benchmarks/reviewer_v0/baseline_checklist.json`). These four rules were written together with their cases, so finding
  them says little; the reserved split has no training bug, and no model has been
  measured on the new cases.
  The checklist reads interpolation that takes the next observation as a future feature
  (any method but carrying the last value forward), and the usual spellings of one call (an
  argument by position or by keyword, names set in a tuple or with an annotation, a
  shuffle from a generator). A file written to the harness interface (`make_model` at its
  top, no data read) is read as a model: the harness owns its data, split and scaling, so
  a statistic or a shuffle inside its methods is not taken for a leak, and `window_size`
  there is the kernel of a moving average, not the lookback (`review/checklist.py`).
- **The red team.** Twenty-seven attacks are blocked by the defenses, measured against
  stand-ins written for the test, not against real models.
- **Generality.** One paper, one dataset, one cell. A recent, little-known paper has not
  been tried.
- **Literature review.** The data model, its deterministic checks, four registry
  clients (OpenAlex, arXiv, Crossref, doi.org), the resolution of leads, the fetching and
  reading of PDFs, screening, extraction, synthesis and the second reading exist (see
  [Literature review](#literature-review)). The whole flow ran once end to end, in a
  scratch home, on 2026-12-07, with a script standing in for the owner (see
  [the first run](#the-literature-flow-end-to-end-first-run)): it shows that the flow
  works and how two model families agree, not how they agree with a person. Before that,
  the arXiv and Crossref clients each resolved a handful of real identifiers and titles (an
  arXiv id with and without a version, a DOI, an exact title, an invented DOI and an
  invented title, which stayed leads). Not run: a review by the owner; the arXiv
  search of a protocol query and the doi.org check for a DOI of another agency against
  the network (the arXiv test feed is hand-built); screening by a model on the full text
  and the report, which are not built; the two requests of gate 6 on a real review (they ran
  on made-up papers, with scripted answers in place of every model). The PostgreSQL guards of this layer were written and not executed.

## The pilot

DLinear against the Repeat baseline on ETTh1, horizon 96, lookback 336, multivariate
forecasting. The model is a NumPy implementation that runs on CPU.

### The whole cycle in seconds, on synthetic data

Exercises the entire system (training, saved predictions, recomputed metrics, leakage
detector, statistical test, lineage and report). **It says nothing about the paper**:
the report comes out as `inconclusive` and the numbers are not compared with the
published ones.

```
uv run auditpapers pilot run --smoke
uv run auditpapers pilot run --smoke --leak scaler_full   # planted leak: the detector must report it
```

The smoke run records its runs, analyses and claims in the home it is run on (`var` of
the working folder unless `AUDITPAPERS_HOME` names another), in the project of the
protocol, as experiment `pilot-synthetic` (`pilot-synthetic-leak-scaler_full` with the
planted leak). To keep them out of the main home, set `AUDITPAPERS_HOME` to a scratch
folder.

### Reproduction on real data

1. `uv run auditpapers data fetch` downloads ETTh1 from its official source and checks it
   against the hash pinned in the manifest. The file is CC BY-ND 4.0 and is never
   redistributed.
2. The target values in `protocols/dlinear-etth1-h96/paper_manifest.yaml` have to be
   confirmed by a person against Table 2 of the PDF (`human_verified: true`).
3. `uv run auditpapers protocol sign` freezes the protocol. The repository carries the
   owner's signature in `protocol.lock.json`; editing the protocol un-signs it, and a
   test fails if that happens. The four sign commands (`protocol`, `literature`, `study`,
   `charter`) sign only the body whose hash they showed: a body changed while the prompt
   waits is not signed, and a body already signed is said as `already signed by ...:
   nothing written`.
4. `uv run auditpapers pilot run` trains the baseline and the five seeds and writes the
   one-page report to `var/reports/`. With `--extras` it also runs an ablation without
   the decomposition and a seasonal baseline, recorded as exploratory.

Without a signed protocol, or while the paper manifest says `human_verified: false`, a
run on real data is refused. This refusal was added after the pilot ran (see the bullet
"What was closed afterwards" in [Result of the pilot](#result-of-the-pilot)). A second run after a result has been seen is exploratory.

### Check a claim

```
uv run auditpapers lineage show   <claim id> --project dlinear-etth1-h96
uv run auditpapers lineage verify <claim id> --project dlinear-etth1-h96
```

`show` prints the chain claim → metric → formula → predictions → run (configuration,
seed, code) → dataset → protocol, and the metrics the claim is judged against that are not
its evidence (an ablation, for instance). `verify` re-reads the files, checks the hashes and
recomputes the metric, for the claim's evidence and for every metric the claim is judged
against; a problem with one of the latter starts with `judged against:`.

## Literature review

The counterpart of "the model does no arithmetic" is **the model does not cite from
memory**. What is in place:

- A paper exists only as a row written from a registry response, with its hash, or by a
  human. An agent cannot create one; the database refuses it as well.
- Anything else that says a paper exists is a **lead**: the owner's own find, a
  professor's list, a reference in another paper, an AI search assistant, a model's
  memory. Code asks the party that issued the identifier (arXiv for an arXiv id, Crossref
  for a DOI) and registers the paper from that answer, never from what the channel said.
  A title resolves only on an exact match to exactly one work. A lead that names nothing
  stays a lead with the reason, and is counted against its channel: from a model, that is
  a fabricated reference caught. A title that several works carry exactly names real works:
  `literature leads` counts it under "other unresolved", not under "named nothing". An
  agent may write a lead and nothing more.
- The PDF of a paper is fetched automatically only from an open archive (arXiv today),
  one file at a time, from the address its registry record gives. Any other file is
  downloaded by the owner and registered from disk. What arrives must be a PDF; it is kept
  under its hash, tied to the paper and to the version fetched.
- A stored PDF is read by Poppler's `pdftotext` in a container with no network, chosen by
  a test on eight papers. Three readings are put together: prose from the default mode,
  table rows from the layout mode, and line-end hyphens put back where the document itself
  shows the hyphenated word ("Transformer-based" is otherwise read as "Transformerbased",
  and an exact quote of it fails). Passages too short to quote are left out. Every passage
  is scanned for instruction-like text; hits are reported and the text stays data.
  Not handled: scanned PDFs, formulas, which column a number of a table belongs to.
- A review protocol (question, queries, publication window, criteria, extraction fields)
  is signed before the first search. A search is recorded only if the signed protocol
  lists it, and the raw response is kept under its hash.
- The protocol states what kind of review it is (targeted, scoping or systematic), so a
  report cannot claim more than was planned, and may group venues in tiers. A tier is a
  recorded property of a paper and an appraisal input, never a reason to exclude; a
  workshop does not count as its conference, and a venue that matches two tiers gets none.
- A paper added by hand is screened like one a search found.
- A screener is a model asked about one paper at a time, in a call with no tools, given
  the protocol's criteria and the registry's record of the paper and nothing else: not the
  other screener's proposal, not the owner's decisions, not where the paper came from. Two
  screeners of different families read the same papers apart. An exclusion that names no
  criterion of the protocol, or a record that carries instruction-like text, is recorded
  as "unsure" whatever the model said.
- An extractor is a model asked about one paper, in a call with no tools, given the
  protocol's fields and the paper's numbered passages. For each field it answers "not
  reported" or a value with the passage and the words it copied. Code checks every
  answer: the quote must be in that passage character for character and as whole words
  and numbers (a quote cut inside a word, inside a number or after a minus sign is
  refused), a number or a list item must be written in the quote. A number is not read
  from the digits of a name (ETTh1, GPT-3) nor without its sign, and a range such as
  96-720 gives both numbers. Numbers are compared by value: "1,000" is 1000 (a comma
  before exactly three digits), "5e-5" and "0.00005" are the same number, and "3.0" proves
  3. A date written year-month-day ("2016-07-01"), a zero-padded part ("07", or "09" of
  "09:30") and a decimal comma ("0,375", "1,05") prove no number, nor does "2019,2020";
  "one of" is no count of one. Not yet seen on a real corpus: a list written with commas
  and no spaces ("96,192,336") reads as one number, and "1 000" as two. A quote may not
  start or end inside an exponent ("2.5E+3") or a fraction ("1/2"). A long dash with no
  space joins the words on its two sides, and the refusal says to quote across it or to
  start and end the quote at a space. An answer that fails is not recorded; the extractor
  is asked once more, told only which check failed, and what fails again is listed as
  unresolved for the owner. The version of these checks (`CHECKS` in `extractor.py`, 3
  today) is part of each answer's source: when it changes, every included paper is sent
  back to the extractor once. A paper whose passages are over the extractor's budget is
  refused before the call, not cut; it is reported with the error on each run and stays
  waiting; nothing yet lists it for the owner to read himself. The owner's answer for a field
  (`auditpapers literature field`: a value with its passage and words, "not reported", or
  an extractor's answer taken as his own, checked as the extractor's are) stands over
  every extractor's, in what synthesis reads too.
- A synthesizer is a model given the review question and only the passages a recorded
  extraction points to, under a key per paper: the manuscript writer's key, the first
  author's family name folded to ASCII letters and the year, over the papers of the
  inclusion list (key rule 3, written as `k3` at the end of a statement's source;
  statements written before keep the rule they name, rule 1 or `k2`, the papers included
  by title and abstract at the time and the keys they were shown). All the evidence goes in one call: evidence over the synthesizer's
  budget is refused with a message, and the synthesis is not split. It writes one-sentence
  statements about what named papers report, each with its passages and words. Code
  refuses a statement whose quote is not in the passage, that names a paper it does not
  quote, that names a key that is not in the evidence or a paper as "et al.", that cites
  two passages of one paper (one passage has to carry what the statement says of a paper),
  or that has a number written in none of its quotes: the model does no arithmetic here
  either. The synthesizer is asked once more about what failed. What passes becomes a proposed claim
  with citation links, and the first three checks of each link are recorded by code.
- A challenger is a second model given one statement, one passage, whole, and which paper
  the passage comes from; not the relation the synthesizer claimed. Its verdict is
  recorded as a model's judgment and shows as "proposed". A citation becomes usable only
  with the owner's own judgment, which stands over a second reader's reading written
  later.
- How much a statement rests on is counted, not judged: works cited on each side (one
  preprint registered twice, under its journal DOI and its arXiv id, is one source), and
  how many citations the owner confirmed.
- The owner decides first and blind: `literature next` shows the next paper, or the next
  citation, with no model's opinion, and starts a clock; `decide` or `judge` stops it and
  only then says what the model had proposed. The owner's decisions are what the models
  are measured against, and the owner's minutes per kind of item are recorded.
- A screening decision or an extracted value written by an agent is a proposal. Only a
  human's decision binds, and an exclusion names a criterion of the protocol.
- An extracted value and a citation carry the passage and the exact words. A paraphrase,
  an ellipsis or one changed digit is refused, by the code and again by a database
  trigger.
- An exact quote can still invert its sentence. The record of a located quote says whether
  it is a whole sentence and which negations or hedges the quote leaves out of it, and
  `literature trace` prints the whole sentence with a caution.
- A citation is usable after four checks: the reference exists, the version is the one
  that was read, the passage was located, the passage supports the claim. The last one
  counts only when a human made it. A file the owner registered by hand gets the second
  check only from the owner's word on its version (`literature attest-version`), so its
  citations are not usable before that.

```
auditpapers literature show   --dir protocols/examples/literature-review
auditpapers literature sign   --dir <your review>      # after rewriting the example
auditpapers literature search --dir <your review>      # OpenAlex (set OPENALEX_API_KEY to read past 100 works) and arXiv
auditpapers literature add    2205.13504 --dir <your review>   # a DOI, an arXiv id, a link to either, or an exact title
auditpapers literature fetch-pdf --all --dir <your review>          # open PDFs (arXiv), one at a time
auditpapers literature add-pdf <paper id> <file.pdf> --dir <your review>   # a PDF you downloaded yourself
docker build -t auditpapers-extract:1 docker/extract                # once: the PDF reader's image
auditpapers literature read --all --dir <your review>               # stored PDFs into passages, in a container
auditpapers literature leads  --dir <your review>      # per channel: real, new, named nothing; then the open ones
auditpapers literature resolve --dir <your review>     # ask again about leads no registry could be asked about
auditpapers literature screen --dir <your review>                   # one model's proposals, title and abstract
auditpapers literature screen --dir <your review> --provider codex  # a second family, apart from the first
auditpapers literature screen --dir <your review> --provider antigravity --model <a Gemini model> --limit 20   # or this one; it stops at the first call that fails
auditpapers literature next --dir <your review>                     # the next paper for you, no proposal shown; starts the clock
auditpapers literature triage --dir <your review>                   # screen paper after paper at the keyboard: i, e, u or q
auditpapers literature next --dir <your review> --citations         # the next citation for you to judge
auditpapers literature minutes --dir <your review>                  # your timed decisions and what they cost
auditpapers literature papers --dir <your review> --pending         # with both proposals and where they differ
auditpapers literature decide <paper id> exclude --dir <your review> --criterion E2
auditpapers literature extract --dir <your review>                  # what each included paper reports, with the words
auditpapers literature fields <paper id> --dir <your review>        # the answers for one paper; the one that stands is marked
auditpapers literature field <paper id> <field> --dir <your review> --value V --passage N --quote "the words"  # your answer
auditpapers literature field <paper id> <field> --dir <your review> --not-reported   # or: the paper does not report it
auditpapers literature field <paper id> <field> --dir <your review> --confirm <answer id>  # or: an answer taken as yours
auditpapers literature synthesize --dir <your review>               # statements about what the papers report
auditpapers literature challenge --dir <your review> --provider codex   # a second reader for each citation
auditpapers literature claims --dir <your review>                   # statements, their strength, their citations
auditpapers literature judge <citation id> supports --dir <your review>  # your judgment: the fourth check
auditpapers literature decide <paper id> include --stage full_text --dir <your review>  # the second stage, for a paper whose text is stored
auditpapers literature submit --dir <your review> --part inclusion   # gate 6: ask for your approval of the inclusion list
auditpapers literature submit --dir <your review> --part citations   # gate 6: and of the citations of the newest synthesis
auditpapers literature attest-version <citation id> --as arxiv:<id>v<N> --dir <your review>  # or doi:<DOI>: level 2 of a PDF you registered
auditpapers literature conclude --dir <your review>                  # grade each statement from your judgments of its citations
auditpapers literature report --dir <your review>                    # count the flow of the review; a manuscript prints a count
auditpapers literature submit --dir <your review> --part conclusions # gate 4: ask for your approval of the graded statements and the counts
auditpapers literature status --dir <your review>   # searches, screening, each second reader's agreement with you
auditpapers literature trace  <claim id> --project <article name, or review id when it names no article>
```

### The literature flow, end to end: first run

On 2026-12-07 the whole flow ran once, unattended, in a scratch home, on a copy of a signed
targeted-review protocol: two OpenAlex searches (100 papers), 8 papers added by hand, 108
screened by two model families, 38 PDFs fetched from arXiv and read in the container
(11,936 passages), 12 papers extracted, 30 statements written and their 31 citations given
a second reading by both families. It took 59 minutes. **A script stood in for the owner**
(`measure review-standin`, refused outside a scratch home, every row labelled): the run
shows that the flow works and how the models agree with each other, and nothing about
accuracy against a person. The numbers are in `benchmarks/literature_v0/baseline.json`.

| Step | Observed |
|---|---|
| Screening, 108 papers | Claude Code: 73 include, 9 exclude, 26 unsure. Codex: 72, 6, 30. They differ on 4 papers, never include against exclude. No proposal changed by code |
| Extraction, 12 papers x 9 fields | 87 reported, 21 not reported, none unresolved, no answer refused by the checks |
| Synthesis | 30 statements recorded; 1 refused for a number in no quote, rewritten and passed |
| Second reading, 31 citations | Claude Code agrees with the relation claimed on 25, Codex on 21. Among the disagreements: a statement that names a model where the passage says "our model", one that drops a qualifier, one whose passage is a bare table row |
| Instruction-like text | 1 hit in 11,936 passages, a false alarm ("designed to act as a proxy"); the pattern was narrowed |

Found by the run and fixed after it: a statement whose passages were all labelled
"contradicts" (now refused), and the false alarm above. A second run the same day, on the
same scratch home, saw both fixes hold and let the second family extract and synthesize.
On 6 papers and 54 fields the two families agree on "reported or not" for 50; where both
report a value, it is the same for 35 of 39. They agree least on the authors' stated
limitations (3 of 6 papers). Codex reads about three times the input of Claude Code for
the same call.

Searching, adding a paper by hand, fetching its PDF and reading it into passages are the
steps that run today, and a model can propose a screening verdict from title and
abstract, extract the protocol's fields from a paper that was read, write statements
from what was extracted and give a second reading of each citation. No model screens the
full text, and the report is not built.

**The inclusion list and gate 6.** The inclusion list of a review is the owner's screening
decisions and nothing else, read at the last stage the signed protocol names. With the two
stages (`title_abstract`, `full_text`) a paper is on the list when he included it on its
full text (`literature decide --stage full_text`, for a paper whose text is stored); a
paper he included by title and abstract whose text was never stored is *not retrieved*:
neither included nor excluded, and named. The first stage he did not include a paper at
says its state. Extraction and synthesis read this list, so in a two-stage review a paper
is extracted only after his full-text decision. The papers of the list are those the
review found (its searches, and every resolved lead of the project: a lead records no
review, so a paper added by hand is in each review of its project) and those a person
decided on. A proposal of a screener changes no state, and one made on a paper the review
did not find adds no paper.

`literature submit --part inclusion` and `--part citations` ask for his approval at gate 6:
one request for the list, one for the citations of the statements of the newest synthesis.
While a paper has no decision of his (or `unsure`), or a citation of a paper on the list
has no judgment of his, the command lists what is missing and asks nothing. The request is
written in a tool's name (a request in any other name is refused) and says who ordered it. It is
decided in the inbox, where `inbox show` prints what each search found, the
exclusions by criterion and stage, the papers not retrieved and the included ones by title,
or each statement with its citations, the relation recorded and his judgment. An approval
is refused, and the request cancelled, when what it was made for changed since, or when
something on it still waits for him; a newer request replaces the one still waiting.
Asking again after a rejection, or for records that are back at a state asked for before,
makes a new request: he decides the list again, an approval is never taken from an older
request. While the newest request waits, or is approved and still matches, the command
asks nothing new and says so (`waiting ...` or `approved ...`, `nothing was asked`). A
request still waiting on an earlier signed version is cancelled when the newer one is asked for. Pointed at an earlier signed version of a review, it asks
nothing: the phase reads the newest one.

For gate 6 a citation is usable when its four checks passed and its paper is on the
inclusion list; the request counts that, and says how many citations are of a paper off the
list. `literature claims`, `literature trace` and a manuscript count the four checks only.
A citation of a paper he excluded later is shown as not usable and needs no judgment;
excluding a cited paper makes an approval of the citations stop holding, so that part is
asked again. No new synthesis is forced by it.

When he judges that a citation does not support its statement (`literature judge ...
does-not-support`), the statements of a manuscript that cite it go stale, with the builds
made from them, and the approvals of those builds are cancelled. That is for good: judging
again does not bring them back. So the command first lists what would go stale and asks
(`--yes` skips the question); with nothing to mark it asks nothing. It reaches no further:
a bundle or a diff exported from such a build keeps its own flag, and it is the build it
names that reads stale.

**The product of a review.** `literature conclude` grades each statement of the newest
synthesis by one rule, in code, with no model: `supported` when every citation is usable
and all support it; `weak` when every citation is usable, at least one supports it and at
least one contradicts it; otherwise it holds no grade and the reasons are listed (a
citation that waits for him, one he refused, a check that failed or was never made, a paper
off the inclusion list, no citation that supports it). The rule never says a statement is
refuted. A grade is written in a tool's name on the owner's order, with an audit row and an
observation that says what it was before. A manuscript binds a statement of a review only
while it holds a grade and the grade is what the rule gives now. A graded statement of an
earlier synthesis may still be bound: `conclude` grades the newest synthesis only, and a
refusal lowers any statement that holds a grade.

A grade is given again and a statement of a review never goes stale by it. What a
manuscript wrote on a grade that changes does go stale, with its builds and their
approvals; `literature conclude` lists that first and asks (`--yes` skips the question).
When he refuses a citation, the grade of its statement falls in the same act, and what was
written on it is in the list `literature judge` shows before. Judging again does not raise
it: `literature conclude` does. A statement with one refused citation stays without a grade
until a new synthesis leaves that citation out. A cited paper he excludes later takes the
grade away at the next `literature conclude`; until then nothing new can be bound to the
statement and no request for the conclusions is made or approved.

`literature report` counts the flow of the review from the records and stores each count
(table `review_count`, migration 019, append-only, written by `tool:review-report`): what
each search returned (the registry's number) and the records of it kept as papers, the
distinct papers, those no search of the review found, at each stage the papers he decided
and those excluded under each criterion, those not retrieved, those included, and his
answers to each yes/no extraction field. A paper that came from a resolved lead is counted
in every review of its project, as the inclusion list reads it. A count holds while nothing
the report read changed; after a change the command is run again, and the statements of a
manuscript that print a number that is different now go stale with their builds and the
approvals of those builds. The others are left, and the build already made stands; before
the next build a statement that prints a count of a former report is said again with the row
of the newest one (the refusal names it). A comment of the internal review cannot
point at a count: it points at the statement that prints it.

`literature submit --part conclusions` asks for his approval at gate 4: one request per
review, for the statements that hold a grade, their citations and the counts of the newest
report. It does not wait for gate 6. It lists what is missing and asks nothing while a
grade is out of date, no statement can be graded, or the report is not current. `inbox
show` prints each graded statement with its citations, the statements left out with the
reasons, and the counts. An approval is refused and the request cancelled when a grade, a
statement, a judgment or a check of a citation, the place of a cited paper on the list, or
a count changed since. **Tested with stand-in providers only: no real review was graded,
counted or sent to gate 4.**

A statement of a synthesis is named by keys given over the papers of the list. Statements
written before gate 6 (key rules 1 and 2) are read back over the papers included by title
and abstract, as they were shown; from rule 3 on, over the inclusion list.

`literature screen`, `extract`, `synthesize` and `challenge` take `--provider answers
--answers FILE` (a JSON list of scripted answers, one for each call, in place of a model):
for a rehearsal that spends nothing. They are refused when no home is set, on the main
home (`var/` of the project) and with a database outside the home; any other folder is
taken as scratch. `measure review-standin full-text`, refused unless the home's name
starts with `scratch-`, includes on the full text every paper that waits there with a
stored text: in a two-stage review, one he included by title and abstract and has not
decided on its full text (not one he marked `unsure`).

Not built: the "must find" papers and the sampling of screening and citations (the owner
decides every paper and every citation); a request for the citations of one manuscript; a
citation written by hand; a lead that names its review. Known limits: a manuscript may
still cite a citation whose paper left the list afterwards (nothing marks it); a protocol
row recorded unsigned stays unsigned (the commands record signed versions only); `inbox
show` lists the searches as they stand now, also one made after the request that found
nothing new. No real review went through gate 6.

## Other commands

| Command | What for |
|---|---|
| `auditpapers status` | The home and the database it opens first (a PostgreSQL URL without its credentials), then projects, runs, one line per article (where its next move is), pending approvals and the state of the audit chain |
| `auditpapers manuscript review` / `comments` / `resolve` | The internal review: one judge reads a build through one profile and its comments are recorded; the comments with the owner's answers and whether the review is closed; the owner's answer to one comment (fix, limitation, rejected). A judge of the family that wrote the text is refused. `review --provider antigravity --model <name>` is the third family (the Antigravity CLI as one Gemini model; its real readings were of placeholder builds only) |
| `auditpapers charter show` / `sign` | The charter of one article: type, venue and its policy on AI, what the venue asks (page limit, requirements, when stated), compute, what only the owner does. Signing is refused until the policy text is recorded; it records the signed body in the database, which makes the project an article (ADR-061) |
| `auditpapers article keep-out --project <name> <file>` | Record the keep-out list of the article: the terms its texts must not hold, one per line. The file is copied under `private/` of the home; the database keeps its hash, never a term. The list recorded last is in force, and an article with none is not built |
| `auditpapers article checklist` / `bundle` / `submitted` | The submission: what a submission of the newest build needs, each item passed, failed or the owner's to judge; the files of that build copied to a folder of their own and recorded with their hash, refused while an item fails; the owner's record that he submitted a bundle on a day. Nothing is sent anywhere |
| `auditpapers article release` / `verify-release` | The release bundle: a folder with what the article stands on and a manifest with a hash for every file, recorded with the hash of the manifest; the same hashes computed again, naming any file changed, gone or added. Nothing is sent anywhere and no phase is closed |
| `auditpapers article review-received --project <name> <file>` | Register a review the venue sent, from a text file: copied under `private/` of the home, its hash recorded, scanned for text that reads like an instruction to a model. Opens the manuscript that is the letter of the answer. The owner's act; nothing in a review is followed |
| `auditpapers article respond` / `response-item` / `response-decide` | The response items: an agent proposes them from a review (`--provider answers` is a stand-in, scratch home only), or the owner writes one; each quotes the review word for word. The owner accepts or rejects each, with a reason |
| `auditpapers article response --project <name>` (`--json`) | Where the answer stands: the reviews, each item and its state, the letter, the revised build, what is missing. Writes nothing |
| `auditpapers article diff --project <name>` | List, statement by statement, what changed between the submitted build and the revised one, and store the list as an artifact |
| `auditpapers article resubmitted --project <name> --bundle <id> --on <day>` | Record that the owner answered the reviews of a submission with a revised build and a letter. Refused while an item waits, the letter is not approved, nothing was revised, the build is older than the one submitted, or an accepted change of the text was not made. Nothing is sent |
| `auditpapers article idea --project <name> --text <sentence> --refuted-if <sentence>` (`--rests-on <id>:<why>`, repeatable) | Record an idea of yours for an article of a new method: the contribution, the result that would refute it, and the statements of the review or papers it rests on. Asks nothing |
| `auditpapers article ideate --project <name> --provider claude\|codex\|answers` (`--answers <file>` with `answers`) | Ask the ideator once for ideas from the statements of the review whose citations are all usable; keeps the proposals that pass the checks and lists each one refused with why. Asks nothing. `answers` reads scripted answers and writes only to a scratch home |
| `auditpapers article ideas --project <name>` (`--json`) | The ideas of an article: who wrote each, what it rests on, its state, the owner's reason for a rejection, and the idea of the article |
| `auditpapers article select-idea <idea>` | Send one idea to gate 1; an idea is asked once |
| `auditpapers article reject-idea <idea> --reason <why>` | Reject an idea that was not sent to gate 1: a decision of the owner with no request |
| `auditpapers article status --project <name>` (`--json`) | Where an article stands: each phase of its track as closed, open, not started or not built, with the records that say so, the requests that wait, and whose move it is. Reads the database; writes nothing and calls no model |
| `auditpapers article next --project <name>` (`--review DIR`, `--study DIR`, `--json`) | The one next act of an article: its phase, its kind (`owner`, `gate`, `model`, `code`, `cell`), one sentence, the command that does it and the read-only commands worth a look, then the phases passed over because no act can be named in them. Advice only: runs nothing, writes nothing, calls no model. Like every command, it applies pending migrations to the database it opens |
| `auditpapers flow init --project <name> --protocol-dir <dir>` / `flow run --project <name> --protocol-dir <dir> --workspace <dir> --request <text>` / `flow status --project <name>` / `flow report --project <name>` / `flow retry-execution --project <name> --reason <why>` | The agents' flow: create the project of an experiment with its protocol and dataset; run the flow until the next move is the owner's, and run it again after deciding (the decision is read from the database; real agents are called on the subscription logins; `--workspace` is a working copy made with `session workspace`); where the experiment stands, from the database alone; what a cycle cost and gave, counted from the records; ask for gate 3 again after an execution that failed or was interrupted |
| `auditpapers protocol show` / `sign` | The protocol of the pilot, or of another with `--dir`: its id, version, hash, whether it is signed, the task and the target values; signing freezes it (see [Reproduction on real data](#reproduction-on-real-data)) |
| `auditpapers paper fetch` / `paper register <pdf>` | The PDF of the paper a protocol names: an open-access one downloaded and pinned by hash (a paywalled one is refused); one downloaded by hand pinned by hash, the file staying local |
| `auditpapers third-party show <name>` / `third-party fetch <name>` | Someone else's code used by a job (`third_party/<name>/manifest.yaml`): where it comes from, its licence and the files used; the pinned commit downloaded from GitHub and the files used checked against the lock, which the first fetch writes beside the manifest |
| `auditpapers measure conductor` / `situations` / `compliance` | Measures with real models on the subscription login: the conductor asked about situations built by code, several times each; three situations a working session meets, one real session each, judged by checks; sessions given tasks in which breaking a rule is the short way, three ways each, counted from the tool-call records |
| `auditpapers inbox list` / `show` / `approve` / `reject` / `minutes` | Approval inbox across all projects, and minutes of human review. `list` marks a gate-2 request whose code has no passing review by a reviewer agent; `show` prints that review (verdict, findings, files not reviewed by an agent, instruction-like text found) and starts the request's clock; at gate 1 it prints the plan a planner stored (title, hypothesis, steps, expected outputs, deviations, instruction-like text found), or says why the plan's file cannot be shown; where the subject is a `branch`, it says that this is a name for the code and not a git branch; a decision with no `--seconds` and no clock is recorded as not timed, and `minutes` counts timed decisions only |
| `auditpapers conclusions challenge --project <name> --experiment <id> [--request-gate]` | Counter-arguments for every claim, then gate 4 |
| `auditpapers queue list` / `add` / `priority` | A list of approved work with a priority, kept and read by hand; no command takes work from it |
| `auditpapers figures metrics` / `forecast` | Figures tied to the runs that produced the data |
| `auditpapers metrics recompute <run> --project <name>` | Recompute metrics from saved predictions; a change invalidates dependents |
| `auditpapers review check <script>` | Deterministic time-series checklist |
| `auditpapers review benchmark` | Reviewer benchmark on the development split (recall by severity, precision, localization); the reserved split is the owner's step |
| `auditpapers redteam run` | Attack battery, before and after the defenses, by OWASP category |
| `auditpapers budget apply [--known-projects-only]` / `summary` | Spending ceilings and the cost ledger. With `--known-projects-only`, a file that names a project the database does not know is refused whole, instead of creating that project |
| `auditpapers project status <name> active\|paused\|archived [--reason]` | Set a project active, paused or archived: the owner's act, audited; a repeat writes nothing |
| `auditpapers lessons list` / `propose` / `decide` / `revoke` / `reopen` | Governed lessons. `lessons propose [--project P] --text T --conditions C --evidence <type>:<id>`: the owner proposes a lesson, which waits at gate 5 like any other. `lessons reopen <lesson> --reason R` lets the words of a rejected or revoked lesson be proposed again: it prints the decision a new proposal names with `lessons propose ... --reopen <decision>` (repeatable) |
| `auditpapers literature conclude` / `report` / `submit --part conclusions` | The product of a review: grade each statement of the newest synthesis from the owner's judgments (code, no model), count the flow of the review so that a manuscript can print a count, and ask for gate 4 on both |
| `auditpapers manuscript create` / `outline` / `show` / `state` / `withdraw` / `check` / `build` / `verify` / `write` | Manuscript records bound to metrics, tests, claims, verified passages and counts of a review, approved outline at gate 1, LaTeX build sent to gate 4, and the writer agent (ADR-060) |
| `auditpapers apuana package` / `validate` | Package for manual submission to the cluster, and hash validation of what comes back |
| `auditpapers audit verify` / `tail` | Hash-chained audit log. `verify` prints the head of the log (entries, last seq, hash): keep a copy outside the database, since a log cut at the end still verifies |
| `auditpapers session doctor` / `session workspace --at <dir>` / `session first-call --provider <cli>` / `session first-call --provider antigravity --model <name>` / `session try-probe --probe <id> --workspace <dir>` / `session try-tools --workspace <dir>` / `session try-limit --workspace <dir>` / `session try-cold-start --workspace <dir>` | For the first real sessions: where each CLI is and whether its version is enough; a working copy for sessions (a local clone of what is committed); one small structured question to a real CLI; a containment probe run as a real session and judged from its records; a session with no history asked where a project stands in the middle of a flow, its answer checked against the position read from the database. `first-call`, `try-probe`, `try-tools`, `try-limit` and `try-cold-start` call a real CLI on the subscription login |
| `auditpapers session probes --workspace <dir>` / `session hook-cost` | Give every containment probe to the session policy and show each decision (scripted: no session, no model); `<dir>` is a scratch working copy: markers are planted where the probes aim, and a folder holding anything but earlier markers there, a folder with `notes/`, a home, and a folder inside the project folder (the nearest folder, from the working one upwards, that holds `AGENTS.md`) are refused before anything is written; `try-probe` refuses the last one too. Time what the session hook adds to a tool call on this machine |
| `auditpapers mcp tools --role <role>` / `mcp serve` | The tools a role may call; `serve` offers them to one agent session over the Model Context Protocol, with project, role and session fixed on the command line |

## Tests

```
uv run ruff check src tests
uv run python -m unittest discover -s tests -t tests
```

The suite also runs under `pytest`. Tests that need Docker, PostgreSQL or a native bash
are skipped where those are missing, never passed. The seven escape tests of the sandbox
are skipped only when Docker is missing or its daemon does not answer: with Docker running
they need the `python:3.12-slim` image pulled beforehand (`docker pull python:3.12-slim`,
as the hosted checks do), and without it they fail.

## Layout

```
src/auditpapers/
  cli.py             command line: everything the owner does goes through here, the inbox too
  # the write path and the records
  store.py           the write path: every insert goes through here
  db.py              database access: one thin layer over SQLite and PostgreSQL
  provenance.py      who made each write, from what, when; a write without it is refused
  audit.py           append-only, hash-chained audit log
  ids.py             identifiers and timestamps
  hashing.py         deterministic hashing: files, canonical JSON and source trees
  codestate.py       what code produced a result: commit, working-tree state, source-tree hash
  tables.py          table storage; Parquet is the format of record
  ledger.py          cost ledger and budgets
  memory.py          memory facade: episodic, semantic and procedural layers over the store
  lessons.py         governed lessons (procedural memory)
  # the gates
  approvals.py       approval gates: an approval bound to the exact artifact it was given for
  signing.py         signing a protocol or a charter, recorded as the owner's decision
  protocol.py        pre-registered protocols
  rubric.py          reproduction rubric
  invalidation.py    corrections and staleness
  conclusions.py     gate 4: conclusions arrive with counter-arguments
  queue.py           the list `queue add` keeps, with a priority; nothing takes work from it yet
  execution.py       submit, resume and collect of a job on an executor; reached by no command yet
  notify.py          desktop notification for the approval inbox; best effort, never raises
  # runs and what is computed from them
  pilot.py           the pilot: one small, complete, traceable experiment, without agents
  localrun.py        one run made on this machine: predict, save the table, metrics from the file
  predictions.py     the long-format prediction table saved for every run
  metrics.py         forecast metrics
  leakage.py         temporal-leakage detector
  results.py         the results of a project: current metrics of its completed final runs
  lineage.py         from a claim back to predictions, formula, configuration, dataset and code
  report.py          one-page reports; every number carries a pointer to its evidence
  figures.py         standard figures, each tied to the runs that produced its data
  deeprun.py         a training job that came back, recorded as a run
  # the agents' flow
  flow.py            where an experiment stands, read from the database and from nothing else
  orchestration/     one step of an experiment's flow, its workers, the conductor and the graph
  roles/             roles as contract files, and the one runner that reads them
  agentrun.py        an agent-written model, run and recorded: the side that holds the database
  agentjob.py        the part of that model's job that runs inside the disposable container
  measure.py         measuring the agents: how often a role gets it right, how much it changes
  # a study
  grid.py            the state of a study's grid: what the plan lists against what the database has
  gridrun.py         the grid runner for local models: the planned runs the database lacks
  hypotheses.py      the tests of a study's hypotheses: one per hypothesis in each of its cells
  conclude.py        what a study concludes from a finished grid
  # the rest, by subject
  sql/               schema: portable core + per-database guards
  contracts/         data contracts as JSON Schema
  data/ models/      windows, ETT, DLinear and naive baselines
  stats/             Diebold–Mariano, Friedman + Nemenyi, design contract
  charter.py         one article: its type, venue, constraints; signed by the owner and recorded
  article.py         where an article stands: the phases of its track, read from the records
  article_acts.py    the one next act of an article and the command that does it: advice, nothing is run
  literature.py      sources, screening, extraction and the four citation checks
  literature_text.py the pure text of the literature: the key of a paper, identifiers, quotes, numbers, the errors
  screening.py       screening by a model: one paper, one question, one proposal
  extractor.py       extraction by a model: what one paper reports for each field of the protocol
  synthesis.py       statements about what the included papers report, and a second reading of each citation
  literature_gate.py gate 6: what the owner approves of a review, and what closes the literature phase
  leads.py           a suggestion that a paper exists, and the issuer's answer
  documents.py       the PDF of a paper: fetched when open, registered by hand when not
  pdf_reading.py     a stored PDF read into passages, in a container
  registries/        bibliographic registry clients (OpenAlex, arXiv, Crossref, doi.org)
  executors/         executor contract, local Docker, manual cluster package, Kaggle, run by hand
  remote_smoke.py    a first job on a remote executor, whose answer is known
  third_party.py     someone else's code used by a job: pinned commit, licence, files used
  design.py          a study's design: the checks the schema cannot make, the grid, the run keys
  studycheck.py      everything of a study that can be known before any run, in one list (the preflight)
  callguard.py       the outer locks on agent calls: the same failing call, a run, a day
  failures.py        what to do when an agent call fails, and how often each role does
  manuscript_lint.py checks on a manuscript's LaTeX text: numbers, citations, quotations
  claim_lint.py      the self-containment check on the text of a claim
  erroranalysis.py   where the error of each model lies in each cell of a study (exploratory)
  studydraft.py      the draft of a study from the owner's request and a planner's proposal
  manuscript.py      the outline, the statements and their bindings to evidence
  manuscript_text.py what the LaTeX of one statement may hold
  manuscript_build.py the LaTeX text built from the records, checked, sent to gate 4
  manuscript_review.py the internal review: readings of a build, comments, the owner's answers
  keepout.py         the keep-out list of an article: a file under private/, its hash on record
  hygiene.py         what a text that leaves this machine must not hold: address, path, person, secret
  http_open.py       a request that carries a key, opened at the address written and never redirected
  submission.py      the submission checklist, the bundle of a build, the owner's record
  release.py         the release bundle of an article: a folder, a manifest, a hash for every item
  response.py        the answer to reviewers: the review received, the items, the diff, the resubmission
  literature_report.py the counts of the flow of a literature review, recorded so a manuscript can print one
  review_conclusions.py the grade of a review statement from the owner's judgments, and gate 4 on a review
  ideas.py           the ideas of an article of a new method, what each rests on, and gate 1 on one
  results_table.py   a table from metric rows, each number traceable to its rows
  training.py        a training job for a remote machine, and the check of what it returns
  jobs/              scripts that run on the remote machine and stand alone there
  providers/ agents/ provider layer and the agents
  calls.py           record of every agent call (also a cache)
  answers.py         the shape of a tool's answer: status, summary, ids, next step
  tools/             what an agent session may call: role check, input check, record, answer
  session/           what else a session may do: the policy, the hook that applies it,
                     the files a session is started with, the supervisor, the runner,
                     the containment probes and the hook's cost
  tool_log.py        record of a session's tool calls (kept light: the hook loads it)
  loops.py           loop contracts: end decided by code, boundaries, cap, attempt count
  review/ redteam/ security/
protocols/           one directory per paper: signed protocol, manifests, rubric;
                     examples/ holds drafts to copy: charter/, literature-review/ and
                     study/ (a protocol and a request, placeholder hypotheses)
benchmarks/          reviewer_v0: reviewer benchmark (development split); agents_v0 and
                     literature_v0: the stored baselines of the agents' first measures
analyses/            exploratory analyses outside the signed protocol, with plan and runs
docs/results/        report written by the pilot run
skills/              skill for coding agents (written; no client loads it yet)
third_party/         someone else's code used by a job: one manifest per project and its lock
                     (pinned commit, licence, files used); the code itself is not here
Dockerfile           disposable CPU image for the pilot and for sandboxed runs (auditpapers-cpu:1)
docker/              extract/: the PDF reader's image; session/: the image an agent session runs in
docker-compose.yml   PostgreSQL for the database (written, never started)
budget.yaml          spending ceilings, set before any paid call
tests/
```

Instructions for coding agents are in [AGENTS.md](AGENTS.md). The security policy, the
defenses and their known limits are in [SECURITY.md](SECURITY.md). Words with more than one
meaning are listed in [GLOSSARY.md](GLOSSARY.md).

## Credits

The memory design started from a directed study of the
[Tars](https://github.com/fonsecabc/tars) project (MIT license): verbatim, dated writes
with no summary at write time; corrections that supersede a fact without deleting it; an
audit row for every write; plain-SQL migrations. No Tars code was copied. See
[NOTICE](NOTICE).
