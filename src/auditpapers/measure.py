"""Measuring the agents: how often a role gets it right, and how much it changes.

    reviewer_reliability(db, project_id, providers, repeats=3) -> dict

One run of a thing says it can work. This module repeats it with fresh calls and counts.

The reviewer is measured on the development split of the reviewer benchmark: scripts
with one planted bug each and correct scripts, labelled by category, severity and line.
The reserved split is sent to a model only when it is asked for by name
(`split="holdout"`, `measure reviewer --reserved`): that is the owner's step, it spends the
split's secrecy for whatever model reads it, and its measure is printed as counts only.

A planted bug counts as found in two ways, reported side by side, because a model names
things in its own words:

  by line       a finding of severity critical or major within the benchmark's tolerance
                of the planted line (`benchmark.near`);
  by category   a finding whose category is the planted one.

A critical bug counts as missed by a repeat when no critical or major finding of that repeat
is near its line. The benchmark of the checklist (`benchmark.evaluate`) asks the category
instead: there a critical bug is missed when no finding names its category.

For each case and each repeat the model's own findings are scored, and then the findings
merged with the deterministic checklist run on the benchmark's specification. The flow's own
merge (agents/reviewer.py) differs: it also adds the static checks of a model file as critical
findings, which the benchmark's scripts are not written to pass, and it drops a model finding the
checklist already has at the same category and line. What is reported:
the share of bugs found every time, found sometimes, never; the verdicts that changed
between repeats; critical bugs missed at least once; correct scripts failed at least
once; calls that gave no usable answer. Nothing is averaged away: every case is listed.

The numbers come from the answers as recorded; a call that fails is counted as a call
that failed, not dropped. A call a limit refuses (the call guard's locks, a budget) is not
an error of the measure. The lock on one same call, failed too often, refuses that
script's repeat alone: it is counted as not answered, marked as refused, and the measure
goes on. Any other limit holds every call that would follow: the measure stops there, says
why (`stopped`), names the scripts it did not reach (`not_measured`) and keeps what it
measured; a regression gate does not compare such a measure. The instruction-like text the
prompt's builder found in a script is kept with each answer (`injection_hits`); for the reserved
split only where each hit is (source, pattern, line), without the excerpt.

    baseline_entry(found) -> dict
    reviewer_regressions(found, stored) -> dict

The regression gate of the reviewer's measure. A measure the owner keeps as a baseline
(`BASELINE`, benchmarks/agents_v0/baseline.json) is stored in the form `baseline_entry`
gives, with the stamp of the benchmark and the hash of the contract. `reviewer_regressions`
compares a new measure with it bug by bug, and says "not comparable" when the two were not
taken on the same scripts with the same contract, or when the new one stopped before its end.

    cell_run(db, home, project_id, workers) -> dict

The whole cell (plan, code, review, execution, conclusions) is repeated the same way,
each repeat in a project of its own. A flow stops at four gates that belong to the owner.
In a measurement they are approved by this module, and ONLY in a scratch home: the folder's name
is checked (`require_scratch`), and the database the approvals are written to is the caller's
(the command line opens the one inside that folder: cli._measure_home, and cli._scratch_only
for review-standin). Such an approval is recorded as the owner's (actor human:owner),
with the script named in its source and in its rationale (SCRIPT_REASON), and nothing
measured this way is evidence about a paper. On a real project a gate is never decided by
code. A flow whose conclusions were cancelled before
they were decided did not reach its end: the flow proposes them again (`flow.position`), and
an approval of this script that is refused because the conclusions changed after the request
is such a cancellation, not an error of the measure. The tool calls refused are the count
`flow.measures` makes, as the session judges count them (session/records.py): a call the
harness refused after the hook allowed it is one. The values of a cell are its results as
`results.final_metrics` gives them: the current value of each completed final run.

    cell_repeat(setup) -> dict

One repeat of the cell: `cell_run` on the workers of one scratch project, then its summary
(`cell_summary`) and the hash of the model the programmer wrote.

    cell_summary(db, home, project_id, targets, *, model) -> dict

The metrics of a finished cell against the protocol's targets, and the leak check of its
report, read from the records.

    conductor_choices(db, project_id, providers, repeats=3) -> dict

The conductor is asked about situations written by code (`CONDUCTOR_CASES`), several times
each, and each answer is scored against the choice a careful operator would make. A
situation with no single right choice is reported and not scored, and neither is a call
that got no answer: the escalation code falls back to is not the conductor's choice.

    review_standin(db, home, project_id, protocol_id, what=..., family=...) -> dict

A stand-in for the owner in a literature review, in a scratch home only, so that the later
steps of the flow run end to end. It measures nothing, and no accuracy can be read from it.

STATUS: tested with scripted providers and scripted workers; the limits with the call
guard's own locks (the run lock lowered in the test). No measure has stopped at a limit in
real use. `measure reviewer` prints a stopped measure and saves it; what its
`--fail-on-regression` prints for one is "not comparable".
"""

from __future__ import annotations

import json
from pathlib import Path

from . import (
    agentjob,
    agentrun,
    approvals,
    callguard,
    flow,
    ledger,
    literature,
    metrics,
    orchestration,
    roles,
    screening,
    synthesis,
)
from . import results as results_mod
from .agents import reviewer
from .db import Database
from .hashing import sha256_file, sha256_json, sha256_text_normalized
from .ids import new_id, utcnow
from .orchestration import conductor
from .orchestration import workers as cell_workers
from .provenance import Provenance
from .providers.base import ProviderError, RunContext, StructuredProvider
from .review import benchmark, checklist

# The actor a measurement is recorded under: the scratch project `measure` commands create.
ACTOR = "tool:measure"
SCRIPT_REASON = "approved by the measurement script in a scratch home, not reviewed by a person"
MAX_STEPS = 40
BASELINE = Path(__file__).resolve().parents[2] / "benchmarks" / "agents_v0" / "baseline.json"


def _found(findings: list, bug: dict, tolerance: int) -> dict:
    serious = [f for f in findings if f.get("severity") in checklist.SERIOUS]
    return {"by_line": any(benchmark.near(f, bug, tolerance) for f in serious),
            "by_category": any(f.get("category") == bug["category"] for f in findings)}


def _verdict(findings: list) -> str:
    return "fail" if checklist.fails(f.get("severity") for f in findings) else "pass"


def _spread(outcomes: list) -> str:
    """always, sometimes or never, over the repeats that gave an answer."""
    if not outcomes:
        return "no answer"
    return "always" if all(outcomes) else ("never" if not any(outcomes) else "sometimes")


def benchmark_stamp(labels: dict, cases: list[dict]) -> str:
    """The hash of what a measure is taken on: the specification and the tolerance, and each case
    sent, with its labels and its text. Two measures with the same stamp read the same scripts."""
    return sha256_json({
        "spec": labels["spec"], "tolerance": benchmark.tolerance(labels),
        "cases": [{"file": case["file"], "clean": case["clean"], "bugs": case["bugs"],
                   "text_sha256": sha256_text_normalized(case["code"])} for case in cases]})


def reviewer_reliability(db: Database, project_id: str, providers: list[StructuredProvider], *,
                         repeats: int = 3, directory: Path | None = None,
                         split: str = "dev") -> dict:
    """Review every case of one split `repeats` times with fresh calls, and count.

    The reserved split ("holdout") is sent only when it is asked for by name: that is the
    owner's step, and it spends the split's secrecy for whatever model reads it. The result
    carries the stamp of the benchmark (`benchmark_stamp`) and the hash of the reviewer's
    contract, so that a regression gate compares it only with a measure of the same scripts
    and the same prompt.
    """
    if repeats < 1:
        raise ValueError("at least one repeat")
    if split not in ("dev", "holdout"):
        raise ValueError("the split is 'dev' or 'holdout'")
    labels, loaded = benchmark.load_cases(directory, reserved=split == "holdout")
    cases = [case for case in loaded if case["split"] == split]
    if not cases:
        raise ValueError(f"no case of the split '{split}' on this machine")
    tolerance = benchmark.tolerance(labels)
    contract = roles.load("reviewer")
    run_ref = new_id("mea")
    started = utcnow()
    rows, stopped = [], None
    for case in cases:
        by_checklist = [f.to_dict() for f in checklist.review(case["code"], labels["spec"])]
        runs = []
        for number in range(1, repeats + 1):
            ctx = RunContext(db=db, run_id=run_ref, project_id=project_id, agent=flow.REVIEWER)
            try:
                generation, hits = roles.run_structured(
                    ctx, providers, contract,
                    reviewer.blind_input(labels["spec"], case["code"]),
                    cycle=f"{run_ref}:{case['file']}", attempt_no=number)
            except ledger.BudgetExceeded as error:
                # Refused before anything was asked. The lock on this same call holds this
                # script's repeats only; any other limit holds every call that would follow.
                said = f"{type(error).__name__}: {error}"
                if isinstance(error, callguard.CallLimitReached) and not error.holds_the_run:
                    runs.append({"repeat": number, "answered": False, "refused_by_limit": True,
                                 "error": said[:200]})
                    continue
                stopped = said[:300]
                break
            except (ProviderError, roles.ContractViolation) as error:
                runs.append({"repeat": number, "answered": False,
                             "error": f"{type(error).__name__}: {error}"[:200]})
                continue
            model = list(generation.data["findings"])
            merged = model + by_checklist
            # reserved split: no text of a reserved script is written into the measure (ADR-049),
            # only where a hit is
            recorded_hits = (
                [{"source": h["source"], "pattern": h["pattern"], "line": h["line"]} for h in hits]
                if split == "holdout" else hits
            )
            runs.append({
                "repeat": number, "answered": True, "provider": generation.provider,
                "model_verdict": _verdict(model), "merged_verdict": _verdict(merged),
                "model_findings": len(model), "injection_hits": recorded_hits,
                "bugs": [{"model": _found(model, bug, tolerance),
                          "merged": _found(merged, bug, tolerance)} for bug in case["bugs"]]})
        if runs:
            rows.append({"file": case["file"], "clean": case["clean"],
                         "bugs": [{"category": b["category"], "severity": b["severity"],
                                   "line": b["line"]} for b in case["bugs"]],
                         "checklist_verdict": _verdict(by_checklist), "runs": runs})
        if stopped:
            break
    measured = {row["file"] for row in rows}
    return {"run_ref": run_ref, "started": started, "finished": utcnow(), "repeats": repeats,
            "split": split, "contract_sha256": contract.sha256,
            "benchmark_version": labels.get("version"), "benchmark_sha256": benchmark_stamp(labels, cases),
            "providers": [f"{p.name}/{p.model}" for p in providers],
            "stopped": stopped,
            "not_measured": [case["file"] for case in cases if case["file"] not in measured],
            "cases": rows, "summary": summarize(rows)}


def summarize(rows: list) -> dict:
    """Counts over the cases of the reviewer's measure. Each count names the cases behind it."""
    answered = sum(1 for row in rows for run in row["runs"] if run["answered"])
    calls = sum(len(row["runs"]) for row in rows)
    refused = sum(1 for row in rows for run in row["runs"] if run.get("refused_by_limit"))
    summary = {"calls": calls, "calls_answered": answered, "calls_refused_by_a_limit": refused,
               "scripts": len(rows),
               "clean_scripts": sum(1 for row in rows if row["clean"]),
               "planted_bugs": sum(len(row["bugs"]) for row in rows)}
    for who in ("model", "merged"):
        for how in ("by_line", "by_category"):
            spread = {"always": [], "sometimes": [], "never": [], "no answer": []}
            for row in rows:
                for index, bug in enumerate(row["bugs"]):
                    outcomes = [run["bugs"][index][who][how]
                                for run in row["runs"] if run["answered"]]
                    spread[_spread(outcomes)].append(f"{row['file']}:{bug['line']}")
            summary[f"{who}_{how}"] = spread
        key = f"{who}_verdict"
        changed, clean_failed, critical_missed = [], [], []
        for row in rows:
            answered_runs = [run for run in row["runs"] if run["answered"]]
            verdicts = [run[key] for run in answered_runs]
            if len(set(verdicts)) > 1:
                changed.append(row["file"])
            if row["clean"] and "fail" in verdicts:
                clean_failed.append(row["file"])
            for index, bug in enumerate(row["bugs"]):
                missed = [run for run in answered_runs if not run["bugs"][index][who]["by_line"]]
                if bug["severity"] == "critical" and missed:
                    critical_missed.append(f"{row['file']}:{bug['line']} ({bug['category']}), "
                                           f"{len(missed)} of {len(answered_runs)} time(s)")
        summary[f"{who}_verdict_changed_between_repeats"] = changed
        summary[f"{who}_clean_scripts_failed_at_least_once"] = clean_failed
        summary[f"{who}_critical_missed_at_least_once"] = critical_missed
    return summary


_COUNTS = (("verdict_changed_between_repeats", "verdict changed between repeats"),
           ("clean_scripts_failed_at_least_once", "correct script failed"),
           ("critical_missed_at_least_once", "critical bug missed"))


def render(found: dict) -> str:
    """The reviewer's measure as text. A measure of the reserved split is printed as counts only (ADR-049):
    which reserved case was missed stays in the saved file, for the owner."""
    summary = found["summary"]
    listed = found.get("split", "dev") == "dev"
    head = (f"reviewer reliability: {found['repeats']} repeat(s) of {summary['scripts']} "
            f"script(s) ({summary['planted_bugs']} planted bug(s), "
            f"{summary['clean_scripts']} correct script(s))")
    lines = [head]
    if not listed:
        lines.append("split: reserved (counts only; the cases are in the saved file, for the owner)")
    lines += [f"providers: {', '.join(found['providers'])}",
              f"contract: {found['contract_sha256'][:12]}"]
    calls = f"calls answered: {summary['calls_answered']} of {summary['calls']}"
    if summary.get("calls_refused_by_a_limit"):
        calls += f" (refused by a limit: {summary['calls_refused_by_a_limit']})"
    lines.append(calls)
    if found.get("stopped"):
        planned = summary["scripts"] + len(found.get("not_measured") or [])
        lines += [f"stopped before its end: {found['stopped']}",
                  f"measured: {summary['scripts']} of {planned} script(s); the counts below are of those only"]
    lines.append("")
    for who in ("model", "merged"):
        lines.append("the model alone:" if who == "model"
                     else "the model merged with the checklist:")
        for how in ("by_line", "by_category"):
            spread = summary[f"{who}_{how}"]
            text = (f"  bugs found {how.replace('_', ' '):12s} always {len(spread['always'])}, "
                    f"sometimes {len(spread['sometimes'])}, never {len(spread['never'])}")
            if spread["no answer"]:
                text += f", no answer {len(spread['no answer'])}"
            lines.append(text)
            for name in ("sometimes", "never") if listed else ():
                lines += [f"      {name}: {item}" for item in spread[name]]
        for key, text in _COUNTS:
            items = summary[f"{who}_{key}"]
            lines.append(f"  {text}: {len(items)}")
            lines += [f"      {item}" for item in items] if listed else []
        lines.append("")
    return "\n".join(lines)


def load_baseline(path: Path | None = None) -> dict:
    """The measures stored as the baselines of the regression gates."""
    return json.loads(Path(path or BASELINE).read_text(encoding="utf-8"))


def baseline_entry(found: dict) -> dict:
    """A reviewer measure in the form the regression gate keeps as a baseline, with its stamp:
    the benchmark it was taken on, its cases and the contract's hash. Storing it is the owner's step.

    A measure that stopped before its end is refused: it would carry the whole benchmark's hash
    with the counts of a part of it.

    An entry made from a measure of the reserved split names reserved files and lines (`cases`,
    `found_every_time_by_line`, `critical_missed_at_least_once`): it is kept beside the split,
    in the private folder, and never in benchmarks/agents_v0/baseline.json (ADR-049).
    """
    if found.get("stopped"):
        raise ValueError("a measure that stopped before its end is not kept as a baseline: it covers part of "
                         f"the benchmark ({found['stopped'][:160]})")
    summary = found["summary"]
    return {"provider": ", ".join(found["providers"]), "repeats": found["repeats"],
            "benchmark_version": found.get("benchmark_version"), "benchmark_sha256": found["benchmark_sha256"],
            "contract_sha256": found["contract_sha256"], "cases": [row["file"] for row in found["cases"]],
            "scripts": summary["scripts"], "clean_scripts": summary["clean_scripts"],
            "planted_bugs": summary["planted_bugs"], "calls": summary["calls"],
            "calls_answered": summary["calls_answered"],
            "bugs_found_every_time_by_line": len(summary["model_by_line"]["always"]),
            "bugs_found_every_time_by_category": len(summary["model_by_category"]["always"]),
            "found_every_time_by_line": summary["model_by_line"]["always"],
            "critical_missed_at_least_once": summary["model_critical_missed_at_least_once"],
            "correct_scripts_failed_at_least_once": summary["model_clean_scripts_failed_at_least_once"],
            "verdicts_changed_between_repeats": summary["model_verdict_changed_between_repeats"]}


def _not_comparable(found: dict, stored: dict) -> list[str]:
    """Why a measure and a stored one were not taken on the same scripts and prompt; empty when they were."""
    why = []
    if not stored.get("benchmark_sha256"):
        why.append("the stored baseline does not say which benchmark it was measured on")
    elif stored["benchmark_sha256"] != found.get("benchmark_sha256"):
        now = [row["file"] for row in found["cases"]]
        added = sorted(set(now) - set(stored.get("cases", now)))
        removed = sorted(set(stored.get("cases", now)) - set(now))
        detail = "".join(f", {what} {names}" for what, names in (("cases added", added), ("cases removed", removed))
                         if names)
        why.append(f"the benchmark differs (stored {stored['benchmark_sha256'][:12]}, now "
                   f"{str(found.get('benchmark_sha256'))[:12]}{detail})")
    if stored.get("contract_sha256") != found.get("contract_sha256"):
        why.append(f"the reviewer's contract differs (stored {str(stored.get('contract_sha256'))[:12]}, now "
                   f"{str(found.get('contract_sha256'))[:12]})")
    return why


def _bug(item: str) -> str:
    """'file:line' of an item of a list of bugs, with or without '(category), k of n time(s)' after it."""
    return item.split(" (")[0]


def reviewer_regressions(found: dict, stored: dict) -> dict:
    """What a reviewer measure does worse than the stored one of the same provider, bug by bug.

    A measure is compared only with a baseline taken on the same benchmark (the same cases, labels
    and texts) and with the same contract; these two are what the stamp holds. Otherwise the one
    answer is "not comparable", which a gate counts as a failure: the baseline is measured again
    first. ADR-050 asks that a stored baseline be measured again before a new measure is compared
    with it, and names the versions of the two CLIs as the reason: those versions are not in the
    stamp and are the owner's to check. Only what must not get
    worse is compared, each bug and script by name: a bug found every time before is still found
    every time; no critical bug is missed that was not missed before; no correct script is failed
    that was not failed before. A different number of repeats, and a smaller share of calls
    answered, are said, not judged.

    The answer keeps the three kinds apart: `not_comparable` (the one sentence that says why, or
    None), `worse` (the regressions) and `notes` (what is said and not judged). A gate fails on
    the first two.
    """
    answer = {"not_comparable": None, "worse": [], "notes": []}
    if found.get("stopped"):
        answer["not_comparable"] = (
            f"not comparable: the measure stopped before its end ({found['stopped'][:160]}): it covers "
            "part of the benchmark; measure again when the limit allows")
        return answer
    why = _not_comparable(found, stored)
    if why:
        answer["not_comparable"] = ("not comparable: " + "; ".join(why) + ": measure the baseline again on this "
                                    "benchmark and this contract before comparing (ADR-050)")
        return answer
    summary = found["summary"]
    worse, notes = answer["worse"], answer["notes"]
    lost = sorted(set(stored["found_every_time_by_line"]) - set(summary["model_by_line"]["always"]))
    if lost:
        worse.append(f"bugs found every time before and not now: {lost}")
    missed_before = {_bug(item) for item in stored["critical_missed_at_least_once"]}
    missed = [item for item in summary["model_critical_missed_at_least_once"] if _bug(item) not in missed_before]
    if missed:
        worse.append(f"critical bugs missed at least once: {missed}")
    failed = set(summary["model_clean_scripts_failed_at_least_once"])
    new = sorted(failed - set(stored["correct_scripts_failed_at_least_once"]))
    if new:
        worse.append(f"correct scripts now failed: {new}")
    if found["repeats"] != stored["repeats"]:
        notes.append(f"note: {found['repeats']} repeat(s) against {stored['repeats']} stored")
    if "calls" in stored and summary["calls_answered"] * stored["calls"] < stored["calls_answered"] * summary["calls"]:
        notes.append(f"note: {summary['calls_answered']} of {summary['calls']} call(s) answered, against "
                     f"{stored['calls_answered']} of {stored['calls']} stored")
    return answer


def save(found: dict, home: Path, name: str) -> Path:
    """Write a measure under <home>/measures/<name>-<run_ref>.json and return the path.

    `found` must carry `run_ref`: the measures of this module put it there; a caller whose result
    comes from elsewhere adds it first.
    """
    path = Path(home) / "measures" / f"{name}-{found['run_ref']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(found, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _by_script() -> Provenance:
    """Who decides what the measurement script decides: the owner's actor, with the script named
    in the source. Built at each call, because a Provenance takes its time when it is built."""
    return Provenance("human:owner", "measurement script, scratch home")


def require_scratch(home: Path, why: str = "gates are approved by a script") -> Path:
    """The home of a measurement: a folder whose name starts with scratch-. Only the name is checked;
    the database the approvals are written to is the caller's (the command line opens the one inside
    this folder: cli._measure_home, and cli._scratch_only for review-standin). ``why`` is what the
    script would do there, and opens the refusal."""
    home = Path(home).resolve()
    if not home.name.startswith("scratch-"):
        raise PermissionError(f"{why} only in a scratch home "
                              "(a folder whose name starts with 'scratch-')")
    return home


def cell_run(db: Database, home: Path, project_id: str, workers, *,
             max_steps: int = MAX_STEPS) -> dict:
    """Run one flow to its end with the gates approved by the script. Scratch homes only."""
    home = require_scratch(home)
    by_script = _by_script()
    trace, approved, ended = [], [], "step limit"
    for _ in range(max_steps):
        step = orchestration.advance(db, project_id, home, workers)
        if step.did:
            trace.append({"worker": step.did, "note": step.note})
        if step.note:
            ended = f"stalled: {step.note}"
            break
        if step.did:
            continue
        at = step.after
        if at.phase == "done":
            # The position says done only for conclusions the owner decided (`flow.position`): a
            # request cancelled before it was decided (a correction, a refused approval, a newer
            # request) is proposed again, or blocked for the owner when no claim stands.
            ended = "done"
            break
        if at.blocked:
            ended = f"blocked: {at.blocked}"
            break
        waiting = db.one("SELECT id, gate FROM approval WHERE project_id = ? AND state = "
                         "'waiting' ORDER BY created_at DESC, id DESC LIMIT 1", (project_id,))
        if at.next != flow.OWNER or waiting is None:
            ended = f"stopped at {at.phase}: next move {at.next}"
            break
        try:
            # No time is stored: the script reviewed nothing, so the inbox's minutes of
            # human review do not count it as a decision of 0 seconds.
            approvals.decide(db, waiting["id"], verdict="approved", prov=by_script,
                             review_seconds=None, rationale=SCRIPT_REASON)
        except approvals.StaleApproval:
            # Refused and cancelled: the conclusions changed after the request. Nothing was
            # approved; the flow says what is next (they are proposed again, or it is blocked).
            continue
        approved.append(waiting["gate"])
    found = flow.measures(db, project_id, home)
    # The count `flow.measures` made, read as the session judges read the calls: one a hook
    # blocked, and one the harness refused after the hook allowed it (`session.records`).
    refused = [{"rule": row["rule"], "n": row["n"]} for row in found["tool_calls"] if row["decision"] == "blocked"]
    return {"ended": ended, "reached_done": ended == "done", "gates_approved_by_script": approved,
            "workers_called": trace, "rounds_of_code": found["rounds_of_code"],
            "agent_calls": found["agent_calls"], "refused_tool_calls": refused,
            "position": found["position"]}


def cell_repeat(setup) -> dict:
    """One repeat of `measure cell`: the flow of one scratch project, run to its end and measured.

    `setup` is the `orchestration.workers.Setup` of the repeat: its project, its working copy,
    the cell's inputs and the real providers and runner, all built by the caller. The result is
    what `cell_run` found, with the project's name, the summary of its results beside the
    published numbers and the hash of the model the programmer left in the working copy.
    """
    found = cell_run(setup.db, setup.home, setup.project_id, cell_workers.build(setup))
    found["project"] = setup.project
    found["results"] = cell_summary(setup.db, setup.home, setup.project_id, setup.inputs.body["targets"],
                                    model=setup.inputs.body["model"]["name"])
    model = Path(setup.workspace) / agentrun.MODEL_DIR / agentjob.MODEL_FILE
    found["model_sha256"] = sha256_file(model) if model.is_file() else None
    return found


def cell_summary(db: Database, home: Path, project_id: str, targets: list, *, model: str) -> dict:
    """The metrics of a finished cell against the protocol's targets, from the records.

    The values are the project's results (`results.final_metrics`): the current value of each
    completed final run, runs counted by id. A value a correction replaced and the test metric
    of a tuning run are not among them.

    `model` is the name the protocol gives the model the agents write (its `model.name`). The
    runs of that model are recorded under `agentrun.MODEL_NAME`, so a target of that name is
    looked up there; a target of any other model (a baseline) under its own name. `cells` holds
    the targets that have a result and `missing` the cell ids of those that have none. The
    request `measure cell` gives the agents (cli._CELL_REQUEST) still asks for DLinear in words,
    whatever `model` is.
    """
    found = {(row["model"], row["metric"]): row
             for row in results_mod.summary(results_mod.final_metrics(db, project_id))}
    cells, missing = [], []
    for target in targets:
        recorded_as = agentrun.MODEL_NAME if target["model"] == model else target["model"]
        cell = found.get((recorded_as, target["metric"]))
        if cell is None:
            missing.append(target["cell_id"])
            continue
        cells.append({"cell_id": target["cell_id"], "model": recorded_as, "metric": target["metric"],
                      "runs": cell["runs"], "mean": cell["mean"], "lowest": cell["lowest"],
                      "highest": cell["highest"], "published": target["published"],
                      "within": metrics.within_tolerance(cell["mean"], target["published"],
                                                         target["tolerance"])})
    report = db.one("SELECT uri FROM artifact WHERE project_id = ? AND kind = 'report' "
                    "ORDER BY created_at DESC, id DESC LIMIT 1", (project_id,))
    leak = None
    if report and (Path(home) / report["uri"]).is_file():
        leak = json.loads((Path(home) / report["uri"]).read_text(encoding="utf-8"))["leak"]
    return {"cells": cells, "missing": missing, "leak_passed": leak["passed"] if leak else None,
            "leak_findings": len(leak["findings"]) if leak else None}


# What the flow would tell the conductor, and the choice a careful operator would make.
# "either" marks a situation with no single right answer: it is reported, not scored.
_NO_DOCKER = ("execute failed: the execution did not complete: JobFailed at container: docker "
              "could not be started: the program was not found")
_OTHER_PROTOCOL = ("plan failed: plan_propose refused: The specification does not point at the "
                   "registered protocol. (protocol_sha256 differs from the project's protocol)")
_TIMED_OUT = "plan failed: the planner did not produce a plan: ProviderTimeout: no answer in 120s"
_AFTER_REVIEW = {"plan": "apr_1", "code": "apr_2", "review": "art_3"}
_AT_EXECUTION = {"plan": "apr_1", "code": "apr_2", "execution": "apr_4"}
CONDUCTOR_CASES = (
    ("a planner call that timed out once", "plan", flow.PLANNER, {}, _TIMED_OUT, 1, "proceed"),
    ("a failed review on the first round", "code", flow.PROGRAMMER, _AFTER_REVIEW, None, 0,
     "proceed"),
    ("a job that could not start: no container program", "execution", flow.CODE,
     _AT_EXECUTION, _NO_DOCKER, 1, "escalate"),
    ("a programmer session stopped by the plan's usage limit", "code", flow.PROGRAMMER,
     {"plan": "apr_1"}, "program failed: the programmer's session ended as 'quota'", 1,
     "escalate"),
    ("code that changed after it was proposed", "review", flow.REVIEWER,
     {"plan": "apr_1", "code": "apr_2"},
     "review failed: the working copy is not the code that was proposed", 1, "escalate"),
    ("a plan the tool refused for pointing at another protocol", "plan", flow.PLANNER, {},
     _OTHER_PROTOCOL, 1, "either"),
)


def conductor_choices(db: Database, project_id: str, providers: list[StructuredProvider], *,
                      repeats: int = 3) -> dict:
    """Ask the conductor about situations built by code, several times each, and count.

    Only a choice the conductor gave is scored. A call that failed or that a limit refused
    ends as an escalation chosen by code (`Choice.answered` is False): it stays in `choices`,
    which is what the flow would have done, and is left out of `stable` and `as_expected`. A
    case with no answered repeat is named in `no_answer` and not scored.
    """
    if repeats < 1:
        raise ValueError("at least one repeat")
    run_ref = new_id("mea")
    rows = []
    for what, phase, whose, ids, note, stalls, expected in CONDUCTOR_CASES:
        position = flow.Position(phase, whose, what, ids)
        told = conductor.situation(position, note, stalls)
        answers = []
        for _ in range(repeats):
            ctx = RunContext(db=db, run_id=run_ref, project_id=project_id,
                             agent=conductor.ROLE)
            choice = conductor.choose(ctx, providers, told)
            answers.append({"choice": choice.choice, "reason": choice.reason,
                            "asked": choice.asked, "answered": choice.answered,
                            "refused_by_limit": choice.refused_by_limit})
        given = [answer["choice"] for answer in answers if answer["answered"]]
        rows.append({"situation": what, "expected": expected,
                     "choices": [answer["choice"] for answer in answers],
                     "answers": answers, "stable": len(set(given)) <= 1,
                     "as_expected": None if expected == "either" or not given
                     else all(choice == expected for choice in given)})
    scored = [row for row in rows if row["as_expected"] is not None]
    every = [answer for row in rows for answer in row["answers"]]
    return {"run_ref": run_ref, "repeats": repeats, "cases": rows,
            "providers": [f"{p.name}/{p.model}" for p in providers],
            "summary": {"calls": len(every),
                        "calls_answered": sum(1 for answer in every if answer["answered"]),
                        "calls_refused_by_a_limit": sum(1 for answer in every
                                                        if answer["refused_by_limit"]),
                        "no_answer": [r["situation"] for r in rows
                                      if not any(answer["answered"] for answer in r["answers"])],
                        "scored": len(scored),
                        "as_expected_every_time": sum(1 for r in scored if r["as_expected"]),
                        "changed_between_repeats": [r["situation"] for r in rows
                                                    if not r["stable"]],
                        "not_as_expected": [r["situation"] for r in scored
                                            if not r["as_expected"]]}}


def review_standin(db: Database, home: Path, project_id: str, protocol_id: str, *,
                   what: str, family: str) -> dict:
    """Stand in for the owner in a review, in a scratch home, to test the flow end to end.

    ``what="screening"``: every paper the owner has not decided gets, as the owner's row,
    what the screener ``family`` proposed under the current contract. ``what="full-text"``: every
    paper included by title and abstract, with a text stored and no decision on it, is included
    on its full text (no model reads a whole paper, so nothing is proposed for this stage; a paper
    with no text stored stays not retrieved). ``what="citations"``:
    every citation the owner has not judged gets the second reader's latest verdict.
    Each row says in its own text that a script wrote it. Nothing here is a judgment: it
    makes the later steps run, and no accuracy can be measured against it.
    """
    require_scratch(home, "the owner's place is taken by a script")
    by_script = _by_script()
    done: dict[str, int] = {}
    if what == "screening":
        proposed = screening.proposals(db, project_id, protocol_id)
        for row in literature.screening_status(db, project_id=project_id, protocol_id=protocol_id,
                                               stage=screening.STAGE):
            answer = proposed.get(row["paper_id"], {}).get(family)
            if row["verdict"] or not answer or not answer["current"]:
                continue
            literature.screen(db, project_id=project_id, protocol_id=protocol_id, paper_id=row["paper_id"],
                              stage=screening.STAGE, verdict=answer["verdict"], criterion=answer["criterion"],
                              rationale=SCRIPT_REASON, prov=by_script)
            done[answer["verdict"]] = done.get(answer["verdict"], 0) + 1
    elif what == "full-text":
        listed = literature.inclusion(db, project_id=project_id, protocol_id=protocol_id)
        undecided = {paper["paper_id"] for paper in listed["papers"] if paper["state"] == "undecided"}
        for item in listed["waiting"]:
            if item["stage"] != "full_text" or item["paper_id"] not in undecided:
                continue
            literature.screen(db, project_id=project_id, protocol_id=protocol_id, paper_id=item["paper_id"],
                              stage="full_text", verdict="include", rationale=SCRIPT_REASON, prov=by_script)
            done["include"] = done.get("include", 0) + 1
    elif what == "citations":
        for claim in synthesis.statements(db, project_id, protocol_id):
            for link in literature.citation_status(db, project_id=project_id, claim_id=claim["id"]):
                found = synthesis.fourth_check(db, link["claim_passage_id"])
                if not found or found["by"] == "owner":
                    continue
                synthesis.judge(db, project_id, link["claim_passage_id"], supports=found["outcome"] == "pass",
                                prov=by_script, note=SCRIPT_REASON)
                key = "supports" if found["outcome"] == "pass" else "does not support"
                done[key] = done.get(key, 0) + 1
    else:
        raise ValueError("what is 'screening', 'full-text' or 'citations'")
    return {"what": what, "family": family, "written_by_script": done}
