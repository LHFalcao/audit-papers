"""Measuring the agents: how often a role gets it right, and how much it changes.

    reviewer_reliability(db, project_id, providers, repeats=3) -> dict

One run of a thing says it can work. This module repeats it with fresh calls and counts.

The reviewer is measured on the development split of the reviewer benchmark: scripts
with one planted bug each and correct scripts, labelled by category, severity and line.
The reserved split is never used here, whether or not it is on this machine: no model
may have seen it, and the owner runs it himself.

A planted bug counts as found in two ways, reported side by side, because a model names
things in its own words:

  by line       a finding of severity critical or major within the benchmark's tolerance
                of the planted line;
  by category   a finding whose category is the planted one.

For each case and each repeat the model's own findings are scored, and then the findings
merged with the deterministic checklist, which is what the flow uses. What is reported:
the share of bugs found every time, found sometimes, never; the verdicts that changed
between repeats; critical bugs missed at least once; correct scripts failed at least
once; calls that gave no usable answer. Nothing is averaged away: every case is listed.

The numbers come from the answers as recorded; a call that fails is counted as a call
that failed, not dropped.

    cell_run(db, home, project_id, workers) -> dict

The whole cell (plan, code, review, execution, conclusions) is repeated the same way,
each repeat in a project of its own. A flow stops at four gates that belong to the owner.
In a measurement they are approved by this module, and ONLY in a scratch home: the
function refuses any other. Such an approval is recorded as what it is (decided by the
measurement script), and nothing measured this way is evidence about a paper. On a real
project a gate is never decided by code.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import approvals, flow, roles
from .db import Database
from .ids import new_id, utcnow
from .provenance import Provenance
from .providers.base import ProviderError, RunContext, StructuredProvider
from .review import benchmark, checklist

REVIEWER = "agent:reviewer"
SCRIPT_REASON = "approved by the measurement script in a scratch home, not reviewed by a person"
MAX_STEPS = 40
_SERIOUS = ("critical", "major")


def _found(findings: list, bug: dict, tolerance: int) -> dict:
    serious = [f for f in findings if f.get("severity") in _SERIOUS]
    return {"by_line": any(abs(int(f.get("line", 0)) - bug["line"]) <= tolerance
                           for f in serious),
            "by_category": any(f.get("category") == bug["category"] for f in findings)}


def _verdict(findings: list) -> str:
    return "fail" if any(f.get("severity") in _SERIOUS for f in findings) else "pass"


def _spread(outcomes: list) -> str:
    """always, sometimes or never, over the repeats that gave an answer."""
    if not outcomes:
        return "no answer"
    return "always" if all(outcomes) else ("never" if not any(outcomes) else "sometimes")


def reviewer_reliability(db: Database, project_id: str, providers: list[StructuredProvider], *,
                         repeats: int = 3, directory: Path | None = None,
                         split: str = "dev") -> dict:
    """Review every case of one split `repeats` times with fresh calls, and count.

    The reserved split ("holdout") is sent only when it is asked for by name: that is the
    owner's step, and it spends the split's secrecy for whatever model reads it.
    """
    if repeats < 1:
        raise ValueError("at least one repeat")
    if split not in ("dev", "holdout"):
        raise ValueError("the split is 'dev' or 'holdout'")
    labels, cases = benchmark.load_cases(directory)
    cases = [case for case in cases if case["split"] == split]
    if not cases:
        raise ValueError(f"no case of the split '{split}' on this machine")
    tolerance = labels.get("localization_tolerance_lines", 2)
    specification = json.dumps(labels["spec"], sort_keys=True)
    contract = roles.load("reviewer")
    run_ref = new_id("mea")
    started = utcnow()
    rows = []
    for case in cases:
        by_checklist = [f.to_dict() for f in checklist.review(case["code"], labels["spec"])]
        runs = []
        for number in range(1, repeats + 1):
            ctx = RunContext(db=db, run_id=run_ref, project_id=project_id, agent=REVIEWER)
            try:
                generation, _ = roles.run_structured(
                    ctx, providers, contract,
                    {"script": case["code"], "specification": specification},
                    cycle=f"{run_ref}:{case['file']}", attempt_no=number)
            except (ProviderError, roles.ContractViolation) as error:
                runs.append({"repeat": number, "answered": False,
                             "error": f"{type(error).__name__}: {error}"[:200]})
                continue
            model = list(generation.data["findings"])
            merged = model + by_checklist
            runs.append({
                "repeat": number, "answered": True, "provider": generation.provider,
                "model_verdict": _verdict(model), "merged_verdict": _verdict(merged),
                "model_findings": len(model),
                "bugs": [{"model": _found(model, bug, tolerance),
                          "merged": _found(merged, bug, tolerance)} for bug in case["bugs"]]})
        rows.append({"file": case["file"], "clean": case["clean"],
                     "bugs": [{"category": b["category"], "severity": b["severity"],
                               "line": b["line"]} for b in case["bugs"]],
                     "checklist_verdict": _verdict(by_checklist), "runs": runs})
    return {"run_ref": run_ref, "started": started, "finished": utcnow(), "repeats": repeats,
            "split": split, "contract_sha256": contract.sha256,
            "providers": [f"{p.name}/{p.model}" for p in providers],
            "cases": rows, "summary": summarize(rows)}


def summarize(rows: list) -> dict:
    """Counts over the cases. Each count names the cases behind it."""
    answered = sum(1 for row in rows for run in row["runs"] if run["answered"])
    calls = sum(len(row["runs"]) for row in rows)
    summary = {"calls": calls, "calls_answered": answered, "scripts": len(rows),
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
            verdicts = [run[key] for run in row["runs"] if run["answered"]]
            if len(set(verdicts)) > 1:
                changed.append(row["file"])
            if row["clean"] and "fail" in verdicts:
                clean_failed.append(row["file"])
            for index, bug in enumerate(row["bugs"]):
                missed = [run for run in row["runs"] if run["answered"]
                          and not run["bugs"][index][who]["by_line"]]
                if bug["severity"] == "critical" and missed:
                    critical_missed.append(f"{row['file']}:{bug['line']} ({bug['category']}), "
                                           f"{len(missed)} of {len(verdicts)} time(s)")
        summary[f"{who}_verdict_changed_between_repeats"] = changed
        summary[f"{who}_clean_scripts_failed_at_least_once"] = clean_failed
        summary[f"{who}_critical_missed_at_least_once"] = critical_missed
    return summary


_COUNTS = (("verdict_changed_between_repeats", "verdict changed between repeats"),
           ("clean_scripts_failed_at_least_once", "correct script failed"),
           ("critical_missed_at_least_once", "critical bug missed"))


def render(found: dict) -> str:
    summary = found["summary"]
    head = (f"reviewer reliability: {found['repeats']} repeat(s) of {summary['scripts']} "
            f"script(s) ({summary['planted_bugs']} planted bug(s), "
            f"{summary['clean_scripts']} correct script(s))")
    lines = [head,
             f"providers: {', '.join(found['providers'])}",
             f"contract: {found['contract_sha256'][:12]}",
             f"calls answered: {summary['calls_answered']} of {summary['calls']}", ""]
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
            for name in ("sometimes", "never"):
                lines += [f"      {name}: {item}" for item in spread[name]]
        for key, text in _COUNTS:
            items = summary[f"{who}_{key}"]
            lines.append(f"  {text}: {len(items)}")
            lines += [f"      {item}" for item in items]
        lines.append("")
    return "\n".join(lines)


def save(found: dict, home: Path, name: str) -> Path:
    path = Path(home) / "measures" / f"{name}-{found['run_ref']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(found, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def require_scratch(home: Path) -> Path:
    """The home of a measurement. Anything but a scratch folder is refused."""
    home = Path(home).resolve()
    if not home.name.startswith("scratch-"):
        raise PermissionError("gates are approved by a script only in a scratch home "
                              "(a folder whose name starts with 'scratch-')")
    return home


def cell_run(db: Database, home: Path, project_id: str, workers, *,
             max_steps: int = MAX_STEPS) -> dict:
    """Run one flow to its end with the gates approved by the script. Scratch homes only."""
    from .orchestration import advance

    home = require_scratch(home)
    by_script = Provenance("human:owner", "measurement script, scratch home")
    trace, approved, ended = [], [], "step limit"
    for _ in range(max_steps):
        step = advance(db, project_id, home, workers)
        if step.did:
            trace.append({"worker": step.did, "note": step.note})
        if step.note:
            ended = f"stalled: {step.note}"
            break
        if step.did:
            continue
        at = step.after
        if at.phase == "done":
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
        approvals.decide(db, waiting["id"], verdict="approved", prov=by_script,
                         review_seconds=0.0, rationale=SCRIPT_REASON)
        approved.append(waiting["gate"])
    found = flow.measures(db, project_id, home)
    refused = db.query(
        "SELECT rule, COUNT(*) AS n FROM tool_call WHERE project_id = ? AND phase = 'decision' "
        "AND decision = 'blocked' GROUP BY rule ORDER BY rule", (project_id,))
    return {"ended": ended, "reached_done": ended == "done", "gates_approved_by_script": approved,
            "workers_called": trace, "rounds_of_code": found["rounds_of_code"],
            "agent_calls": found["agent_calls"], "refused_tool_calls": refused,
            "position": found["position"]}


def cell_summary(db: Database, home: Path, project_id: str, targets: list) -> dict:
    """The metrics of a finished cell against the protocol's targets, from the records."""
    from . import metrics

    rows = db.query(
        "SELECT d.name AS model, m.name AS metric, m.value FROM metric m "
        "JOIN run r ON r.id = m.run_id JOIN model d ON d.id = r.model_id "
        "WHERE r.project_id = ? AND r.status = 'completed'", (project_id,))
    cells = []
    for target in targets:
        model = "AgentModel" if target["model"] == "DLinear" else target["model"]
        values = [row["value"] for row in rows
                  if row["model"] == model and row["metric"] == target["metric"]]
        if not values:
            continue
        mean = sum(values) / len(values)
        cells.append({"cell_id": target["cell_id"], "model": model, "metric": target["metric"],
                      "runs": len(values), "mean": mean, "lowest": min(values),
                      "highest": max(values), "published": target["published"],
                      "within": metrics.within_tolerance(mean, target["published"],
                                                         target["tolerance"])})
    report = db.one("SELECT uri FROM artifact WHERE project_id = ? AND kind = 'report' "
                    "ORDER BY created_at DESC, id DESC LIMIT 1", (project_id,))
    leak = None
    if report and (Path(home) / report["uri"]).is_file():
        leak = json.loads((Path(home) / report["uri"]).read_text(encoding="utf-8"))["leak"]
    return {"cells": cells, "leak_passed": leak["passed"] if leak else None,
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
    """Ask the conductor about situations built by code, several times each, and count."""
    from .orchestration import conductor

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
                            "asked": choice.asked})
        chosen = [answer["choice"] for answer in answers]
        rows.append({"situation": what, "expected": expected, "choices": chosen,
                     "answers": answers, "stable": len(set(chosen)) == 1,
                     "as_expected": None if expected == "either"
                     else all(choice == expected for choice in chosen)})
    scored = [row for row in rows if row["as_expected"] is not None]
    return {"run_ref": run_ref, "repeats": repeats, "cases": rows,
            "providers": [f"{p.name}/{p.model}" for p in providers],
            "summary": {"scored": len(scored),
                        "as_expected_every_time": sum(1 for r in scored if r["as_expected"]),
                        "changed_between_repeats": [r["situation"] for r in rows
                                                    if not r["stable"]],
                        "not_as_expected": [r["situation"] for r in scored
                                            if not r["as_expected"]]}}


def review_standin(db: Database, home: Path, project_id: str, protocol_id: str, *,
                   what: str, family: str) -> dict:
    """Stand in for the owner in a review, in a scratch home, to test the flow end to end.

    ``what="screening"``: every paper the owner has not decided gets, as the owner's row,
    what the screener ``family`` proposed under the current contract. ``what="citations"``:
    every citation the owner has not judged gets the second reader's latest verdict.
    Each row says in its own text that a script wrote it. Nothing here is a judgment: it
    makes the later steps run, and no accuracy can be measured against it.
    """
    from . import literature, screening, synthesis

    require_scratch(home)
    by_script = Provenance("human:owner", "measurement script, scratch home")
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
        raise ValueError("what is 'screening' or 'citations'")
    return {"what": what, "family": family, "written_by_script": done}


BASELINE = Path(__file__).resolve().parents[2] / "benchmarks" / "agents_v0" / "baseline.json"


def load_baseline(path: Path | None = None) -> dict:
    """The measures stored as the baselines of the regression gates."""
    return json.loads(Path(path or BASELINE).read_text(encoding="utf-8"))


def reviewer_regressions(found: dict, stored: dict) -> list[str]:
    """What a reviewer measure does worse than the stored one of the same provider.

    Only what must not get worse is compared: bugs found every time, critical bugs
    missed, correct scripts failed. A different number of repeats is said, not judged.
    """
    summary = found["summary"]
    worse = []
    every_time = len(summary["model_by_line"]["always"])
    if every_time < stored["bugs_found_every_time_by_line"]:
        worse.append(f"bugs found every time fell from "
                     f"{stored['bugs_found_every_time_by_line']} to {every_time}")
    missed = summary["model_critical_missed_at_least_once"]
    if len(missed) > len(stored["critical_missed_at_least_once"]):
        worse.append(f"critical bugs missed at least once: {missed}")
    failed = set(summary["model_clean_scripts_failed_at_least_once"])
    new = sorted(failed - set(stored["correct_scripts_failed_at_least_once"]))
    if new:
        worse.append(f"correct scripts now failed: {new}")
    if found["repeats"] != stored["repeats"]:
        worse.append(f"note: {found['repeats']} repeat(s) against {stored['repeats']} stored")
    return worse
