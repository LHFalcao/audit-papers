"""The real workers of the flow: what each step does, with the project's own pieces.

    build(setup) -> Workers

  plan               the planner's contract, one recorded call; the answer is registered
                     through the tool `plan_propose`, which checks it and asks for gate 1
  program            the programmer's contract, one recorded session in the working copy;
                     then the tool `code_propose` checks the code and asks for gate 2, and
                     the earlier gate-2 requests of the same plan that still wait are
                     cancelled: only the newest round can be approved
  review             the reviewer's contract on every file the job will run and every
                     other changed Python file, merged with the deterministic checklist;
                     the report is stored for that exact code, with the instruction-like
                     text found in the files. No file to review stops the step. A file
                     the reviewer agent did not review (it failed, or none was given) is
                     marked "not reviewed by an agent" (ADR-046). When the checklist
                     fails the code, the review is recorded with the mark and the code
                     goes back to the programmer: a defect found is a defect. When it
                     passes, nothing is recorded, since the checklist alone is not a
                     review the owner may rely on: the step stops with the mark in its
                     note, and the reviewer agent is asked again on the next run
  request_execution  code asks for gate 3 on the approved code
  execute            the approved code runs in the job harness and is recorded as
                     evidence (agentrun.execute); a failure ends the execution as failed
  conclude           claims for the completed execution, challenged by the deterministic
                     devil's advocate, and gate 4 is asked (agentrun.conclude)

The last two need to know the cell (`Setup.inputs`) and how to run a job
(`Setup.runner`); without them they fail and say so.

What a worker hands to a role is built here from records, never from a role's live answer:
the reviewer gets the specification and the files, and its contract has no input
for anything else. The deterministic checklist also gets the window of the cell (none
without a cell): the lookback and the horizon for a file the job runs, and it is told that
the harness runs that file; the horizon alone for any other changed file (`_window`). The
programmer gets the reviewer's findings as they were recorded with the review and, when the
owner rejected the code at gate 2, his reason as one more finding (rule OWNER); when the
model failed in the harness, one finding (rule RUN) with what the job said.

A proposal goes through the same tool an agent session would call (the registry), so it
is checked by the same code and leaves the same `tool_call` record.

A call that a limit refuses (a call guard lock, a budget) is not caught by a worker: the
step ends as refused by a limit, and nothing is recorded in its name. The programmer's
session is the one case where the refusal does not arrive as an exception: the session
runner records it on the session's task row and returns 'blocked', and the worker reads
it back from that row and raises it (callguard.recorded_refusal).

A session that ended in any other way than 'ok' fails the step, and the note says how the
supervisor saw it end (its status and detail, written by code): a session ended at its
limit of tool calls is recorded as an 'error', and the note is what tells the conductor
that a limit ended it.

STATUS: tested with scripted providers, a stand-in for the session, and the real session
runner with a stand-in for the harness: up to the call guard (a refused session never
starts a process), on a database its hook cannot reach, with a harness too old and with
one that exits with an error (the last two on the home's own database, the only one a
session starts on). No real model has run through a worker. The cell's lookback reaches
the checklist again since the checklist reads `window_size` as a kernel in a file the
harness runs; a model that names its lookback `window_size` and fixes another value is
not caught by the checklist. The mark "not reviewed by an agent" and the instruction-like
text are in a recorded review; `inbox show` prints them for a gate-2 request. A pass the
reviewer agent did not give is not recorded, so `flow.position` keeps saying the code has
not been reviewed, and the owner learns of the mark from the step's note (the flow run's
output, the `flow:stalled` audit entry, the graph's pause).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .. import agentrun, approvals, audit, callguard, flow, memory, roles
from .. import protocol as protocol_mod
from ..agents import reviewer
from ..codestate import working_copy_sha256
from ..db import Database
from ..flow import PLANNER, PROGRAMMER, REVIEWER, Position
from ..hashing import sha256_file
from ..ids import new_id
from ..provenance import Provenance
from ..providers.base import (
    ProviderError,
    RunContext,
    StructuredProvider,
    without_the_model_s_words,
)
from ..review import checklist
from ..tools import Refusal, Registry, Session
from ..tools.experiment import register
from ..tools.proposals import _changed_files
from . import ACTOR, WorkerFailed, Workers

CHECKLIST = "tool:checklist"                  # who wrote a review no reviewer agent contributed to
NOT_REVIEWED = "not reviewed by an agent"     # ADR-046's mark, as the recorded review keeps it


@dataclass(frozen=True)
class Setup:
    db: Database
    home: Path                            # the evidence home
    project: str                          # project name
    project_id: str
    workspace: Path                       # the working copy the programmer writes in
    control: Path                         # where session files go, outside the working copy
    request: str                          # what the experiment is asked to do
    branch: str
    providers: list[StructuredProvider]   # for the planner, and for the reviewer by default
    run_ref: str
    reviewer_providers: list[StructuredProvider] | None = None
    inputs: agentrun.Inputs | None = None      # the cell: protocol, series, split, seeds
    runner: agentrun.Runner | None = None      # how a job is run (the container, in real use)
    executor_name: str = "local-docker"
    reference_project: str | None = None       # the project the result is set beside
    session: Callable = roles.run_session # replaced by a stand-in in tests
    registry: Registry = field(default_factory=register)


def _call_tool(setup: Setup, role: str, session_id: str, name: str, arguments: dict) -> dict:
    session = Session(db=setup.db, home=Path(setup.home), project_id=setup.project_id, role=role,
                      session_id=session_id, run_ref=setup.run_ref,
                      workspace=Path(setup.workspace))
    answer = setup.registry.call(session, name, arguments, f"flow:{new_id('tcl')}")
    if answer["status"] == "refused":
        raise WorkerFailed(f"{name} refused: {answer['summary']} ({answer['refusal']['cause']})")
    return answer


def _specification(setup: Setup, plan_id: str) -> dict:
    """The specification of an approved plan, read from its stored file after a hash check."""
    plan = approvals.get(setup.db, plan_id)
    artifact = setup.db.one("SELECT uri, sha256 FROM artifact WHERE id = ? AND project_id = ?",
                            (plan["subject_id"], setup.project_id))
    path = Path(setup.home) / artifact["uri"] if artifact else None
    if path is None or not path.is_file() or sha256_file(path) != artifact["sha256"]:
        raise WorkerFailed("the specification of the plan is missing or was changed")
    return json.loads(path.read_text(encoding="utf-8"))


def _protocol_text(setup: Setup) -> str:
    """The registered protocol in full, as the planner is given it."""
    row = protocol_mod.of_experiment(setup.db, setup.project_id)
    if row is None:
        raise WorkerFailed("the project has no registered protocol")
    return json.dumps({"protocol_sha256": row["sha256"], "signed": bool(row["signed"]),
                       "protocol": row["body"]}, indent=2, sort_keys=True)


def _plan(setup: Setup, position: Position) -> None:
    context = memory.agent_context(setup.db, setup.project_id, PLANNER)
    if context["lessons_dropped_for_budget"]:
        audit.append(setup.db, actor=ACTOR, action="flow:lessons-dropped", subject_type="project",
                     subject_id=setup.project_id, project_id=setup.project_id,
                     details={"dropped": context["lessons_dropped_for_budget"],
                              "token_limit": context["token_limit"]})
    inputs = {"request": setup.request.strip(), "protocol": _protocol_text(setup),
              "memory": {part["kind"] + str(number): part["text"]
                         for number, part in enumerate(context["parts"])}}
    previous = position.ids.get("plan")
    if previous:
        reason = (approvals.get(setup.db, previous).get("state_reason") or "").strip()
        if reason:
            inputs["owner_note"] = reason
    ctx = RunContext(db=setup.db, run_id=setup.run_ref, project_id=setup.project_id, agent=PLANNER)
    try:
        generation, _ = roles.run_structured(ctx, setup.providers, roles.load("planner"), inputs)
    except (ProviderError, roles.ContractViolation) as error:
        raise WorkerFailed(f"the planner did not produce a plan: {without_the_model_s_words(error)}") from error
    _call_tool(setup, PLANNER, f"flow-{setup.run_ref}", "plan_propose", {"spec": generation.data})


def _program(setup: Setup, position: Position) -> None:
    plan_id = position.ids["plan"]
    inputs = {"branch": setup.branch,
              "specification": json.dumps(_specification(setup, plan_id), indent=2,
                                          sort_keys=True)}
    rounds = flow.rounds_of_code(setup.db, setup.project_id, plan_id)
    if "execution" in position.ids:
        # The model failed when it was run: what the job said is the finding.
        failed = approvals.get(setup.db, position.ids["execution"])
        said = (failed.get("state_reason") or "")[len(flow.MODEL_FAILED):].strip()
        inputs["findings"] = json.dumps([{
            "rule": "RUN", "severity": "critical", "line": 0,
            "message": f"The model failed when the harness ran it: {said}",
            "failure_scenario": "run by the harness on the data of the cell, the model stops before it "
                                "returns predictions: there is no result to report"}], indent=2)
    elif "code" in position.ids:
        code = approvals.get(setup.db, position.ids["code"])
        review = flow.latest_review(setup.db, setup.project_id, setup.home, code["bundle"]["code"])
        findings = []
        if review and review["verdict"] != "pass":
            findings.extend(review["report"]["findings"])
        if code["state"] == "rejected" and code.get("state_reason"):
            # The owner may reject before or after a review passed: his reason is handed as
            # one more finding. A cancelled request's reason is written by code and is not his.
            findings.append({
                "rule": "OWNER", "severity": "critical", "line": 0,
                "message": f"The owner rejected this code at gate 2: {code['state_reason']}",
                "failure_scenario": "the owner read this code at gate 2 and did not approve it"})
        if findings:
            inputs["findings"] = json.dumps(findings, indent=2)
    try:
        result = setup.session(
            setup.db, roles.load("programmer"), inputs, home=setup.home, project=setup.project,
            workspace=setup.workspace, control=setup.control, cycle=f"plan:{plan_id}",
            attempt_no=rounds + 1, run_ref=setup.run_ref)
    except roles.ContractViolation as error:
        raise WorkerFailed(f"the programmer could not be started: {error}") from error
    if result.status != "ok":
        refusal = _refusal_of(setup, result)
        if refusal is not None:
            raise refusal          # a stop a limit decided, not a failure (orchestration.advance)
        raise WorkerFailed(f"the programmer's session ended as '{result.status}'{_how(result)}")
    answer = _call_tool(setup, PROGRAMMER, result.session_id, "code_propose",
                        {"branch": setup.branch, "plan_approval_id": plan_id})
    _close_superseded(setup, plan_id, answer["ids"]["approval"][0])


def _how(result) -> str:
    """How the supervisor saw a started session end, for the step's note.

    The status of the task row does not always say it: a session ended at its limit of tool
    calls is an 'error', like one whose harness crashed. The supervisor's status and detail
    are written by code (a count, a time, an exit code), never taken from what the session
    printed. A session that was never started has none, or one that names the program's
    path on this machine: that detail stays on the task row and is not repeated here, since
    the note is also what the conductor is told.
    """
    outcome = getattr(result, "outcome", None)
    if outcome is None or outcome.status == "completed":
        return ""
    if not outcome.detail or outcome.status == "not_started":
        return f" ({outcome.status})"
    return f" ({outcome.status}: {outcome.detail})"


def _refusal_of(setup: Setup, result) -> callguard.CallLimitReached | None:
    """The call guard's refusal, when that is why the session never started.

    The session runner does not raise it: it writes the session's task row as 'blocked',
    with the refusal's text, and returns. The refusal is read back from that row. A session
    'blocked' for another reason (a harness too old, settings that could not be written)
    is a failure of the step, not a limit.
    """
    task_id = getattr(result, "task_id", None)
    if result.status != "blocked" or not task_id:
        return None
    row = setup.db.one("SELECT error FROM task WHERE id = ? AND project_id = ?",
                       (task_id, setup.project_id))
    return callguard.recorded_refusal(row["error"] if row else None)


def _close_superseded(setup: Setup, plan_id: str, proposed: str) -> None:
    """Cancel the earlier gate-2 requests of the plan that still wait, once a newer one exists.

    Only the newest round is the code the flow goes on with (flow.position reads the latest
    proposal); an older one left waiting could still be approved from the inbox. Done by
    code, as the flow: an agent cannot move a request, and the tool `code_propose` runs
    for one. When the tool returned an older request (the same code proposed again), the
    newest is not known to be the one to keep, and nothing is closed.
    """
    source = f"plan:{plan_id}"
    newest = flow.latest_request(setup.db, setup.project_id, 2, source)
    if newest is None or newest["id"] != proposed:
        return
    for row in setup.db.query("SELECT id FROM approval WHERE project_id = ? AND gate = 2 "
                              "AND source = ? AND state = 'waiting' AND id != ?",
                              (setup.project_id, source, proposed)):
        approvals.transition(setup.db, row["id"], "cancelled",
                             Provenance(ACTOR, source, run_ref=setup.run_ref),
                             reason=f"superseded by {proposed}, a newer code proposal for {source}")


def _files_to_review(workspace: Path) -> list[str]:
    """Every file the job will run, and every other Python file git reports as changed.

    The files the job runs are the ones the job is built from (`agentrun.job_files`: the
    Python files directly in the model folder, no link), whether committed or not: a file kept
    with a commit between proposal and review is still under review. Relative, forward slashes.
    """
    changed = {name for name in _changed_files(workspace) if name.endswith(".py")}
    run = {f"{agentrun.MODEL_DIR}/{path.name}" for path in agentrun.job_files(workspace)}
    return sorted(changed | run)


def _run_by_the_job(name: str) -> bool:
    """Whether the job runs the file: a Python file directly in the model's folder."""
    return name.rpartition("/")[0] == agentrun.MODEL_DIR


def _window(setup: Setup, name: str) -> dict:
    """The window the checklist compares a file's constants with (TS006): the cell's.

    The plan's specification has no window, so without a cell the checklist has none either.
    A file the job runs is built for the cell's whole window, lookback and horizon: the
    harness hands `make_model` the lookback and gives the model windows of that length, so
    one built for a longer window fails when it is run, after the owner approved the
    execution. The checklist says so at the review instead. It is told that the harness
    runs the file (`_review`), and then reads `window_size` as a kernel and not as a
    lookback: DLinear's moving average of 25 steps is often named so, and a correct model
    is not sent back.

    Any other changed file is read as a script, where that name is the lookback: it gets
    the horizon only, since no job runs it with the cell's windows.
    """
    if setup.inputs is None:
        return {}
    if _run_by_the_job(name):
        return {"lookback": setup.inputs.lookback, "horizon": setup.inputs.horizon}
    return {"horizon": setup.inputs.horizon}


def _review(setup: Setup, position: Position) -> None:
    code = approvals.get(setup.db, position.ids["code"])
    code_sha = code["bundle"]["code"]
    if working_copy_sha256(setup.workspace) != code_sha:
        raise WorkerFailed("the working copy is not the code that was proposed")
    specification = _specification(setup, position.ids["plan"])
    try:
        names = _files_to_review(Path(setup.workspace))
    except Refusal as refusal:
        raise WorkerFailed(refusal.summary) from refusal
    if not names:
        # A review of nothing would be recorded as a pass: the step stops instead.
        raise WorkerFailed("there is no file to review: git reports no changed Python file "
                           f"and {agentrun.MODEL_DIR} has none (was the work committed?)")
    ctx = RunContext(db=setup.db, run_id=setup.run_ref, project_id=setup.project_id,
                     agent=REVIEWER)
    findings, sources, hits, not_reviewed = [], set(), [], {}
    for name in names:
        text = (Path(setup.workspace) / name).read_text(encoding="utf-8", errors="replace")
        try:
            # A file of the model's folder is run by the harness, with or without a
            # `make_model` of its own; of any other the checklist judges by itself.
            found = reviewer.review(specification, text, task=_window(setup, name), ctx=ctx,
                                    providers=setup.reviewer_providers or setup.providers,
                                    model_file=True if _run_by_the_job(name) else None)
        except roles.ContractViolation as error:
            raise WorkerFailed(f"{name} could not be given to the reviewer: {error}") from error
        # A refusal by a limit is not caught here: nothing is recorded, and the step says
        # the limit stopped it (orchestration.advance).
        if found["model_error"]:
            not_reviewed[name] = f"the reviewer agent did not answer: {found['model_error']}"[:300]
        elif not any(source.startswith("model:") for source in found["sources"]):
            not_reviewed[name] = "no reviewer agent was given"
        findings += [{"file": name, **item} for item in found["report"]["findings"]]
        sources.update(found["sources"])
        hits += [{"file": name, **hit} for hit in found["injection_hits"]]
    failed = checklist.fails(item["severity"] for item in findings)
    report = {"verdict": "fail" if failed else "pass", "findings": findings,
              "files": names, "sources": sorted(sources), "injection_hits": hits}
    if not_reviewed and not failed:
        # ADR-046: the checklist alone once missed two critical leaks, so its pass is not
        # recorded as a review: nothing may tell the owner that the code was reviewed. The
        # step stops with the mark, and the reviewer agent is asked again on the next run.
        files = list(not_reviewed)                     # in the sorted order of the review
        raise WorkerFailed(
            f"{', '.join(files)} {NOT_REVIEWED} (ADR-046): no critical or major defect was found, "
            "and a pass without the reviewer agent is not recorded; the agent is asked "
            f"again on the next run. {files[0]}: {not_reviewed[files[0]]}")
    if not_reviewed:
        # A failing checklist is a failing review whoever else looked: recorded with the
        # mark, and the code goes back to the programmer with the findings.
        report["not_reviewed_by_agent"] = not_reviewed
    # A report no reviewer agent contributed to is the checklist's: it is recorded in the name of
    # the tool, so that nothing counts it as an agent's act.
    by_agent = any(source.startswith("model:") for source in sources)
    flow.record_review(setup.db, setup.project_id, setup.home, code_sha, report,
                       Provenance(REVIEWER if by_agent else CHECKLIST, f"code:{code_sha}", run_ref=setup.run_ref))


def _request_execution(setup: Setup, position: Position) -> None:
    code = approvals.get(setup.db, position.ids["code"])
    approvals.request(
        setup.db, project_id=setup.project_id, gate=3, action="execute",
        subject_type=code["subject_type"], subject_id=code["subject_id"], bundle=code["bundle"],
        max_budget_usd=code["max_budget_usd"], protocol_sha256=code["protocol_sha256"],
        prov=Provenance(ACTOR, f"code:{code['id']}", run_ref=setup.run_ref))


def _execute(setup: Setup, position: Position) -> None:
    if setup.inputs is None or setup.runner is None:
        raise WorkerFailed("the flow was started without the cell or without a way to run it")
    try:
        agentrun.execute(setup.db, setup.home, setup.project_id, position.ids["execution"],
                         setup.workspace, setup.inputs, setup.runner,
                         executor_name=setup.executor_name)
    except agentrun.ModelFailed:
        # Recorded on the execution, which is now failed: the position sends the code back
        # to the programmer. Not a stall of the flow.
        return
    except (agentrun.AgentRunError, approvals.ApprovalError) as error:
        raise WorkerFailed(f"the execution did not complete: {error}") from error


def _conclude(setup: Setup, position: Position) -> None:
    if setup.inputs is None:
        raise WorkerFailed("the flow was started without the cell")
    try:
        agentrun.conclude(setup.db, setup.home, setup.project_id, position.ids["execution"],
                          setup.inputs, reference_project=setup.reference_project)
    except (agentrun.AgentRunError, ValueError) as error:
        raise WorkerFailed(f"no conclusion was proposed: {error}") from error


def build(setup: Setup) -> Workers:
    def bound(function):
        return lambda position: function(setup, position)

    return Workers(plan=bound(_plan), program=bound(_program), review=bound(_review),
                   request_execution=bound(_request_execution),
                   execute=bound(_execute), conclude=bound(_conclude))
