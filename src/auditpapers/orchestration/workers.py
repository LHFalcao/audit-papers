"""The real workers of the flow: what each step does, with the project's own pieces.

    build(setup) -> Workers

  plan               the planner's contract, one recorded call; the answer is registered
                     through the tool `plan_propose`, which checks it and asks for gate 1
  program            the programmer's contract, one recorded session in the working copy;
                     then the tool `code_propose` checks the code and asks for gate 2
  review             the reviewer's contract on each changed file, merged with the
                     deterministic checklist; the report is stored for that exact code
  request_execution  code asks for gate 3 on the approved code
  execute            the approved code runs in the job harness and is recorded as
                     evidence (agentrun.execute); a failure ends the execution as failed
  conclude           claims for the completed execution, challenged by the deterministic
                     devil's advocate, and gate 4 is asked (agentrun.conclude)

The last two need to know the cell (`Setup.inputs`) and how to run a job
(`Setup.runner`); without them they fail and say so.

What a worker hands to a role is built here from records, never from another role's
words: the reviewer gets the specification and the files, and its contract has no input
for anything else. The programmer gets the reviewer's findings as recorded.

A proposal goes through the same tool an agent session would call (the registry), so it
is checked by the same code and leaves the same `tool_call` record.

STATUS: tested with scripted providers and a stand-in for the session. No real model has
run through a worker.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .. import agentrun, approvals, flow, memory, roles
from ..agents import reviewer
from ..db import Database
from ..flow import PLANNER, PROGRAMMER, REVIEWER, Position
from ..hashing import sha256_file, sha256_tree
from ..ids import new_id
from ..provenance import Provenance
from ..providers.base import ProviderError, RunContext, StructuredProvider
from ..tools import Refusal, Registry, Session
from ..tools.experiment import register
from ..tools.proposals import _changed_files
from . import ACTOR, WorkerFailed, Workers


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
    row = setup.db.one("SELECT sha256, signed, body_json FROM protocol WHERE project_id = ? "
                       "ORDER BY created_at DESC, id DESC LIMIT 1", (setup.project_id,))
    if row is None:
        raise WorkerFailed("the project has no registered protocol")
    return json.dumps({"protocol_sha256": row["sha256"], "signed": bool(row["signed"]),
                       "protocol": json.loads(row["body_json"])}, indent=2, sort_keys=True)


def _plan(setup: Setup, position: Position) -> None:
    context = memory.agent_context(setup.db, setup.project_id, PLANNER)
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
        raise WorkerFailed(f"the planner did not produce a plan: {error}") from error
    _call_tool(setup, PLANNER, f"flow-{setup.run_ref}", "plan_propose", {"spec": generation.data})


def _program(setup: Setup, position: Position) -> None:
    plan_id = position.ids["plan"]
    inputs = {"branch": setup.branch,
              "specification": json.dumps(_specification(setup, plan_id), indent=2,
                                          sort_keys=True)}
    rounds = setup.db.one("SELECT COUNT(*) AS n FROM approval WHERE project_id = ? AND gate = 2 "
                          "AND source = ?", (setup.project_id, f"plan:{plan_id}"))["n"]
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
        if review and review["verdict"] != "pass":
            inputs["findings"] = json.dumps(review["report"]["findings"], indent=2)
    try:
        result = setup.session(
            setup.db, roles.load("programmer"), inputs, home=setup.home, project=setup.project,
            workspace=setup.workspace, control=setup.control, cycle=f"plan:{plan_id}",
            attempt_no=rounds + 1, run_ref=setup.run_ref)
    except roles.ContractViolation as error:
        raise WorkerFailed(f"the programmer could not be started: {error}") from error
    if result.status != "ok":
        raise WorkerFailed(f"the programmer's session ended as '{result.status}'")
    _call_tool(setup, PROGRAMMER, result.session_id, "code_propose",
               {"branch": setup.branch, "plan_approval_id": plan_id})


def _review(setup: Setup, position: Position) -> None:
    code = approvals.get(setup.db, position.ids["code"])
    code_sha = code["bundle"]["code"]
    if sha256_tree(setup.workspace, patterns=("**/*.py",)) != code_sha:
        raise WorkerFailed("the working copy is not the code that was proposed")
    specification = _specification(setup, position.ids["plan"])
    try:
        names = [name for name in _changed_files(Path(setup.workspace)) if name.endswith(".py")]
    except Refusal as refusal:
        raise WorkerFailed(refusal.summary) from refusal
    ctx = RunContext(db=setup.db, run_id=setup.run_ref, project_id=setup.project_id,
                     agent=REVIEWER)
    findings, sources = [], set()
    for name in names:
        text = (Path(setup.workspace) / name).read_text(encoding="utf-8", errors="replace")
        try:
            found = reviewer.review(specification, text, ctx=ctx,
                                    providers=setup.reviewer_providers or setup.providers)
        except roles.ContractViolation as error:
            raise WorkerFailed(f"{name} could not be given to the reviewer: {error}") from error
        if found["model_error"]:
            # The checklist alone is not the reviewer's review: nothing is recorded.
            raise WorkerFailed(f"the reviewer did not answer for {name}: {found['model_error']}")
        findings += [{"file": name, **item} for item in found["report"]["findings"]]
        sources.update(found["sources"])
    failed = any(item["severity"] in ("critical", "major") for item in findings)
    report = {"verdict": "fail" if failed else "pass", "findings": findings,
              "files": names, "sources": sorted(sources)}
    flow.record_review(setup.db, setup.project_id, setup.home, code_sha, report,
                       Provenance(REVIEWER, f"code:{code_sha}", run_ref=setup.run_ref))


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
