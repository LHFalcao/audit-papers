"""Where an experiment stands, read from the database and from nothing else.

    position(db, project_id, home) -> Position

One function answers three questions for the experimental phases (plan, code, review,
execution, conclusions): which phase the project is in, who the next move belongs to,
and what is blocked. It reads approvals and review records; it keeps no state of its own
and takes nothing from a conversation or a checkpoint. So:

  - a session that starts cold can say where things are from one call;
  - the orchestration graph asks this function where to go, so its edges cannot disagree
    with the record: a gate is passed when the approval row says so, whatever a
    conductor or a resumed graph believes;
  - losing every checkpoint loses no position.

How the steps are tied together. A code proposal (gate 2) names its plan in its
provenance (`plan:<approval id>`), an execution request (gate 3) names its code proposal
(`code:<approval id>`), and a review is an artifact whose provenance names the code hash
it read (`code:<sha256>`). A review is read from its file after checking the file's hash.

The position gives the owner the move on a code proposal only once a review of that exact
code has passed: until then the move is the reviewer's, or the programmer's again when the
review failed. The request is in the inbox from the moment it is made, marked as not reviewed,
and an approval given before the review is not refused.
A model that fails when it is run (its own error, a broken interface) also goes back to
the programmer, with the failure as the finding; an execution that could not run for
another reason stays with the owner. The number of code proposals for one plan is the
number of rounds; at the cap the position is blocked and belongs to the owner.

The flow is done when the owner has decided its conclusions at gate 4, approved or rejected.
It stays done when the approved conclusions change afterwards (a correction, another reading of
the judge): no code cancels that approval, and the position says what changed since the request.
A request on them that was cancelled decided nothing (a correction made one of its claims
stale, an approval was refused because the conclusions had changed, or a newer request
replaced it): the newest request on the same experiment is then the one that counts, whoever
made it, and when that one was cancelled too the conclusions are proposed again. Only the
claims that still stand are proposed: nothing in this flow writes a claim on a corrected value
(`agentrun.conclude` writes claims once). So the position counts the experiment's stale claims
and says that they are left out, also while the new request waits; and when no claim stands,
nothing can be proposed and the position is blocked for the owner.

The flow is the agents' flow. Its plan is a request at gate 1 that is not the outline of a
manuscript: the outline is approved at gate 1 too (ADR-060), and it is the owner's writing,
not a plan, so it neither opens nor reopens the flow. A study's project (the owner's
signature of a study protocol, a recorded study protocol, or runs that answer the keys of
its plan or name the study in their configuration) with no plan of the agents is in phase
`study`: blocked, the owner's, with no worker to call. A signature recorded only in a lock
file, with no decision in the database, is not seen.

STATUS: tested against a database with scripted records, studies and manuscript outlines
included; the orchestration graph reads its positions here. `measures` reads its results
through `results.final_metrics`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from . import approvals, conclusions, store
from . import protocol as protocol_mod
from . import results as results_mod
from .db import Database
from .hashing import sha256_file, sha256_json
from .provenance import PLANNER, PROGRAMMER, REVIEWER, Provenance
from .session import records as session_records
from .signing import RATIONALE

MAX_ROUNDS = 3
PLAN_ACTION = "approve_plan"     # the action of a request on a plan of the agents, at gate 1
# How much of the reason of a cancelled gate 4 request the position shows: the longest refusal
# `approvals.decide` records for changed conclusions names two parts and has 119 characters.
_CANCELLED_CHARS = 200
MODEL_FAILED = "ModelFailed:"       # how agentrun.execute starts the reason of such a failure
OWNER, CODE, RUN = "human:owner", "code", "run"
AGENT_SOURCE = "model:"             # how a source of a review that is a reviewer agent starts
STUDY = "study"                     # the phase of a study's project, which this flow does not run
STUDY_SIGNED = RATIONALE["study_protocol"]   # the rationale of the decision `study sign` records
PASSED = ("approved", "executing", "completed")   # a request whose gate the owner passed
_CLOSED = ("rejected", "cancelled", "failed")


@dataclass(frozen=True)
class Position:
    """One answer of ``position``: the phase, whose move it is, and what is blocked.

    ``ids`` holds the id of the newest record of each step that has one: ``plan``, ``code``,
    ``review``, ``execution``, ``conclusions``. A key is there only once that step has a record, and
    other modules read its presence:

      - ``review`` is there only while the newest code request waits and has been reviewed; phase
        ``code`` with ``review`` present and the programmer to move means the review failed
        (`conductor.needs_choice`).
      - ``execution`` is there from the moment an execution was asked for. With the programmer to
        move it means the model failed when run (`workers._program`); with code to move in phase
        ``execution`` it means approved and not started, and absent it means not yet asked for
        (`orchestration.worker_for`).
      - ``conclusions`` may name a request other than the one made for this execution: when that one
        was cancelled, the newest request on the same experiment replaces it.
    """

    phase: str                 # plan | code | review | execution | conclusions | done | study
    next: str                  # whose move it is: an agent role, human:owner, code, run
    what: str                  # one sentence, for a person or a cold session
    ids: dict = field(default_factory=dict)
    blocked: str | None = None # why nothing can move without the owner, when that is so

    def to_dict(self) -> dict:
        return {"phase": self.phase, "next": self.next, "what": self.what, "ids": self.ids,
                "blocked": self.blocked}


def latest_request(db: Database, project_id: str, gate: int, source: str | None = None) -> dict | None:
    """The newest request of the project at ``gate`` (and of that ``source``, when given), or None."""
    sql = "SELECT * FROM approval WHERE project_id = ? AND gate = ?"
    params: list = [project_id, gate]
    if source is not None:
        sql += " AND source = ?"
        params.append(source)
    return db.one(sql + " ORDER BY created_at DESC, id DESC LIMIT 1", params)


def rounds_of_code(db: Database, project_id: str, plan_id: str) -> int:
    """How many code proposals the plan has had: its gate-2 requests, whatever their state.

    A code proposal names its plan in its source (`plan:<approval id>`). The position compares
    this number with the cap, and the programmer's session is numbered after it.
    """
    return db.one("SELECT COUNT(*) AS n FROM approval WHERE project_id = ? AND gate = 2 "
                  "AND source = ?", (project_id, f"plan:{plan_id}"))["n"]


def _plan(db: Database, project_id: str) -> dict | None:
    """The newest plan of the agents: the newest request at gate 1 whose action is ``PLAN_ACTION``.

    Gate 1 has other subjects (the outline of a manuscript, an idea of an article). A plan is
    read by what it is and not by what it is not, so a new kind of request at this gate is not
    taken for one: it moves no flow and its reason reaches no agent.
    """
    return db.one("SELECT * FROM approval WHERE project_id = ? AND gate = 1 AND action = ? "
                  "ORDER BY created_at DESC, id DESC LIMIT 1", (project_id, PLAN_ACTION))


def record_review(db: Database, project_id: str, home: Path, code_sha256: str, report: dict,
                  prov: Provenance) -> str:
    """Store a review report of one exact code hash. Returns the artifact id."""
    body = {"code_sha256": code_sha256, "report": report}
    name = f"{code_sha256[:16]}-{sha256_json(body)[:16]}.json"
    path = Path(home) / "reviews" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tied = Provenance(prov.actor, f"code:{code_sha256}", run_ref=prov.run_ref)
    return store.insert(db, "artifact", {
        "project_id": project_id, "run_id": None, "kind": "review",
        "uri": path.relative_to(home).as_posix(), "sha256": sha256_file(path), "format": "json",
        "bytes": path.stat().st_size}, tied)


def latest_review(db: Database, project_id: str, home: Path, code_sha256: str) -> dict | None:
    """The newest review of a code hash: its artifact id and verdict, or None.

    A review whose file is missing or does not match its recorded hash counts as no
    review: the code is reviewed again rather than passed on a record nobody can read.
    """
    row = db.one("SELECT id, uri, sha256 FROM artifact WHERE project_id = ? AND kind = 'review' "
                 "AND source = ? AND stale = 0 ORDER BY created_at DESC, id DESC LIMIT 1",
                 (project_id, f"code:{code_sha256}"))
    if row is None:
        return None
    path = Path(home) / row["uri"]
    if not path.is_file() or sha256_file(path) != row["sha256"]:
        return None
    body = json.loads(path.read_text(encoding="utf-8"))
    if body.get("code_sha256") != code_sha256:
        return None
    report = body.get("report") or {}
    return {"artifact_id": row["id"], "verdict": report.get("verdict"),
            "findings": len(report.get("findings") or []), "report": report}


def agent_among(sources) -> bool:
    """Whether a reviewer agent is among the sources of a review.

    The reviewer names each source of its findings; an agent's is "model:<provider>"
    (``agents.reviewer.review``), the checklist's is not.
    """
    return any(str(source).startswith(AGENT_SOURCE) for source in sources or ())


def reviewed_by_an_agent(review: dict | None) -> bool:
    """Whether a recorded review passed and a reviewer agent took part (ADR-046).

    ``review`` is what ``latest_review`` returns. A pass of the checklist alone, or one that
    carries the mark of a file no agent answered for, is not an agent's review.
    """
    if review is None:
        return False
    report = review["report"]
    return (report.get("verdict") == "pass" and not report.get("not_reviewed_by_agent")
            and agent_among(report.get("sources")))


def plan_at_gate(db: Database, row: dict, home: Path) -> dict | None:
    """The plan a request of gate 1 was made for, read from its file in the home.

    ``row`` is a row as ``approvals.get`` or ``approvals.pending`` returns it (it has ``bundle``).

    None: the request is not for a plan a planner stored (`plan_propose` stores one as an artifact
    of kind `spec`). Otherwise the artifact, where its file is, and either the plan (``spec``) or why
    it cannot be shown (``problem``): a file that is gone, that is not the one recorded, or that is
    not the plan the request was hashed for is not shown as if it were the plan.
    """
    if row["gate"] != 1 or row["subject_type"] != "artifact":
        return None
    artifact = db.one("SELECT id, uri, sha256 FROM artifact WHERE id = ? AND project_id = ? AND kind = 'spec'",
                      (row["subject_id"], row["project_id"]))
    if artifact is None:
        return None
    found = {"artifact_id": artifact["id"], "uri": artifact["uri"]}
    home = Path(home).resolve()
    path = (home / artifact["uri"]).resolve()
    if not path.is_relative_to(home) or not path.is_file():
        return {**found, "problem": "its file is not in this home"}
    if sha256_file(path) != artifact["sha256"]:
        return {**found, "problem": "its file does not match the hash recorded for it"}
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as error:
        return {**found, "problem": f"its file cannot be read ({type(error).__name__})"}
    if not isinstance(spec, dict) or sha256_json(spec) != row["bundle"].get("code"):
        return {**found, "problem": "its file is not the plan this request was made for"}
    return {**found, "spec": spec}


def is_study(db: Database, project_id: str) -> bool:
    """Whether the project is a study's: the owner's signature of a study protocol is recorded
    in it (`study sign`), a protocol it recorded states hypotheses (the study_protocol
    contract), one of its runs answers a key of a study's plan (ADR-054), or one names its
    study in its configuration (as `grid.study_of` reads it)."""
    if db.one("SELECT 1 AS yes FROM decision WHERE project_id = ? AND subject_type = 'protocol' "
              "AND rationale = ? LIMIT 1", (project_id, STUDY_SIGNED)):
        return True
    if db.one("SELECT 1 AS yes FROM run WHERE project_id = ? AND plan_key IS NOT NULL LIMIT 1", (project_id,)):
        return True
    for row in db.query("SELECT config_json FROM run WHERE project_id = ? AND config_json LIKE ?",
                        (project_id, '%"study"%')):
        try:
            config = json.loads(row["config_json"] or "{}")
        except ValueError:
            continue
        if isinstance(config, dict) and config.get("study"):
            return True
    for row in db.query("SELECT body_json FROM protocol WHERE project_id = ?", (project_id,)):
        body = protocol_mod.body_of(row)
        if body is not None and protocol_mod.kind_of(body) == "study":
            return True
    return False


def project_problem(db: Database, project: str, pilot_project: str, home: Path) -> str | None:
    """Why the agents' flow may not work in this project, or None (security-P4, ADR-027).

    The programmer's tools read the test metrics of the runs of the session's project, and its
    role contract says it loads no result of an earlier run. So the flow keeps to a project of
    its own: never the pilot's (named after its protocol, or after the article the protocol names:
    `store.project_name`), and never one that held runs before the flow asked for an execution at
    gate 3. Runs after that request may be the flow's own.

    The second test reads `position`: its ids hold ``execution`` once the flow asked for an
    execution at gate 3, and the flow writes a run only after that request was approved. So
    runs in a project whose position has no ``execution`` were made by something else.
    """
    if project == pilot_project:
        return (f"'{project}' is the pilot's project of this protocol: the agents' flow "
                "runs in a project of its own (ADR-027); name another project")
    row = db.one("SELECT id FROM project WHERE name = ?", (project,))
    if row is None:
        return None
    runs = db.one("SELECT COUNT(*) AS n FROM run WHERE project_id = ?", (row["id"],))["n"]
    if runs and "execution" not in position(db, row["id"], home).ids:
        return (f"project '{project}' already holds {runs} run(s) that the flow did not make: the programmer "
                "would be served their test metrics; name a new project")
    return None


def position(db: Database, project_id: str, home: Path) -> Position:
    """Where the project's experiment stands and whose move it is."""
    plan = _plan(db, project_id)
    if plan is None:
        if is_study(db, project_id):
            # A study is not an agents' experiment: no planner is called for it.
            return Position(STUDY, OWNER,
                            "This is the project of a study: its runs follow its signed protocol, not the "
                            "agents' flow. `auditpapers study status <folder>` says where it stands.",
                            blocked="the agents' flow does not run a study: `study run`, `study conclude` "
                                    "and `study submit` are the owner's commands")
        return Position("plan", PLANNER, "No plan has been proposed yet.")
    ids = {"plan": plan["id"]}
    if plan["state"] == "waiting":
        return Position("plan", OWNER, "A plan waits for the owner at gate 1.", ids)
    if plan["state"] in _CLOSED:
        return Position("plan", PLANNER, f"The last plan was {plan['state']}"
                        f"{_why(plan)}; a new plan is needed.", ids)

    source = f"plan:{plan['id']}"
    rounds = rounds_of_code(db, project_id, plan["id"])
    code = latest_request(db, project_id, 2, source)
    if code is None:
        return Position("code", PROGRAMMER, "The plan is approved; no code has been proposed.",
                        ids)
    ids["code"] = code["id"]
    code_sha = json.loads(code["bundle_json"])["code"]
    if code["state"] == "waiting":
        review = latest_review(db, project_id, home, code_sha)
        if review is None:
            return Position("review", REVIEWER,
                            f"Code proposal {rounds} of {MAX_ROUNDS} has not been reviewed.", ids)
        ids["review"] = review["artifact_id"]
        if review["verdict"] == "pass":
            return Position("code", OWNER,
                            "Reviewed code waits for the owner at gate 2.", ids)
        if rounds >= MAX_ROUNDS:
            return Position("review", OWNER,
                            f"The review failed {review['findings']} finding(s) on round "
                            f"{rounds}.", ids,
                            blocked=f"the cap of {MAX_ROUNDS} rounds of write and review was "
                                    f"reached without a passing review")
        return Position("code", PROGRAMMER,
                        f"The review of round {rounds} found {review['findings']} defect(s); "
                        f"the programmer fixes them.", ids)
    if code["state"] in _CLOSED:
        if rounds >= MAX_ROUNDS:
            return Position("code", OWNER, f"The last code proposal was {code['state']}.", ids,
                            blocked=f"the cap of {MAX_ROUNDS} code proposals for this plan "
                                    f"was reached")
        return Position("code", PROGRAMMER,
                        f"The last code proposal was {code['state']}{_why(code)}.", ids)

    run = latest_request(db, project_id, 3, f"code:{code['id']}")
    if run is None:
        return Position("execution", CODE,
                        "The code is approved; the execution has not been asked for.", ids)
    ids["execution"] = run["id"]
    if run["state"] == "waiting":
        return Position("execution", OWNER, "An execution waits for the owner at gate 3.", ids)
    if run["state"] == "approved":
        return Position("execution", CODE, "The execution is approved and has not started.", ids)
    if run["state"] == "executing":
        return Position("execution", RUN, "The execution is running.", ids)
    if run["state"] in _CLOSED:
        reason = (run.get("state_reason") or "")
        if run["state"] == "failed" and reason.startswith(MODEL_FAILED):
            # The model itself failed in the job: a defect of the code, back to its author.
            # New code is a new proposal, so it is reviewed and gated again.
            if rounds >= MAX_ROUNDS:
                return Position("execution", OWNER,
                                f"The model failed in the job on round {rounds}.", ids,
                                blocked=f"the cap of {MAX_ROUNDS} code proposals for this plan "
                                        f"was reached and the model still fails when run")
            return Position("code", PROGRAMMER,
                            f"The model of round {rounds} failed when run; the programmer "
                            f"fixes it.", ids)
        return Position("execution", OWNER, f"The execution was {run['state']}{_why(run)}.", ids,
                        blocked="an execution that ended without completing is the owner's "
                                "to look at before anything is run again")

    conclusion = latest_request(db, project_id, 4, f"execution:{run['id']}")
    if conclusion is None:
        return Position("conclusions", CODE,
                        "The execution is complete; its conclusions have not been proposed.", ids)
    if conclusion["state"] == "cancelled":
        # A cancelled request approved nothing. The newest request on the same experiment speaks
        # for its conclusions, whoever made it: the command line asks with another source.
        conclusion = approvals.latest_conclusions(db, project_id, conclusion["subject_id"]) or conclusion
    ids["conclusions"] = conclusion["id"]
    standing, stale = _claims(db, project_id, conclusion)
    if conclusion["state"] == "waiting":
        left_out = f" {stale} stale claim(s) of the experiment are not among them." if stale else ""
        return Position("conclusions", OWNER, f"Conclusions wait for the owner at gate 4.{left_out}", ids)
    if conclusion["state"] == "cancelled":
        # The reason says which parts of the conclusions changed (`approvals.decide` names up to two)
        # and ends in what to do: it is given room to be read whole.
        cancelled = f"The conclusions were cancelled{_why(conclusion, _CANCELLED_CHARS)}"
        if stale and not standing:
            return Position("conclusions", OWNER, f"{cancelled}; no claim of the experiment stands.", ids,
                            blocked=f"the {stale} claim(s) of the experiment are all stale and the flow writes no "
                                    f"claim on a corrected value: nothing can be sent to gate 4 as things are")
        if stale:
            return Position("conclusions", CODE,
                            f"{cancelled}; the {standing} claim(s) that still stand are proposed again, "
                            f"the {stale} stale claim(s) are not.", ids)
        return Position("conclusions", CODE, f"{cancelled}; they are proposed again.", ids)
    return Position("done", OWNER, f"The conclusions were {conclusion['state']}.{_changed_since(db, conclusion, stale)}",
                    ids)


def _changed_since(db: Database, conclusion: dict, stale: int) -> str:
    """What is no longer as the owner approved it at gate 4, as a sentence; empty when nothing changed.

    Nothing cancels an approval of conclusions (a correction cancels the requests that wait), so
    the flow stays done; but 'done' does not hide that what was approved changed afterwards.
    `conclusions.shown` is the reader of the request's hashes here too.
    """
    if (conclusion["state"], conclusion["action"], conclusion["subject_type"]) != (
            "approved", *approvals.CONCLUSIONS[1:]):
        return ""
    changed = conclusions.shown(db, approvals.get(db, conclusion["id"]))["changed"]
    if not changed:
        return ""
    now_stale = f" {stale} claim(s) of the experiment are stale." if stale else ""
    return (f" Since the request, {' and '.join(changed)} changed: what was approved is no longer what the "
            f"database holds.{now_stale}")


def _claims(db: Database, project_id: str, conclusion: dict) -> tuple[int, int]:
    """How many claims of the experiment of a gate 4 request stand, and how many are stale."""
    if conclusion["subject_type"] != "experiment":
        return 0, 0
    stale = db.one("SELECT COUNT(*) AS n FROM claim WHERE project_id = ? AND experiment_id = ? AND stale <> 0",
                   (project_id, conclusion["subject_id"]))["n"]
    standing = db.one("SELECT COUNT(*) AS n FROM claim WHERE project_id = ? AND experiment_id = ? AND stale = 0",
                      (project_id, conclusion["subject_id"]))["n"]
    return standing, stale


def _why(approval: dict, chars: int = 120) -> str:
    reason = (approval.get("state_reason") or "").strip()
    return f" ({reason[:chars]})" if reason else ""


def measures(db: Database, project_id: str, home: Path, reference: str | None = None) -> dict:
    """What a cycle cost and gave, counted from the records: nothing here is estimated.

    Agent calls and tokens per role (the tokens are read where `callguard.counts` reads them:
    the ledger, which has one entry per attempt of a structured call, answered or refused, plus
    the task rows without a call id, which are sessions), tool calls allowed and blocked (a call the harness refused
    after the hook allowed it is a blocked one, under `harness:permission`), the gates with who
    asked and how long the owner's review took as recorded, the rounds of write and
    review, and the mean of each metric per model (beside a reference project's, when one
    is named). The results are those of `results.final_metrics` on real data: the current
    value of each completed final run, counted by run, so a corrected value and the test
    metric of a tuning run are not averaged in. A value the records do not hold is reported
    as absent, never as zero.
    """
    # A task row with a call id carries the tokens of the attempt that answered only, and none
    # when no attempt did: of the task rows, only the sessions (no call id) are summed here.
    calls = db.query(
        "SELECT role, COUNT(*) AS calls, SUM(CASE WHEN mode = 'fresh' THEN 1 ELSE 0 END) AS fresh, "
        "SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok, "
        "SUM(CASE WHEN call_id IS NULL THEN tokens_in ELSE 0 END) AS tokens_in, "
        "SUM(CASE WHEN call_id IS NULL THEN tokens_out ELSE 0 END) AS tokens_out, "
        "SUM(duration_ms) AS duration_ms FROM task WHERE project_id = ? GROUP BY role "
        "ORDER BY role", (project_id,))
    # The ledger also holds entries of agents that are no role of a call (the executor's):
    # they are read by role, and add no row.
    attempts = {row["agent"]: row for row in db.query(
        "SELECT agent, SUM(tokens_in) AS tokens_in, SUM(tokens_out) AS tokens_out FROM cost_entry "
        "WHERE project_id = ? GROUP BY agent", (project_id,))}
    for row in calls:
        sent = attempts.get(row["role"])
        if sent:
            row["tokens_in"] += sent["tokens_in"]
            row["tokens_out"] += sent["tokens_out"]
    # A call the hook allowed and the harness then refused did not run: it is counted as blocked,
    # as the session's runner and its judges count it (session.records).
    decided: dict[tuple[str, str], int] = {}
    for row in session_records.decisions(db.query(
            "SELECT session_id, call_ref, phase, decision, rule FROM tool_call WHERE project_id = ? "
            "ORDER BY id", (project_id,))):
        key = (row["decision"], row["rule"] or "")
        decided[key] = decided.get(key, 0) + 1
    tools = [{"decision": decision, "rule": rule, "n": n} for (decision, rule), n in sorted(decided.items())]
    gates = db.query(
        "SELECT id, gate, state, requested_by, decided_by, review_seconds FROM approval "
        "WHERE project_id = ? ORDER BY created_at, id", (project_id,))
    plan = _plan(db, project_id)
    rounds = rounds_of_code(db, project_id, plan["id"]) if plan else 0

    def results(project: str | None) -> list[dict]:
        return results_mod.summary(results_mod.final_metrics(db, project, real_only=True)) if project else []

    named = db.one("SELECT id FROM project WHERE name = ?", (reference,)) if reference else None
    # A decision that was not timed has no time (NULL) and is left out. A time of zero is left
    # out too: a release before the untimed decision was stored as NULL wrote it as 0, and a
    # script that decides a gate in a scratch home writes 0 (measure.cell_run); neither is a
    # review that took no time.
    timed = [gate for gate in gates if gate["review_seconds"]]
    return {
        "position": position(db, project_id, home).to_dict(),
        "agent_calls": calls,
        "tool_calls": tools,
        "gates": gates,
        "review_minutes": round(sum(g["review_seconds"] for g in timed) / 60.0, 1)
        if timed else None,
        "rounds_of_code": rounds,
        "results": results(project_id),
        "reference": {"project": reference, "results": results(named["id"] if named else None)}
        if reference else None,
    }
