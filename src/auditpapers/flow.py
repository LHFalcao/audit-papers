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

The owner sees a code proposal only once a review of that exact code has passed: until
then the next move is the reviewer's, or the programmer's again when the review failed.
The number of code proposals for one plan is the number of rounds; at the cap the
position is blocked and belongs to the owner.

STATUS: tested against a database with scripted records. Not yet used by a graph.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from . import store
from .db import Database
from .hashing import sha256_file, sha256_json
from .provenance import Provenance

MAX_ROUNDS = 3
OWNER, CODE, RUN = "human:owner", "code", "run"
PLANNER, PROGRAMMER, REVIEWER = "agent:planner", "agent:programmer", "agent:reviewer"
_PASSED = ("approved", "executing", "completed")
_CLOSED = ("rejected", "cancelled", "failed")


@dataclass(frozen=True)
class Position:
    phase: str                 # plan | code | review | execution | conclusions | done
    next: str                  # whose move it is: an agent role, human:owner, code, run
    what: str                  # one sentence, for a person or a cold session
    ids: dict = field(default_factory=dict)
    blocked: str | None = None # why nothing can move without the owner, when that is so

    def to_dict(self) -> dict:
        return {"phase": self.phase, "next": self.next, "what": self.what, "ids": self.ids,
                "blocked": self.blocked}


def _latest(db: Database, project_id: str, gate: int, source: str | None = None) -> dict | None:
    sql = "SELECT * FROM approval WHERE project_id = ? AND gate = ?"
    params: list = [project_id, gate]
    if source is not None:
        sql += " AND source = ?"
        params.append(source)
    return db.one(sql + " ORDER BY created_at DESC, id DESC LIMIT 1", params)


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


def position(db: Database, project_id: str, home: Path) -> Position:
    """Where the project's experiment stands and whose move it is."""
    plan = _latest(db, project_id, 1)
    if plan is None:
        return Position("plan", PLANNER, "No plan has been proposed yet.")
    ids = {"plan": plan["id"]}
    if plan["state"] == "waiting":
        return Position("plan", OWNER, "A plan waits for the owner at gate 1.", ids)
    if plan["state"] in _CLOSED:
        return Position("plan", PLANNER, f"The last plan was {plan['state']}"
                        f"{_why(plan)}; a new plan is needed.", ids)

    source = f"plan:{plan['id']}"
    rounds = db.one("SELECT COUNT(*) AS n FROM approval WHERE project_id = ? AND gate = 2 "
                    "AND source = ?", (project_id, source))["n"]
    code = _latest(db, project_id, 2, source)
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

    run = _latest(db, project_id, 3, f"code:{code['id']}")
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
        return Position("execution", OWNER, f"The execution was {run['state']}{_why(run)}.", ids,
                        blocked="an execution that ended without completing is the owner's "
                                "to look at before anything is run again")

    conclusion = _latest(db, project_id, 4, f"execution:{run['id']}")
    if conclusion is None:
        return Position("conclusions", CODE,
                        "The execution is complete; its conclusions have not been proposed.", ids)
    ids["conclusions"] = conclusion["id"]
    if conclusion["state"] == "waiting":
        return Position("conclusions", OWNER, "Conclusions wait for the owner at gate 4.", ids)
    return Position("done", OWNER, f"The conclusions were {conclusion['state']}.", ids)


def _why(approval: dict) -> str:
    reason = (approval.get("state_reason") or "").strip()
    return f" ({reason[:120]})" if reason else ""
