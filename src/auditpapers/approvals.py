"""Approval gates.

An approval is bound to the exact artifact it was given for: project, action,
hashes of code, data and configuration, budget ceiling, approver and protocol
version. A material change invalidates it. Whoever generated the artifact
cannot approve it, and only a human decides.
"""

from __future__ import annotations

import json
import math

from . import audit, store
from .db import Database
from .hashing import sha256_json
from .ids import utcnow
from .provenance import Provenance

GATES = {1: "plan", 2: "code", 3: "execution", 4: "conclusions", 5: "lessons", 6: "citations"}

_TRANSITIONS = {
    "waiting": {"approved", "rejected", "cancelled"},
    "approved": {"executing", "cancelled"},
    "executing": {"completed", "failed", "cancelled"},
    "rejected": set(),
    "failed": set(),
    "cancelled": set(),
    "completed": set(),
}
_REQUIRED_BUNDLE = ("code", "data", "config")


class ApprovalError(RuntimeError):
    pass


class SelfApproval(ApprovalError):
    """The generator of an artifact tried to approve it."""


class StaleApproval(ApprovalError):
    """The artifact changed after it was approved."""


class InvalidTransition(ApprovalError):
    pass


def bundle_sha256(bundle: dict) -> str:
    missing = [k for k in _REQUIRED_BUNDLE if not bundle.get(k)]
    if missing:
        raise ApprovalError(f"bundle must carry hashes for {list(_REQUIRED_BUNDLE)}; missing {missing}")
    return sha256_json(bundle)


def _event(db: Database, approval_id: str, from_state: str | None, to_state: str, reason: str | None, prov: Provenance) -> None:
    # State history is written by the gate itself, on behalf of the actor. Agents have no
    # write access to this table, so they cannot forge a transition.
    gate_prov = Provenance("tool:gates", f"actor:{prov.actor}", run_ref=prov.run_ref or approval_id)
    store.insert(db, "approval_event", {"approval_id": approval_id, "from_state": from_state,
                                        "to_state": to_state, "reason": reason}, gate_prov,
                 audit_action=f"approval:{to_state}")


def request(
    db: Database,
    *,
    project_id: str,
    gate: int,
    action: str,
    subject_type: str,
    subject_id: str,
    bundle: dict,
    max_budget_usd: float,
    protocol_sha256: str,
    prov: Provenance,
    estimated_cost_usd: float = 0.0,
    idempotency_key: str | None = None,
) -> str:
    """Ask for approval of one exact artifact. Asking twice returns the same request."""
    if gate not in GATES:
        raise ApprovalError(f"unknown gate {gate}")
    digest = bundle_sha256(bundle)
    identity = {"project_id": project_id, "gate": gate, "action": action, "subject_type": subject_type,
                "subject_id": subject_id, "bundle_sha256": digest, "requested_by": prov.actor,
                "max_budget_usd": float(max_budget_usd), "estimated_cost_usd": float(estimated_cost_usd),
                "protocol_sha256": protocol_sha256}
    key = idempotency_key or sha256_json(identity)
    with db.tx():
        existing = db.one("SELECT * FROM approval WHERE idempotency_key = ?", (key,))
        if not existing and idempotency_key is None:
            old_key = sha256_json([project_id, gate, action, subject_type, subject_id, digest])
            legacy = db.one("SELECT * FROM approval WHERE idempotency_key = ?", (old_key,))
            if legacy and all(legacy[field] == value for field, value in identity.items()):
                return legacy["id"]
        if existing:
            if any(existing[field] != value for field, value in identity.items()):
                raise ApprovalError("this idempotency key already belongs to a different artifact")
            return existing["id"]
        approval_id = store.insert(db, "approval", {
            "project_id": project_id, "gate": gate, "action": action, "subject_type": subject_type,
            "subject_id": subject_id, "bundle_json": bundle, "bundle_sha256": digest,
            "max_budget_usd": float(max_budget_usd), "estimated_cost_usd": float(estimated_cost_usd),
            "protocol_sha256": protocol_sha256, "requested_by": prov.actor, "state": "waiting",
            "idempotency_key": key,
        }, prov, audit_action="approval:requested")
        _event(db, approval_id, None, "waiting", None, prov)
    return approval_id


def get(db: Database, approval_id: str) -> dict:
    row = db.one("SELECT * FROM approval WHERE id = ?", (approval_id,))
    if row is None:
        raise ApprovalError(f"approval {approval_id} not found")
    row["bundle"] = json.loads(row["bundle_json"])
    return row


def transition(db: Database, approval_id: str, to_state: str, prov: Provenance, reason: str | None = None) -> None:
    prov.validate()
    if to_state in {"approved", "rejected"}:
        raise ApprovalError("a human decision is required for this transition")
    if prov.kind == "agent":
        raise ApprovalError("agents request approvals; they do not move them between states")
    with db.tx():
        row = get(db, approval_id)
        if to_state not in _TRANSITIONS[row["state"]]:
            raise InvalidTransition(f"{row['state']} -> {to_state} is not allowed")
        db.execute("UPDATE approval SET state = ?, state_reason = ? WHERE id = ?", (to_state, reason, approval_id))
        _event(db, approval_id, row["state"], to_state, reason, prov)


def decide(
    db: Database, approval_id: str, *, verdict: str, prov: Provenance, review_seconds: float,
    rationale: str | None = None,
) -> str:
    """Record a human decision. Returns the decision id."""
    prov.validate()
    if verdict not in ("approved", "rejected"):
        raise ApprovalError("verdict must be 'approved' or 'rejected'")
    if not prov.actor.startswith("human:"):
        raise ApprovalError("only a human decides an approval")
    if review_seconds < 0:
        raise ApprovalError("review time cannot be negative")
    with db.tx():
        row = get(db, approval_id)
        if row["requested_by"] == prov.actor:
            raise SelfApproval("whoever generated the artifact cannot approve it")
        if row["state"] != "waiting":
            raise InvalidTransition(f"approval is '{row['state']}', not waiting")
        db.execute(
            "UPDATE approval SET state = ?, decided_by = ?, decided_at = ?, review_seconds = ?, state_reason = ? "
            "WHERE id = ?",
            (verdict, prov.actor, utcnow(), float(review_seconds), rationale, approval_id),
        )
        _event(db, approval_id, "waiting", verdict, rationale, prov)
        # A decision is its own kind of information. It does not turn the subject into evidence.
        return store.insert(db, "decision", {
            "project_id": row["project_id"], "subject_type": row["subject_type"],
            "subject_id": row["subject_id"], "subject_sha256": row["bundle_sha256"],
            "verdict": verdict, "rationale": rationale, "approval_id": approval_id,
        }, prov)


def invalidate(db: Database, approval_id: str, reason: str, prov: Provenance) -> None:
    """Cancel an approval whose artifact no longer matches what was approved."""
    transition(db, approval_id, "cancelled", prov, reason)


def authorize_execution(
    db: Database, approval_id: str, *, bundle: dict, cost_usd: float, protocol_sha256: str, prov: Provenance,
    cancel_on_stale: bool = True,
) -> dict:
    """Check the approval still covers this exact artifact, then move it to 'executing'.

    A changed bundle, a changed protocol or a cost above the ceiling makes the
    approval stale: the old 'yes' cannot be reused for a different artifact.
    With ``cancel_on_stale`` the approval is cancelled before the error is
    raised. Callers that run inside a larger transaction pass False and call
    ``invalidate`` after their transaction has rolled back.
    """
    reason = None
    with db.tx():
        row = get(db, approval_id)
        if row["gate"] != 3 or not math.isfinite(cost_usd) or cost_usd < 0:
            raise ApprovalError("execution requires gate 3 and a finite nonnegative cost")
        if row["state"] != "approved":
            raise ApprovalError(f"approval is '{row['state']}', not approved")
        problems = []
        if bundle_sha256(bundle) != row["bundle_sha256"]:
            changed = sorted(k for k in set(bundle) | set(row["bundle"]) if bundle.get(k) != row["bundle"].get(k))
            problems.append(f"artifact changed after approval ({', '.join(changed)})")
        if protocol_sha256 != row["protocol_sha256"]:
            problems.append("protocol version changed after approval")
        if cost_usd > row["max_budget_usd"] + 1e-9:
            problems.append(f"cost {cost_usd:.2f} exceeds the approved ceiling {row['max_budget_usd']:.2f}")
        if not problems:
            transition(db, approval_id, "executing", prov)
            return row
        reason = "invalidated: " + "; ".join(problems)
        if cancel_on_stale:
            invalidate(db, approval_id, reason, prov)
    raise StaleApproval(reason)


def pending(db: Database) -> list[dict]:
    """Everything waiting for the human, across all projects. The inbox is the human's view."""
    rows = db.query(
        "SELECT a.*, p.name AS project_name FROM approval a JOIN project p ON p.id = a.project_id "
        "WHERE a.state = 'waiting' ORDER BY a.created_at, a.id"
    )
    for row in rows:
        row["bundle"] = json.loads(row["bundle_json"])
        row["gate_name"] = GATES[row["gate"]]
    return rows


def review_minutes(db: Database, project_id: str | None = None) -> list[dict]:
    """Minutes of human review per project and gate: the inbox can become the bottleneck."""
    sql = (
        "SELECT p.name AS project, a.gate, COUNT(*) AS decisions, "
        "SUM(a.review_seconds) / 60.0 AS minutes FROM approval a JOIN project p ON p.id = a.project_id "
        "WHERE a.review_seconds IS NOT NULL"
    )
    params: list = []
    if project_id:
        sql += " AND a.project_id = ?"
        params.append(project_id)
    return db.query(sql + " GROUP BY p.name, a.gate ORDER BY p.name, a.gate", params)


def review_minutes_by_subject(db: Database, project_id: str | None = None) -> list[dict]:
    """Minutes of human review per approved subject (experiment, branch, artifact), across its gates."""
    sql = (
        "SELECT p.name AS project, a.subject_type, a.subject_id, COUNT(*) AS decisions, "
        "SUM(a.review_seconds) / 60.0 AS minutes FROM approval a JOIN project p ON p.id = a.project_id "
        "WHERE a.review_seconds IS NOT NULL"
    )
    params: list = []
    if project_id:
        sql += " AND a.project_id = ?"
        params.append(project_id)
    return db.query(sql + " GROUP BY p.name, a.subject_type, a.subject_id "
                          "ORDER BY p.name, a.subject_type, a.subject_id", params)
