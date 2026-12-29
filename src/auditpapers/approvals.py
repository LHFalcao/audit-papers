"""Approval gates.

An approval is bound to the exact artifact it was given for: project, action,
hashes of code, data and configuration, budget ceiling, approver and protocol
version. A material change invalidates it. Whoever generated the artifact
cannot approve it, and only a human decides.

An approval is born waiting. 'approved' means that a human decision approving this
exact bundle is on record: ``decide`` writes the decision row before it moves the
approval, the database refuses the move without it (migration 014), and
``authorize_execution`` looks for it again before anything runs. A request of a
kind of ``_BOUND`` (an experiment's conclusions, a review's inclusion list, citations or
conclusions) is approved only while what it hashed is what the database holds (for an
experiment: its claims, the judge's verdicts and arguments on them and the metrics behind
them), and a newer request on the same subject cancels the one still waiting.
"""

from __future__ import annotations

import json
import math

from . import store
from .db import Database
from .hashing import sha256_json
from .ids import utcnow
from .provenance import Provenance

# The name of a gate is the one subject it was made for; a gate also carries other actions
# (gate 1: approve_outline and approve_idea; gate 4: approve_build and approve_synthesis;
# gate 6: approve_inclusion). Gate 5 is decided in lessons.py (`lessons.decide`), with no approval row.
GATES = {1: "plan", 2: "code", 3: "execution", 4: "conclusions", 5: "lessons", 6: "citations"}
# A request on the conclusions of an experiment: (gate, action, subject_type).
_CONCLUSIONS = (4, "approve_conclusions", "experiment")
# The requests of gate 6 (`literature_gate.PARTS`): the inclusion list and the citations of a review.
_INCLUSION = (6, "approve_inclusion", "inclusion_list")
_CITATIONS = (6, "approve_citations", "citation_list")
# A request on the conclusions of a review (`review_conclusions`): its graded statements and its counts.
_SYNTHESIS = (4, "approve_synthesis", "review_conclusions")
_LITERATURE = "tool:literature"  # `literature_gate.ACTOR`: the one requester of the three kinds on a review
_REVIEW = (_INCLUSION, _CITATIONS, _SYNTHESIS)
# The four kinds bound to what they hashed: an experiment's conclusions; a review's inclusion list
# and citations (gate 6); a review's conclusions (gate 4). A request of one of these kinds is approved
# only while what it hashed is what the database holds, and a newer request on the same subject
# cancels the one still waiting. Each says what it is on.
_BOUND = {_CONCLUSIONS: "these conclusions", _INCLUSION: "this inclusion list", _CITATIONS: "these citations",
          _SYNTHESIS: "these conclusions of the review"}

_TRANSITIONS = {
    "waiting": {"approved", "rejected", "cancelled"},
    "approved": {"executing", "cancelled"},
    "executing": {"completed", "failed", "cancelled"},
    "rejected": set(),
    "failed": set(),
    "cancelled": set(),
    "completed": set(),
}
# Every request carries three hashes under these keys, but what they hold depends on the action,
# and the legend is in the function that builds the bundle: approve_plan (plan, dataset, protocol) and
# approve_code (code tree, dataset, plan's config) in tools/proposals.py; execute in
# orchestration/workers._request_execution (the bundle of the code request); approve_outline in
# manuscript (outline body, manuscript and version, open list); approve_idea in ideas; approve_conclusions
# in conclusions.request_gate (claims, evidence, what was judged); approve_synthesis in
# review_conclusions.bundle; approve_build in manuscript_build; approve_inclusion and approve_citations
# in literature_gate. A retry of an execution (agentrun), the trials of session/firstrun.py and the red
# team ask with the bundles of gate 3 and gate 1 above.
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
    """Ask for approval of one exact artifact. Asking twice returns the same request.

    A repeat is found by its idempotency key (the one given, or the hash of the request's
    identity) and returns the id of the request already made; a key that belongs to another
    artifact is refused.

    The kinds of ``_BOUND`` are an experiment's conclusions (gate 4) and the three requests on a
    review (its inclusion list and its citations at gate 6, its conclusions at gate 4). A new
    request of one of these kinds cancels the older ones on the same subject that are still
    waiting. Asking again for a subject whose request was cancelled returns the newest request on
    the same bundle that was not cancelled, or else makes a new one: a cancelled request is never
    handed back as if it could still be decided.

    The three requests on a review are refused unless the requester is ``tool:literature``, the
    name ``literature_gate.submit`` and ``review_conclusions.submit`` write in: each checks that
    nothing waits for the owner and gives a key of its own when an earlier request exists, so a
    list he rejected, or one back at a state asked for before, gets a new request he can decide.
    A request written in that name by another caller is not checked here; its approval is
    refused while something on it waits.
    """
    if gate not in GATES:
        raise ApprovalError(f"unknown gate {gate}")
    digest = bundle_sha256(bundle)
    identity = {"project_id": project_id, "gate": gate, "action": action, "subject_type": subject_type,
                "subject_id": subject_id, "bundle_sha256": digest, "requested_by": prov.actor,
                "max_budget_usd": float(max_budget_usd), "estimated_cost_usd": float(estimated_cost_usd),
                "protocol_sha256": protocol_sha256}
    key = idempotency_key or sha256_json(identity)
    kind = (gate, action, subject_type)
    bound = kind in _BOUND
    if kind in _REVIEW and prov.actor != _LITERATURE:
        raise ApprovalError(f"a request of gate {gate} on a review is made by `literature submit`, on the owner's "
                            "order: it checks that nothing on it waits for him")
    with db.tx():
        existing = db.one("SELECT * FROM approval WHERE idempotency_key = ?", (key,))
        if not existing and idempotency_key is None:
            # A request written before the key hashed the whole identity has the key of
            # [project, gate, action, subject_type, subject_id, bundle hash] alone; it is still
            # found by that key, and reused only when every field of its identity matches.
            old_key = sha256_json([project_id, gate, action, subject_type, subject_id, digest])
            legacy = db.one("SELECT * FROM approval WHERE idempotency_key = ?", (old_key,))
            if legacy and all(legacy[field] == value for field, value in identity.items()):
                existing = legacy
        if existing:
            if any(existing[field] != value for field, value in identity.items()):
                raise ApprovalError("this idempotency key already belongs to a different artifact")
            if not (bound and existing["state"] == "cancelled"):
                return existing["id"]
            # The request on this subject was cancelled (a newer one replaced it, or what it
            # hashed changed): asking again gives the newest request on the same bundle if it was
            # not cancelled, and otherwise a new one, never the cancelled request.
            where = " AND ".join(f"{field} = ?" for field in identity)
            newest = db.one(f"SELECT * FROM approval WHERE {where} "  # nosec B608 - the fixed column names of identity
                            "ORDER BY created_at DESC, id DESC LIMIT 1", tuple(identity.values()))
            if newest["state"] != "cancelled":
                return newest["id"]
            key = sha256_json([key, "after", newest["id"]])
        approval_id = store.insert(db, "approval", {
            "project_id": project_id, "gate": gate, "action": action, "subject_type": subject_type,
            "subject_id": subject_id, "bundle_json": bundle, "bundle_sha256": digest,
            "max_budget_usd": float(max_budget_usd), "estimated_cost_usd": float(estimated_cost_usd),
            "protocol_sha256": protocol_sha256, "requested_by": prov.actor, "state": "waiting",
            "idempotency_key": key,
        }, prov, audit_action="approval:requested")
        _event(db, approval_id, None, "waiting", None, prov)
        if bound:
            _replace_waiting(db, approval_id, project_id, kind, subject_id, prov)
    return approval_id


def _replace_waiting(db: Database, approval_id: str, project_id: str, kind: tuple, subject_id: str,
                     prov: Provenance) -> None:
    """Cancel the requests still waiting on a subject of a kind of ``_BOUND`` once a newer one is made.

    Written for an experiment's conclusions, and the same for the other kinds of ``_BOUND``:

    A newer request is what the conclusions are asked for now, so it replaces the older ones
    (ADR-005: any change cancels the approval). The same conclusions give the same request
    whatever shape the caller holds the judge's arguments in (``conclusions.request_gate``
    hashes them as the recorded text), so a newer request is made only when something a
    request is bound to changed: the claims, the verdicts, the metrics, the protocol version
    or who asks. For a request of an earlier release, which hashed the judge's list with its
    levels, this is what catches a verdict of the judge that changed alone: its hash cannot be
    computed again at the decision.
    """
    canceller = Provenance("tool:gates", f"approval:{approval_id}", run_ref=prov.run_ref or approval_id)
    for row in db.query("SELECT id FROM approval WHERE project_id = ? AND gate = ? AND action = ? AND subject_type = ? "
                        "AND subject_id = ? AND state = 'waiting' AND id <> ?",
                        (project_id, *kind, subject_id, approval_id)):
        invalidate(db, row["id"], f"a newer request on {_BOUND[kind]} replaces it: {approval_id}", canceller)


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
        # Written only if the state is still the one that was read: on PostgreSQL two processes can
        # both read 'approved' before either writes, and one approval would start two executions.
        changed = db.execute("UPDATE approval SET state = ?, state_reason = ? WHERE id = ? AND state = ?",
                             (to_state, reason, approval_id, row["state"]))
        if not changed:
            raise InvalidTransition(f"the approval left '{row['state']}' while this was being written: "
                                    f"{row['state']} -> {to_state} was not made")
        _event(db, approval_id, row["state"], to_state, reason, prov)


def _changed_conclusions(db: Database, row: dict) -> str | None:
    """What changed under a request on an experiment's conclusions (gate 4) since it was made, or None.

    `conclusions.shown` is the one reader of the three hashes the request keeps (the claims that
    stand and their texts, the judge's verdicts and arguments, the metrics behind them): what it
    calls changed is what the approval is refused for, in its words, so the inbox and the refusal
    cannot name different parts. Every request made by ``conclusions.request_gate`` hashes the
    arguments as the text the judge recorded, so a verdict that changed alone is caught here for
    both shapes a caller holds them in. A request of an earlier release that hashed the judge's
    list with its levels cannot be hashed again (the database keeps no levels): for it only a
    newer request catches a verdict that changed alone.
    """
    if (row["gate"], row["action"], row["subject_type"]) != _CONCLUSIONS:
        return None
    from . import conclusions  # conclusions imports this module
    changed = conclusions.shown(db, row)["changed"]
    if not changed:
        return None
    return f"the conclusions changed after the request ({' and '.join(changed)}); ask again"


def _changed(db: Database, row: dict) -> str | None:
    """What changed under a request of a kind of ``_BOUND`` since it was made, or None."""
    kind = (row["gate"], row["action"], row["subject_type"])
    if kind == _CONCLUSIONS:
        return _changed_conclusions(db, row)
    if kind == _SYNTHESIS:
        from . import review_conclusions  # review_conclusions imports this module
        return review_conclusions.refusal(db, row)
    if kind in _BOUND:
        from . import literature_gate  # literature_gate imports this module
        return literature_gate.refusal(db, row)
    return None


def latest_conclusions(db: Database, project_id: str, experiment_id: str) -> dict | None:
    """The newest request on an experiment's conclusions (gate 4), whoever made it and from where."""
    return db.one("SELECT * FROM approval WHERE project_id = ? AND gate = ? AND action = ? AND subject_type = ? "
                  "AND subject_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",
                  (project_id, *_CONCLUSIONS, experiment_id))


def decide(
    db: Database, approval_id: str, *, verdict: str, prov: Provenance, review_seconds: float | None,
    rationale: str | None = None,
) -> str:
    """Record a human decision. Returns the decision id.

    ``review_seconds`` is the owner's time over the request, or None when it was not timed:
    an untimed decision is stored with no time, so that it is not counted as a review of 0 s.

    An approval of a kind of ``_BOUND`` whose subject changed after the request is refused and the
    request cancelled (ADR-005: any change cancels the approval). A rejection is recorded whatever
    changed.
    """
    prov.validate()
    if verdict not in ("approved", "rejected"):
        raise ApprovalError("verdict must be 'approved' or 'rejected'")
    if not prov.actor.startswith("human:"):
        raise ApprovalError("only a human decides an approval")
    if review_seconds is not None:
        if not math.isfinite(review_seconds):
            raise ApprovalError("review time must be a finite number of seconds")
        if review_seconds < 0:
            raise ApprovalError("review time cannot be negative")
    with db.tx():
        row = get(db, approval_id)
        if row["requested_by"] == prov.actor:
            raise SelfApproval("whoever generated the artifact cannot approve it")
        if row["state"] != "waiting":
            raise InvalidTransition(f"approval is '{row['state']}', not waiting")
        refusal = _changed(db, row) if verdict == "approved" else None
        if refusal is None:
            # A decision is its own kind of information. It does not turn the subject into evidence.
            # It is written first: the database moves an approval only with its decision on record.
            decision_id = store.insert(db, "decision", {
                "project_id": row["project_id"], "subject_type": row["subject_type"],
                "subject_id": row["subject_id"], "subject_sha256": row["bundle_sha256"],
                "verdict": verdict, "rationale": rationale, "approval_id": approval_id,
            }, prov)
            changed = db.execute(
                "UPDATE approval SET state = ?, decided_by = ?, decided_at = ?, review_seconds = ?, "
                "state_reason = ? WHERE id = ? AND state = 'waiting'",
                (verdict, prov.actor, utcnow(), None if review_seconds is None else float(review_seconds), rationale,
                 approval_id),
            )
            if not changed:                       # decided by another process between the read and this write
                raise InvalidTransition("the request was decided while this decision was being written: "
                                        "nothing was recorded")
            _event(db, approval_id, "waiting", verdict, rationale, prov)
            return decision_id
        gate_prov = Provenance("tool:gates", f"actor:{prov.actor}", run_ref=prov.run_ref or approval_id)
        invalidate(db, approval_id, refusal, gate_prov)
    # Raised after the transaction, so that the cancellation above is committed and not rolled back with it.
    raise StaleApproval(refusal)


def invalidate(db: Database, approval_id: str, reason: str, prov: Provenance) -> None:
    """Cancel an approval whose artifact no longer matches what was approved."""
    transition(db, approval_id, "cancelled", prov, reason)


def authorize_execution(
    db: Database, approval_id: str, *, bundle: dict, cost_usd: float, protocol_sha256: str, prov: Provenance,
    cancel_on_stale: bool = True,
) -> None:
    """Check the approval still covers this exact artifact, then move it to 'executing'; raises otherwise.

    The approval must carry the human decision that approved it: a decision row for this
    approval, by the human named in it, for this bundle. An approval whose state says
    'approved' without that row was not approved through the gate, and nothing runs.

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
        if db.one("SELECT id FROM decision WHERE approval_id = ? AND project_id = ? AND verdict = 'approved' "
                  "AND actor = ? AND substr(actor, 1, 6) = 'human:' AND subject_sha256 = ?",
                  (approval_id, row["project_id"], row["decided_by"], row["bundle_sha256"])) is None:
            raise ApprovalError("no human decision approving this bundle is on record for the approval: "
                                "it was not approved through the gate")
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
            return
        reason = "invalidated: " + "; ".join(problems)
        if cancel_on_stale:
            invalidate(db, approval_id, reason, prov)
    # Raised after the transaction, so that the cancellation above is committed and not rolled back with it.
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
