"""Submitting approved work, idempotently.

Order of operations for a submission:
  1. inside one transaction: check the approval still covers the artifact,
     move it to 'executing' and write the submission row in state 'intent';
  2. call the executor with the idempotency key;
  3. save the remote job id.
If the process dies between 2 and 3, ``resume`` asks the executor for a job
with that key and adopts it. A job is only sent again when the executor has
no trace of it.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from . import approvals, audit, store
from .db import Database
from .executors.base import Executor, JobSpec
from .hashing import sha256_json
from .ids import utcnow
from .provenance import Provenance

_TERMINAL = {"completed", "failed", "cancelled"}


def _update(db: Database, submission_id: str, **fields) -> None:
    fields["updated_at"] = utcnow()
    assignments = ", ".join(f"{k} = ?" for k in fields)
    db.execute(f"UPDATE submission SET {assignments} WHERE id = ?", [*fields.values(), submission_id])  # nosec B608


def get(db: Database, submission_id: str) -> dict:
    row = db.one("SELECT * FROM submission WHERE id = ?", (submission_id,))
    if row is None:
        raise KeyError(f"submission {submission_id} not found")
    return row


def submit(
    db: Database, executor: Executor, approval_id: str, spec: JobSpec, *, bundle: dict, cost_usd: float,
    protocol_sha256: str, prov: Provenance,
) -> dict:
    """Send approved work to an executor. Calling it again returns the same submission."""
    approval = approvals.get(db, approval_id)
    if bundle == approval["bundle"] and spec.code_sha256 != bundle["code"]:
        bundle = {**bundle, "code": spec.code_sha256}
    key = f"{approval['idempotency_key']}:submit"
    try:
        with db.tx():
            existing = db.one("SELECT * FROM submission WHERE idempotency_key = ?", (key,))
            if existing is not None and (bundle != approval["bundle"] or
                                         protocol_sha256 != approval["protocol_sha256"] or
                                         not 0 <= cost_usd <= approval["max_budget_usd"]):
                raise approvals.ApprovalError("retry differs from the original approval")
            if existing is None:
                approvals.authorize_execution(db, approval_id, bundle=bundle, cost_usd=cost_usd,
                                              protocol_sha256=protocol_sha256, prov=prov,
                                              cancel_on_stale=False)
                submission_id = store.insert(db, "submission", {
                    "project_id": approval["project_id"], "approval_id": approval_id,
                    "idempotency_key": key, "executor": executor.name, "remote_job_id": None,
                    "state": "intent", "updated_at": utcnow(), "spec_sha256": sha256_json(asdict(spec)),
                }, prov, audit_action="submission:intent")
    except approvals.StaleApproval as error:
        # The transaction above rolled back. Record the invalidation on its own.
        approvals.invalidate(db, approval_id, str(error), prov)
        raise
    if existing is not None:
        return resume(db, executor, existing["id"], spec, prov)
    job_id = executor.submit(spec, key)   # may raise: the 'intent' row survives and resume() reconciles
    with db.tx():                          # the state and its entry in the audit log, both or neither
        _update(db, submission_id, remote_job_id=job_id, state="submitted")
        audit.append(db, actor=prov.actor, action="submission:sent", subject_type="submission",
                     subject_id=submission_id, project_id=approval["project_id"],
                     details={"executor": executor.name, "remote_job_id": job_id})
    return get(db, submission_id)


def resume(db: Database, executor: Executor, submission_id: str, spec: JobSpec | None, prov: Provenance) -> dict:
    """Reconcile a submission with the remote side. Never sends a job that already exists there."""
    row = get(db, submission_id)
    if executor.name != row["executor"]:
        raise approvals.ApprovalError("executor differs from the recorded intent")
    if spec is not None and row["spec_sha256"] and sha256_json(asdict(spec)) != row["spec_sha256"]:
        raise approvals.ApprovalError("job specification differs from the recorded intent")
    if row["state"] in _TERMINAL:
        return row
    if row["remote_job_id"] is None:
        job_id = executor.find(row["idempotency_key"])
        action = "submission:adopted"
        if job_id is None:
            if spec is None:
                raise RuntimeError("the job was never accepted remotely and no spec was given to resend it")
            if not row["spec_sha256"]:
                raise approvals.ApprovalError("legacy intent has no recorded specification for a resend")
            approval = approvals.get(db, row["approval_id"])
            if approval["state"] != "executing":
                # The approval was closed while the job had never reached the other side: nothing
                # authorizes a send any more. The intent is closed with it and nothing is sent.
                closed = approval["state"] if approval["state"] in _TERMINAL else "cancelled"
                with db.tx():
                    _update(db, submission_id, state=closed)
                    audit.append(db, actor=prov.actor, action="submission:closed", subject_type="submission",
                                 subject_id=submission_id, project_id=row["project_id"],
                                 details={"approval_state": approval["state"], "sent": False})
                return get(db, submission_id)
            job_id = executor.submit(spec, row["idempotency_key"])
            action = "submission:resent"
        with db.tx():
            _update(db, submission_id, remote_job_id=job_id, state="submitted")
            audit.append(db, actor=prov.actor, action=action, subject_type="submission", subject_id=submission_id,
                         project_id=row["project_id"], details={"remote_job_id": job_id})
        row = get(db, submission_id)
    status = executor.status(row["remote_job_id"])
    mapped = {"queued": "submitted", "running": "running"}.get(status.state, status.state)
    if mapped != row["state"]:
        with db.tx():                      # the state, its entry and what follows for the approval, all or none
            _update(db, submission_id, state=mapped)
            audit.append(db, actor=prov.actor, action="submission:state", subject_type="submission",
                         subject_id=submission_id, project_id=row["project_id"],
                         details={"from": row["state"], "to": mapped})
            # An approval that was already closed (a retry that found nothing running, a cancel) is left
            # as it is: its transition would be refused, and with it the submission's own state
            # would be rolled back at every call, for ever.
            if mapped in ("failed", "cancelled") \
                    and approvals.get(db, row["approval_id"])["state"] == "executing":
                approvals.transition(db, row["approval_id"], mapped, prov, status.detail or None)
    return get(db, submission_id)


def cancel(db: Database, executor: Executor, submission_id: str, prov: Provenance) -> dict:
    row = get(db, submission_id)
    if executor.name != row["executor"]:
        raise approvals.ApprovalError("executor differs from the recorded intent")
    if row["remote_job_id"]:
        row = resume(db, executor, submission_id, None, prov)
    if row["state"] in _TERMINAL:
        return row
    job_id = row["remote_job_id"] or executor.find(row["idempotency_key"])
    if job_id:
        executor.cancel(job_id)
    with db.tx():
        _update(db, submission_id, state="cancelled", remote_job_id=job_id)
        approvals.transition(db, row["approval_id"], "cancelled", prov, "cancelled by request")
    return get(db, submission_id)


def collect(
    db: Database, executor: Executor, submission_id: str, destination: str | Path, prov: Provenance,
    *, expected_outputs: tuple[str, ...] = (),
) -> list[dict]:
    """Collect artifacts of a finished job. Missing expected outputs fail the submission."""
    row = resume(db, executor, submission_id, None, prov)
    if row["state"] == "completed" and row["result_json"]:
        return json.loads(row["result_json"])       # already collected: idempotent
    if executor.status(row["remote_job_id"]).state != "completed":
        raise RuntimeError(f"job is not completed (state: {row['state']})")
    collected = executor.collect(row["remote_job_id"], Path(destination))
    names = {c.name for c in collected}
    missing = [name for name in expected_outputs if name not in names]
    if missing:
        _update(db, submission_id, state="failed")
        approvals.transition(db, row["approval_id"], "failed", prov, f"missing outputs: {missing}")
        raise RuntimeError(f"job finished without the expected outputs: {missing}")
    result = [{"name": c.name, "path": c.path.as_posix(), "sha256": c.sha256, "bytes": c.bytes} for c in collected]
    with db.tx():
        _update(db, submission_id, state="completed", result_json=json.dumps(result, sort_keys=True))
        approvals.transition(db, row["approval_id"], "completed", prov)
    return result
