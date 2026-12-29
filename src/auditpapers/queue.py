"""Execution queue with priority (E4-10).

Only work whose approval is in state 'approved' can be queued. ``next_item``
hands out the highest priority first and, within a priority, the oldest. It
skips, with a recorded reason, anything it may not start:

  * the approval is no longer 'approved' (changed, cancelled, rejected);
  * the project is not active;
  * the estimated cost does not fit the budget.

Above the limit of active projects nothing is taken: `next_item` raises
`ledger.BudgetExceeded` before it looks at any item, and records nothing.

The queue never starts anything by itself: the caller still goes through
``execution.submit``, which re-checks the approval against the exact artifact.
"""

from __future__ import annotations

from . import approvals, audit, ledger, store
from .db import Database
from .ids import utcnow
from .provenance import Provenance


class QueueError(RuntimeError):
    pass


def enqueue(db: Database, approval_id: str, prov: Provenance, *, priority: int = 0) -> str:
    """Queue approved work. Queuing the same approval twice returns the same item."""
    if prov.actor.startswith("agent:"):
        raise QueueError("agents do not queue work or choose its priority")
    approval = approvals.get(db, approval_id)
    if approval["state"] != "approved":
        raise QueueError(f"approval is '{approval['state']}': only approved work can be queued")
    with db.tx():
        existing = db.one("SELECT id FROM queue_item WHERE approval_id = ?", (approval_id,))
        if existing:
            return existing["id"]
        return store.insert(db, "queue_item", {
            "project_id": approval["project_id"], "approval_id": approval_id, "priority": int(priority),
            "state": "queued", "updated_at": utcnow(),
        }, prov, audit_action="queue:enqueued")


def _set(db: Database, item_id: str, state: str, reason: str | None, prov: Provenance) -> None:
    db.execute("UPDATE queue_item SET state = ?, state_reason = ?, updated_at = ? WHERE id = ?",
               (state, reason, utcnow(), item_id))
    audit.append(db, actor=prov.actor, action=f"queue:{state}", subject_type="queue_item", subject_id=item_id,
                 project_id=_project_of(db, item_id), details={"reason": reason, "run_ref": prov.run_ref})


def _project_of(db: Database, item_id: str) -> str | None:
    row = db.one("SELECT project_id FROM queue_item WHERE id = ?", (item_id,))
    return row["project_id"] if row else None


def reprioritize(db: Database, item_id: str, priority: int, prov: Provenance) -> None:
    if not prov.actor.startswith("human:"):
        raise QueueError("only a human changes the priority of queued work")
    with db.tx():
        if not db.execute("UPDATE queue_item SET priority = ?, updated_at = ? WHERE id = ? AND state = 'queued'",
                          (int(priority), utcnow(), item_id)):
            raise QueueError("item is not waiting in the queue")
        audit.append(db, actor=prov.actor, action="queue:reprioritized", subject_type="queue_item",
                     subject_id=item_id, project_id=_project_of(db, item_id), details={"priority": int(priority)})


def waiting(db: Database) -> list[dict]:
    """The queue in the order it would be served."""
    return db.query(
        "SELECT q.id, q.priority, q.created_at, q.approval_id, p.name AS project, p.status AS project_status, "
        "a.action, a.state AS approval_state, a.estimated_cost_usd, a.max_budget_usd "
        "FROM queue_item q JOIN project p ON p.id = q.project_id JOIN approval a ON a.id = q.approval_id "
        "WHERE q.state = 'queued' ORDER BY q.priority DESC, q.created_at ASC, q.id ASC"
    )


def next_item(db: Database, prov: Provenance, *, active_projects_limit: int = 1, billing: str = "gpu") -> dict | None:
    """Take the next item that may start, mark it 'started' and return it. None when nothing can start."""
    if prov.actor.startswith("agent:"):
        raise QueueError("agents do not take work from the queue")
    ledger.check_active_limit(db, active_projects_limit)
    for item in waiting(db):
        with db.tx():
            lock = " FOR UPDATE OF q, a, p" if db.dialect == "postgres" else ""
            current = db.one(
                "SELECT q.state, a.state AS approval_state, p.status AS project_status "  # nosec B608 (fixed lock clause)
                "FROM queue_item q JOIN approval a ON a.id = q.approval_id "
                "JOIN project p ON p.id = q.project_id WHERE q.id = ?" + lock, (item["id"],)
            )
            if current is None or current["state"] != "queued":
                continue
            item.update(current)
            if item["approval_state"] != "approved":
                _set(db, item["id"], "cancelled", f"approval is '{item['approval_state']}'", prov)
                continue
            if item["project_status"] != "active":
                audit.append(db, actor=prov.actor, action="queue:skipped", subject_type="queue_item",
                             subject_id=item["id"], project_id=_project_of(db, item["id"]),
                             details={"reason": f"the project is '{item['project_status']}', not active"})
                continue                       # stays queued until the project is active again
            cost = float(item["estimated_cost_usd"] or 0.0)
            if cost > 0:
                project_id = _project_of(db, item["id"])
                try:
                    ledger.authorize(db, project_id=project_id, billing=billing, estimated_usd=cost)
                except ledger.BudgetExceeded as error:
                    audit.append(db, actor=prov.actor, action="queue:skipped", subject_type="queue_item",
                                 subject_id=item["id"], project_id=project_id,
                                 details={"reason": audit.as_words(str(error))})
                    continue                   # stays queued; a human may raise the ceiling
            _set(db, item["id"], "started", None, prov)
            item["state"] = "started"          # what is returned says what was just recorded
            return item
    return None


def finish(db: Database, item_id: str, prov: Provenance, *, cancelled: bool = False, reason: str | None = None) -> None:
    with db.tx():
        row = db.one("SELECT state FROM queue_item WHERE id = ?", (item_id,))
        if row is None or row["state"] not in ("queued", "started"):
            raise QueueError("item is not open")
        _set(db, item_id, "cancelled" if cancelled else "done", reason, prov)
