"""The write path. Every insert goes through here.

``insert`` validates provenance, enforces least privilege, writes the row and
appends an audit entry in one transaction. Reads are always scoped to a project.
"""

from __future__ import annotations

import json
from typing import Any

from . import audit
from .db import Database
from .hashing import sha256_json
from .ids import new_id
from .provenance import Provenance, check_read, check_write

_PREFIX = {
    "project": "prj", "dataset": "dst", "protocol": "pro", "experiment": "exp", "model": "mdl",
    "run": "run", "artifact": "art", "metric": "met", "claim": "clm", "claim_evidence": "cev",
    "decision": "dec", "lesson": "les", "relation": "rel", "observation": "obs",
    "consolidation": "con", "dependency": "dep", "analysis": "ana", "approval": "apr",
    "approval_event": "ape", "submission": "sub", "cost_entry": "cst", "budget": "bud",
    "quarantine_item": "qua", "queue_item": "que",
    "paper": "pap", "search_run": "sea", "search_hit": "hit", "screening_decision": "scr",
    "document": "doc", "passage": "psg", "extraction": "ext", "claim_passage": "cps",
    "citation_check": "chk", "lead": "led", "lead_resolution": "lrs",
    "task": "tsk", "tool_call": "tcl",
}

# Tables that are global by design (no project_id column or nullable project).
_UNSCOPED = {"project"}


def insert(db: Database, table: str, row: dict, prov: Provenance, *, audit_action: str | None = None) -> str:
    """Insert one row with provenance. Returns the row id."""
    prov.validate()
    check_write(prov.actor, table)
    if table not in _PREFIX and table != "lesson_tombstone":
        raise ValueError(f"unknown table: {table}")
    data = dict(row)
    if table != "lesson_tombstone":
        data.setdefault("id", new_id(_PREFIX[table]))
    data.update(prov.columns())
    for key, value in list(data.items()):
        if isinstance(value, (dict, list)):
            data[key] = json.dumps(value, sort_keys=True, ensure_ascii=False)
        elif isinstance(value, bool):
            data[key] = int(value)
    columns = ", ".join(data)
    marks = ", ".join("?" for _ in data)
    row_id = data.get("id") or f"{data.get('fingerprint')}:{data.get('scope_key')}"
    with db.tx():
        db.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", list(data.values()))  # nosec B608
        audit.append(
            db,
            actor=prov.actor,
            action=audit_action or f"insert:{table}",
            subject_type=table,
            subject_id=row_id,
            project_id=data.get("project_id") or (row_id if table == "project" else None),
            details={"row_sha256": sha256_json({k: v for k, v in data.items() if v is not None}),
                     "source": prov.source, "run_ref": prov.run_ref},
        )
    return row_id


def get(db: Database, table: str, row_id: str, *, project_id: str | None, actor: str) -> dict | None:
    """Fetch one row. ``project_id`` is mandatory for project-scoped tables."""
    check_read(actor, table)
    if table in _UNSCOPED:
        return db.one(f"SELECT * FROM {table} WHERE id = ?", (row_id,))  # nosec B608
    if not project_id:
        raise ValueError("project_id is required: reads never cross projects")
    return db.one(
        f"SELECT * FROM {table} WHERE id = ? AND project_id = ?", (row_id, project_id)  # nosec B608
    )


def select(
    db: Database, table: str, *, project_id: str, actor: str, where: dict[str, Any] | None = None,
    order_by: str = "created_at",
) -> list[dict]:
    """List rows of one project. There is no way to ask for 'all projects' here."""
    check_read(actor, table)
    if not project_id:
        raise ValueError("project_id is required: reads never cross projects")
    if not order_by.replace("_", "").replace(" ", "").isalnum():
        raise ValueError("invalid order_by")
    clauses, params = ["project_id = ?"], [project_id]
    for key, value in (where or {}).items():
        if not key.replace("_", "").isalnum():
            raise ValueError("invalid column name")
        clauses.append(f"{key} = ?")
        params.append(value)
    sql = f"SELECT * FROM {table} WHERE {' AND '.join(clauses)} ORDER BY {order_by}"  # nosec B608
    return db.query(sql, params)


def ensure_project(db: Database, name: str, prov: Provenance) -> str:
    existing = db.one("SELECT id FROM project WHERE name = ?", (name,))
    if existing:
        return existing["id"]
    return insert(db, "project", {"name": name}, prov)
