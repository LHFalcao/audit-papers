"""The write path. Every insert goes through here.

``insert`` validates provenance, enforces least privilege, writes the row and
appends an audit entry in one transaction. Every insert of a record goes through here (the
audit log and the list of migrations write their own rows). ``get`` and ``select`` are the
scoped reads the tools of an agent session use: one project, and for an agent only the rows
it may see (a lesson once a human approved it). Other modules read with ``db.query`` and name
the project in their own WHERE. A change of state (an approval, a lesson, the status of a
metric or a run, a stale mark) is an UPDATE in the module that owns that state. Table and
column names are checked here before they go into SQL: values travel as parameters.

A row is born in its first state: an approval waiting, a lesson proposed, a claim
written by an agent not yet judged. The outcome is written by the step that decides
it (a human decision, the judge), never at birth; migration 014 says the same in the
database.
"""

from __future__ import annotations

import json
import re
from typing import Any

from . import audit
from .db import Database
from .hashing import sha256_json
from .ids import new_id
from .provenance import (
    PermissionDenied,
    Provenance,
    agent_rows,
    check_artifact_kind,
    check_read,
    check_write,
)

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
    "manuscript": "man", "manuscript_outline": "otl", "manuscript_section": "sec", "statement": "stm",
    "binding": "bnd", "manuscript_build": "bld", "manuscript_build_binding": "bbd",
    "charter": "chr",
    "manuscript_review": "mrv", "review_comment": "cmt", "comment_resolution": "res", "keep_out_list": "kol",
    "venue_submission": "vsb",
    "review_received": "rcv", "response_item": "rsi", "response_decision": "rsd", "resubmission": "rsb",
    "review_count": "rct",
    "idea": "ide", "idea_basis": "idb",
}

# The project table: its row is its own project, read by id; the caller decides which project it
# may see (tools/experiment.py). A table with a nullable project (lesson, cost_entry, budget,
# quarantine_item) is read by project like any other, so a row of no project is not returned here.
_UNSCOPED = {"project"}

# A table whose key is the pair (fingerprint, scope_key): it has no id column, so insert gives
# its rows none and names the row "fingerprint:scope_key" in the audit entry. It is written
# here and read by lessons.py with its own SQL, never through get or select.
_KEYED_BY_PAIR = frozenset({"lesson_tombstone"})

# Values travel as parameters; table and column names cannot, so they are checked here before
# they go into SQL, whoever the caller is: a table the store knows, a column a plain identifier.
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ORDER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?: (?:asc|desc|ASC|DESC))?")


def _known(table: str) -> None:
    if table not in _PREFIX and table not in _KEYED_BY_PAIR:
        raise ValueError(f"unknown table: {table}")


def _columns(names) -> None:
    for name in names:
        if not isinstance(name, str) or not _IDENTIFIER.fullmatch(name):
            raise ValueError(f"invalid column name: {name!r}")

# The state a row is born in, and the columns only the deciding step writes.
_BORN = {
    "approval": ("state", "waiting", ("decided_by", "decided_at", "review_seconds"),
                 "an approval is born waiting; only a human decision moves it"),
    "lesson": ("status", "proposed", ("decided_by", "decided_at"),
               "a lesson is born proposed; only a human decides it"),
}


def _check_born(table: str, row: dict, prov: Provenance) -> None:
    """Refuse a row that arrives with an outcome its own step did not write."""
    if table in _BORN:
        column, first, outcome, message = _BORN[table]
        if row.get(column, first) != first or any(row.get(name) is not None for name in outcome):
            raise PermissionDenied(f"{message} ({prov.actor})")
    elif table == "claim" and prov.kind == "agent" and row.get("assessment", "proposed") != "proposed":
        raise PermissionDenied(f"a claim written by an agent is born proposed; the judge assesses it ({prov.actor})")


def new_row_id(table: str) -> str:
    """A new id for a row of ``table``, for a caller that names a file or a folder by it before the insert.

    The caller passes it to ``insert`` as the row's ``id``; ``insert`` mints one the same way when none is given.
    """
    _known(table)
    return new_id(_PREFIX[table])


def insert(db: Database, table: str, row: dict, prov: Provenance, *, audit_action: str | None = None) -> str:
    """Insert one row with provenance. Returns the row id.

    The actor must be allowed to write the table and, when an agent writes an artifact, its
    kind (``provenance.check_artifact_kind``).
    """
    prov.validate()
    check_write(prov.actor, table)
    _known(table)
    _columns(row)
    if table == "artifact":
        check_artifact_kind(prov.actor, row.get("kind"))
    _check_born(table, row, prov)
    data = dict(row)
    if table not in _KEYED_BY_PAIR:
        data.setdefault("id", new_row_id(table))
    data.update(prov.columns())
    for key, value in list(data.items()):
        if isinstance(value, (dict, list)):
            data[key] = json.dumps(value, sort_keys=True, ensure_ascii=False)
        elif isinstance(value, bool):
            data[key] = int(value)
    columns = ", ".join(data)
    marks = ", ".join("?" for _ in data)
    # A row of a table in _KEYED_BY_PAIR has no id: its audit entry names it by its pair.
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
    """Fetch one row. ``project_id`` is mandatory for project-scoped tables.

    An agent gets only the rows of the table it may see (``provenance.agent_rows``): a lesson
    no human approved is not there for it.
    """
    check_read(actor, table)
    _known(table)
    if table in _UNSCOPED:
        return db.one(f"SELECT * FROM {table} WHERE id = ?", (row_id,))  # nosec B608
    if not project_id:
        raise ValueError("project_id is required: reads never cross projects")
    rule = agent_rows(actor, table)
    return db.one(
        f"SELECT * FROM {table} WHERE id = ? AND project_id = ?"  # nosec B608
        + (f" AND {rule}" if rule else ""), (row_id, project_id)
    )


def select(
    db: Database, table: str, *, project_id: str, actor: str, where: dict[str, Any] | None = None,
    order_by: str = "created_at",
) -> list[dict]:
    """List rows of one project. There is no way to ask for 'all projects' here.

    An agent lists only the rows of the table it may see, as ``get`` gives them.
    """
    check_read(actor, table)
    _known(table)
    if not project_id:
        raise ValueError("project_id is required: reads never cross projects")
    if not isinstance(order_by, str) or not _ORDER.fullmatch(order_by):
        raise ValueError(f"invalid order_by: {order_by!r} (a column, then optionally asc or desc)")
    clauses, params = ["project_id = ?"], [project_id]
    rule = agent_rows(actor, table)
    if rule:
        clauses.append(f"({rule})")
    _columns(where or {})
    for key, value in (where or {}).items():
        clauses.append(f"{key} = ?")
        params.append(value)
    sql = f"SELECT * FROM {table} WHERE {' AND '.join(clauses)} ORDER BY {order_by}"  # nosec B608
    return db.query(sql, params)


def project_name(body: dict) -> str:
    """The name of the project a protocol's records go to (ADR-061).

    One article is one project, named by the id of its charter. A protocol that names its article
    (`article`) belongs to that project; one that names none is its own project, named by its `id`.
    The `id` stays the protocol's own name either way: the keys of a study's runs and the subject
    of a signature are made from it, so two protocols of one article do not meet.
    """
    return body.get("article") or body["id"]


def ensure_project(db: Database, name: str, prov: Provenance) -> str:
    """The id of the project of this name, made now if there is none."""
    existing = db.one("SELECT id FROM project WHERE name = ?", (name,))
    if existing:
        return existing["id"]
    return insert(db, "project", {"name": name}, prov)


def get_or_create(db: Database, table: str, match: dict, row: dict, prov: Provenance) -> str:
    """The id of the row whose ``match`` columns hold these values, made now if there is none.

    A new row is ``match`` and ``row`` together, written through ``insert``. The look and the
    insert are two steps: the caller's transaction, not this function, is what keeps two
    writers from making the row twice.
    """
    _known(table)
    _columns(match)
    clauses = " AND ".join(f"{name} = ?" for name in match)
    found = db.one(f"SELECT id FROM {table} WHERE {clauses}", list(match.values()))  # nosec B608 - checked names
    return found["id"] if found else insert(db, table, {**match, **row}, prov)
