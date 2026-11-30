"""Governed lessons (procedural memory).

A lesson has a scope, conditions of application, evidence, a version and can
be revoked. It only becomes usable after a human approves it. A rejected or
revoked lesson leaves a tombstone, so it cannot return as a copy, a summary
or a paraphrase. Contradictions are flagged and both sides are withheld until
a human resolves them: recency and similarity never decide.
"""

from __future__ import annotations

import json
import re

from . import audit, store
from .db import Database
from .hashing import sha256_bytes
from .ids import utcnow
from .provenance import Provenance, check_read

_WORD = re.compile(r"[a-z0-9áàâãéêíóôõúüç]+")
_STOP = frozenset(
    ["a", "o", "os", "as", "um", "uma", "de", "do", "da", "dos", "das", "e", "em", "no", "na", "nos", "nas", "para", "por", "com", "que", "se", "ao", "aos", "the", "an", "of", "and", "in", "on", "to", "for", "with", "that", "is", "are", "be", "it", "this", "as", "at", "by", "or"]
)
RESEMBLANCE_THRESHOLD = 0.6


class LessonError(RuntimeError):
    pass


class RejectedLesson(LessonError):
    """The proposal repeats or resembles a lesson a human already rejected or revoked."""


def tokens(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


def fingerprint(text: str) -> str:
    return sha256_bytes(" ".join(tokens(text)).encode("utf-8"))


def _jaccard(a: set, b: set) -> float:
    return 0.0 if not a or not b else len(a & b) / len(a | b)


def _check_tombstones(db: Database, text: str, scope: str, project_id: str | None, reopen_decision_id: str | None) -> None:
    """Refuse a proposal that repeats or resembles a rejected or revoked lesson.

    A global proposal is checked against every tombstone: a lesson rejected
    inside one project must not re-enter through the global scope. A project
    proposal is checked against global tombstones and its own project's.
    """
    mine = set(tokens(text))
    digest = fingerprint(text)
    if scope == "global":
        stones = db.query("SELECT * FROM lesson_tombstone")
    else:
        stones = db.query("SELECT * FROM lesson_tombstone WHERE scope_key IN (?, ?)", ("global", project_id))
    for stone in stones:
        similarity = 1.0 if stone["fingerprint"] == digest else _jaccard(mine, set(json.loads(stone["tokens_json"])))
        if similarity < RESEMBLANCE_THRESHOLD:
            continue
        if reopen_decision_id and db.one(
            "SELECT id FROM decision WHERE id = ? AND subject_type = 'lesson' AND subject_id = ? "
            "AND verdict = 'approved'", (reopen_decision_id, stone["lesson_id"]),
        ):
            continue
        raise RejectedLesson(
            f"this text matches lesson {stone['lesson_id']} (similarity {similarity:.2f}), which a human "
            "rejected or revoked. Only a human decision that reopens that lesson lets it be proposed again."
        )


def propose(
    db: Database, *, scope: str, text: str, conditions: str, evidence: list[dict], prov: Provenance,
    project_id: str | None = None, supersedes_id: str | None = None, reopen_decision_id: str | None = None,
) -> str:
    """Propose a lesson. It stays invisible to agents until a human approves it."""
    if scope not in ("project", "global"):
        raise LessonError("scope must be 'project' or 'global'")
    if scope == "project" and not project_id:
        raise LessonError("a project lesson needs a project id")
    if not text.strip() or not conditions.strip():
        raise LessonError("a lesson needs a text and its conditions of application")
    if not evidence:
        raise LessonError("a lesson needs evidence: at least one reference to a metric, artifact or claim")
    for ref in evidence:
        table, row_id = ref.get("type"), ref.get("id")
        if table not in ("metric", "artifact", "claim", "analysis"):
            raise LessonError(f"evidence type '{table}' is not accepted")
        if db.one(f"SELECT id FROM {table} WHERE id = ?", (row_id,)) is None:  # nosec B608
            raise LessonError(f"evidence {table}:{row_id} does not exist")
    with db.tx():
        _check_tombstones(db, text, scope, project_id, reopen_decision_id)
        version = 1
        if supersedes_id:
            previous = db.one("SELECT version FROM lesson WHERE id = ?", (supersedes_id,))
            if previous is None:
                raise LessonError("superseded lesson not found")
            version = previous["version"] + 1
        return store.insert(db, "lesson", {
            "scope": scope, "project_id": project_id, "text": text, "conditions": conditions,
            "evidence_json": evidence, "version": version, "status": "proposed",
            "fingerprint": fingerprint(text), "supersedes_id": supersedes_id,
        }, prov)


def _tombstone(db: Database, lesson: dict, prov: Provenance) -> None:
    key = "global" if lesson["scope"] == "global" else lesson["project_id"]
    if db.one("SELECT 1 AS x FROM lesson_tombstone WHERE fingerprint = ? AND scope_key = ?", (lesson["fingerprint"], key)):
        return
    store.insert(db, "lesson_tombstone", {"fingerprint": lesson["fingerprint"], "scope_key": key,
                                          "lesson_id": lesson["id"], "tokens_json": sorted(set(tokens(lesson["text"])))}, prov)


def _set_status(db: Database, lesson_id: str, status: str, prov: Provenance, reason: str | None) -> dict:
    if not prov.actor.startswith("human:"):
        raise LessonError("only a human approves, rejects or revokes a lesson")
    lesson = db.one("SELECT * FROM lesson WHERE id = ?", (lesson_id,))
    if lesson is None:
        raise LessonError(f"lesson {lesson_id} not found")
    allowed = {"proposed": {"approved", "rejected"}, "approved": {"revoked"}}
    if status not in allowed.get(lesson["status"], set()):
        raise LessonError(f"lesson is '{lesson['status']}': cannot become '{status}'")
    db.execute("UPDATE lesson SET status = ?, decided_by = ?, decided_at = ?, status_reason = ? WHERE id = ?",
               (status, prov.actor, utcnow(), reason, lesson_id))
    store.insert(db, "decision", {
        "project_id": lesson["project_id"] or _any_project(db), "subject_type": "lesson", "subject_id": lesson_id,
        "subject_sha256": lesson["fingerprint"], "verdict": "approved" if status == "approved" else "rejected",
        "rationale": reason,
    }, prov, audit_action=f"lesson:{status}")
    return lesson


def _any_project(db: Database) -> str:
    row = db.one("SELECT id FROM project ORDER BY created_at, id LIMIT 1")
    if row is None:
        raise LessonError("no project exists to attach the decision to")
    return row["id"]


def decide(db: Database, lesson_id: str, verdict: str, prov: Provenance, reason: str | None = None) -> None:
    """Gate 5. 'approved' makes the lesson usable; 'rejected' buries it."""
    if verdict not in ("approved", "rejected"):
        raise LessonError("verdict must be 'approved' or 'rejected'")
    with db.tx():
        lesson = _set_status(db, lesson_id, verdict, prov, reason)
        if verdict == "rejected":
            _tombstone(db, lesson, prov)
        elif lesson["supersedes_id"]:
            db.execute("UPDATE lesson SET status = 'revoked', status_reason = ? WHERE id = ? AND status = 'approved'",
                       (f"superseded by {lesson_id}", lesson["supersedes_id"]))


def revoke(db: Database, lesson_id: str, prov: Provenance, reason: str) -> None:
    if not reason.strip():
        raise LessonError("revoking a lesson needs a reason")
    with db.tx():
        lesson = _set_status(db, lesson_id, "revoked", prov, reason)
        _tombstone(db, lesson, prov)


def declare_conflict(db: Database, lesson_a: str, lesson_b: str, prov: Provenance, note: str = "") -> None:
    """Two lessons contradict each other. Both are withheld until a human resolves it."""
    prov.validate()
    with db.tx():
        for lesson_id in (lesson_a, lesson_b):
            if not db.execute("UPDATE lesson SET in_conflict = 1 WHERE id = ?", (lesson_id,)):
                raise LessonError(f"lesson {lesson_id} not found")
        audit.append(db, actor=prov.actor, action="lesson:conflict", subject_type="lesson", subject_id=lesson_a,
                     details={"with": lesson_b, "note": note})


def resolve_conflict(db: Database, keep: str, revoke_id: str, prov: Provenance, reason: str) -> None:
    """A human picks which lesson stands. Nothing else resolves a contradiction."""
    if not prov.actor.startswith("human:"):
        raise LessonError("only a human resolves a contradiction between lessons")
    with db.tx():
        revoke(db, revoke_id, prov, reason)
        db.execute("UPDATE lesson SET in_conflict = 0 WHERE id IN (?, ?)", (keep, revoke_id))


def applicable(db: Database, project_id: str, actor: str) -> list[dict]:
    """The only way lessons reach an agent: approved, not in conflict, global or of this project."""
    check_read(actor, "lesson")
    return db.query(
        "SELECT id, scope, text, conditions, version FROM lesson WHERE status = 'approved' AND in_conflict = 0 "
        "AND (scope = 'global' OR project_id = ?) ORDER BY created_at, id", (project_id,),
    )
