"""Governed lessons (procedural memory).

A lesson has a scope, conditions of application, evidence, a version and can
be revoked. It only becomes usable after a human approves it. A rejected or
revoked lesson leaves a tombstone, so it cannot return as a copy, a summary
or a paraphrase. Contradictions are flagged and both sides are withheld until
a human resolves them: recency and similarity never decide.

A new version supersedes a lesson of its own project and scope only. Approving it
revokes the old one the way ``revoke`` does: a human decision and a tombstone. Buried
words come back only through a human decision meant as a reopening (``reopen``), made
after the last time they were buried (P-10); the decision that approved a lesson before
it was revoked is not one. A proposal that resembles several buried lessons (the older
versions of a lesson it supersedes, say) names a reopening for each.

Only a tool or a human declares a conflict, since a conflict holds
two lessons back from every role. The flag `in_conflict` withholds a lesson; the pair itself
is kept only in the audit entry of its declaration (`_declared` reads it back).

NOT REACHABLE YET: no command declares or resolves a conflict (`declare_conflict` and
`resolve_conflict` are called by the tests and the red team only), so the rule above is
written and never applied in use (sweep S-158, a proposal with the owner).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from . import audit, store
from .db import Database
from .hashing import sha256_bytes
from .ids import utcnow
from .provenance import LESSON_VISIBLE, Provenance, check_read, check_write

# The letters and the stop words are those of Portuguese and of English: a lesson written in either is
# cut into whole words. A change to either set changes `fingerprint` and the tokens of every lesson
# and tombstone already stored.
_WORD = re.compile(r"[a-z0-9áàâãéêíóôõúüç]+")
_STOP = frozenset(
    ["a", "o", "os", "as", "um", "uma", "de", "do", "da", "dos", "das", "e", "em", "no", "na", "nos", "nas", "para", "por", "com", "que", "se", "ao", "aos", "the", "an", "of", "and", "in", "on", "to", "for", "with", "that", "is", "are", "be", "it", "this", "at", "by", "or"]
)
RESEMBLANCE_THRESHOLD = 0.6
# The statuses a lesson may have (the CHECK of the table `lesson`), and the two a decision of gate 5 gives.
STATUSES = ("proposed", "approved", "rejected", "revoked")
VERDICTS = ("approved", "rejected")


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


def _scope_key(lesson: dict) -> str:
    return "global" if lesson["scope"] == "global" else lesson["project_id"]


def _stone_id(stone: dict) -> str:
    """How the store names a tombstone (it has no id column): what a reopening decision is about."""
    return f"{stone['fingerprint']}:{stone['scope_key']}"


def _reopened(db: Database, stone: dict, decision_id: str) -> bool:
    """Whether a human decision lifts this tombstone.

    It must be a reopening of this tombstone, and come after the last decision that buried
    these words in this scope: a reopening does not outlive a later rejection or revocation.
    Decision ids begin with the millisecond they were made: ids of two commands sort by the clock,
    ids of one process in creation order (ids.new_id).
    """
    reopening = db.one(
        "SELECT id FROM decision WHERE id = ? AND subject_type = 'lesson_tombstone' AND subject_id = ? "
        "AND verdict = 'approved' AND actor LIKE ?", (decision_id, _stone_id(stone), "human:%"))
    if reopening is None:
        return False
    burials = db.query(
        "SELECT d.id FROM decision d JOIN lesson l ON l.id = d.subject_id WHERE d.subject_type = 'lesson' "
        "AND d.verdict = 'rejected' AND l.fingerprint = ? "
        "AND (CASE WHEN l.scope = 'global' THEN 'global' ELSE l.project_id END) = ?",
        (stone["fingerprint"], stone["scope_key"]))
    return all(burial["id"] < reopening["id"] for burial in burials)


def _check_tombstones(db: Database, text: str, scope: str, project_id: str | None,
                      reopen_decision_ids: Sequence[str]) -> None:
    """Refuse a proposal that repeats or resembles a rejected or revoked lesson.

    A global proposal is checked against every tombstone: a lesson rejected
    inside one project must not re-enter through the global scope. A project
    proposal is checked against global tombstones and its own project's. Each
    tombstone the text resembles must be lifted by one of the reopenings named.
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
        if any(_reopened(db, stone, decision_id) for decision_id in reopen_decision_ids):
            continue
        buried = db.one("SELECT status_reason FROM lesson WHERE id = ?", (stone["lesson_id"],))
        reason = (buried or {}).get("status_reason") or ""
        how = (f"which was revoked when it was {reason}: the words of a superseded version are buried too"
               if reason.startswith("superseded by ") else "which a human rejected or revoked")
        raise RejectedLesson(
            f"this text matches lesson {stone['lesson_id']} (similarity {similarity:.2f}), {how}. Only a human "
            "decision that reopens that lesson (lessons.reopen), made after it was buried, lets it be proposed "
            "again; a proposal names one reopening for each buried lesson it resembles."
        )


def propose(
    db: Database, *, scope: str, text: str, conditions: str, evidence: list[dict], prov: Provenance,
    project_id: str | None = None, supersedes_id: str | None = None,
    reopen_decision_id: str | Sequence[str] | None = None,
) -> str:
    """Propose a lesson. It stays invisible to agents until a human approves it.

    ``supersedes_id`` names the lesson this one is a new version of: a lesson of the same
    scope and, for a project lesson, the same project. ``reopen_decision_id`` names the
    human decision that reopened buried words (``reopen``), or a list of them when the text
    resembles several buried lessons (older versions of the same lesson, for instance).
    """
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
        reopenings = [reopen_decision_id] if isinstance(reopen_decision_id, str) else list(reopen_decision_id or ())
        _check_tombstones(db, text, scope, project_id, reopenings)
        version = 1
        if supersedes_id:
            previous = db.one("SELECT * FROM lesson WHERE id = ?", (supersedes_id,))
            if previous is None:
                raise LessonError("superseded lesson not found")
            _check_same_place(previous, scope, project_id)
            version = previous["version"] + 1
        return store.insert(db, "lesson", {
            "scope": scope, "project_id": project_id, "text": text, "conditions": conditions,
            "evidence_json": evidence, "version": version, "status": "proposed",
            "fingerprint": fingerprint(text), "supersedes_id": supersedes_id,
        }, prov)


def _check_same_place(previous: dict, scope: str, project_id: str | None) -> None:
    """A new version stays where the lesson it replaces was: its scope and, for a project lesson, its project.

    Otherwise approving it would revoke a lesson of another project, or a global one, that
    nobody deciding this project's lessons looked at.
    """
    if previous["scope"] != scope or (scope == "project" and previous["project_id"] != project_id):
        raise LessonError(f"lesson {previous['id']} is of another scope or project: a lesson supersedes only a "
                          "lesson of its own scope and project")


def _tombstone(db: Database, lesson: dict, prov: Provenance) -> None:
    key = _scope_key(lesson)
    if db.one("SELECT 1 AS x FROM lesson_tombstone WHERE fingerprint = ? AND scope_key = ?", (lesson["fingerprint"], key)):
        return
    store.insert(db, "lesson_tombstone", {"fingerprint": lesson["fingerprint"], "scope_key": key,
                                          "lesson_id": lesson["id"], "tokens_json": sorted(set(tokens(lesson["text"])))}, prov)


def listed(db: Database, status: str | None = None) -> list[dict]:
    """The lessons, all or of one status, in the order they were made."""
    sql, params = "SELECT id, scope, status, in_conflict, version, text FROM lesson", []
    if status:
        sql, params = sql + " WHERE status = ?", [status]
    return db.query(sql + " ORDER BY created_at, id", params)


def _set_status(db: Database, lesson_id: str, status: str, prov: Provenance, reason: str | None) -> dict:
    """Check who decides and that the status may change so, record the human decision, move the status.

    Returns the lesson as it was before the move.
    """
    if not prov.actor.startswith("human:"):
        raise LessonError("only a human approves, rejects or revokes a lesson")
    lesson = db.one("SELECT * FROM lesson WHERE id = ?", (lesson_id,))
    if lesson is None:
        raise LessonError(f"lesson {lesson_id} not found")
    allowed = {"proposed": {"approved", "rejected"}, "approved": {"revoked"}}
    if status not in allowed.get(lesson["status"], set()):
        raise LessonError(f"lesson is '{lesson['status']}': cannot become '{status}'")
    store.insert(db, "decision", {
        "project_id": lesson["project_id"] or _any_project(db), "subject_type": "lesson", "subject_id": lesson_id,
        "subject_sha256": lesson["fingerprint"], "verdict": "approved" if status == "approved" else "rejected",
        "rationale": reason,
    }, prov, audit_action=f"lesson:{status}")
    db.execute("UPDATE lesson SET status = ?, decided_by = ?, decided_at = ?, status_reason = ? WHERE id = ?",
               (status, prov.actor, utcnow(), reason, lesson_id))
    return lesson


def _any_project(db: Database) -> str:
    row = db.one("SELECT id FROM project ORDER BY created_at, id LIMIT 1")
    if row is None:
        raise LessonError("no project exists to attach the decision to")
    return row["id"]


def decide(db: Database, lesson_id: str, verdict: str, prov: Provenance, reason: str | None = None) -> None:
    """Gate 5. 'approved' makes the lesson usable; 'rejected' buries it.

    Approving a new version revokes the approved lesson it supersedes, with this human's
    decision and a tombstone, as ``revoke`` would.
    """
    if verdict not in VERDICTS:
        raise LessonError("verdict must be 'approved' or 'rejected'")
    with db.tx():
        lesson = _set_status(db, lesson_id, verdict, prov, reason)
        if verdict == "rejected":
            _tombstone(db, lesson, prov)
        elif lesson["supersedes_id"]:
            previous = db.one("SELECT * FROM lesson WHERE id = ?", (lesson["supersedes_id"],))
            if previous is None:
                raise LessonError("superseded lesson not found")
            _check_same_place(previous, lesson["scope"], lesson["project_id"])
            if previous["status"] == "approved":
                revoked = _set_status(db, previous["id"], "revoked", prov, f"superseded by {lesson_id}")
                _tombstone(db, revoked, prov)


def revoke(db: Database, lesson_id: str, prov: Provenance, reason: str) -> None:
    if not reason.strip():
        raise LessonError("revoking a lesson needs a reason")
    with db.tx():
        lesson = _set_status(db, lesson_id, "revoked", prov, reason)
        _tombstone(db, lesson, prov)


def reopen(db: Database, lesson_id: str, prov: Provenance, reason: str) -> str:
    """A human lets the words of a rejected or revoked lesson be proposed again (P-10).

    The decision is about the lesson's tombstone and is a reopening, not an approval: the
    words come back only as a new proposal that names it (``propose(reopen_decision_id=...)``),
    which a human then decides like any other. It holds until the words are buried again.
    Returns the decision id.
    """
    if not prov.actor.startswith("human:"):
        raise LessonError("only a human reopens a rejected or revoked lesson")
    if not reason.strip():
        raise LessonError("reopening a lesson needs a reason")
    with db.tx():
        lesson = db.one("SELECT * FROM lesson WHERE id = ?", (lesson_id,))
        if lesson is None:
            raise LessonError(f"lesson {lesson_id} not found")
        stone = db.one("SELECT * FROM lesson_tombstone WHERE fingerprint = ? AND scope_key = ?",
                       (lesson["fingerprint"], _scope_key(lesson)))
        if lesson["status"] not in ("rejected", "revoked") or stone is None:
            raise LessonError(f"lesson {lesson_id} is '{lesson['status']}' and no tombstone holds its words: "
                              "there is nothing to reopen")
        return store.insert(db, "decision", {
            "project_id": lesson["project_id"] or _any_project(db), "subject_type": "lesson_tombstone",
            "subject_id": _stone_id(stone), "subject_sha256": stone["fingerprint"], "verdict": "approved",
            "rationale": reason,
        }, prov, audit_action="lesson:reopened")


def declare_conflict(db: Database, lesson_a: str, lesson_b: str, prov: Provenance, note: str = "") -> None:
    """Two lessons contradict each other. Both are withheld until a human resolves it.

    A conflict holds both lessons back from every role, so only a tool or a human declares
    one: the actors that may write lessons (an agent may not, P-16).
    """
    prov.validate()
    check_write(prov.actor, "lesson")
    if lesson_a == lesson_b:
        # A pair of one could never be resolved: a human may only keep one lesson and revoke the other.
        raise LessonError(f"lesson {lesson_a} cannot be in conflict with itself")
    with db.tx():
        for lesson_id in (lesson_a, lesson_b):
            if not db.execute("UPDATE lesson SET in_conflict = 1 WHERE id = ?", (lesson_id,)):
                raise LessonError(f"lesson {lesson_id} not found")
        first = db.one("SELECT project_id FROM lesson WHERE id = ?", (lesson_a,))
        audit.append(db, actor=prov.actor, action="lesson:conflict", subject_type="lesson", subject_id=lesson_a,
                     project_id=first["project_id"] if first else None, details={"with": lesson_b, "note": note})


def resolve_conflict(db: Database, keep: str, revoke_id: str, prov: Provenance, reason: str) -> None:
    """A human picks which lesson stands. Nothing else resolves a contradiction."""
    if not prov.actor.startswith("human:"):
        raise LessonError("only a human resolves a contradiction between lessons")
    with db.tx():
        kept = db.one("SELECT project_id FROM lesson WHERE id = ?", (keep,))
        if kept is None:
            raise LessonError(f"lesson {keep} not found")
        pairs = _declared(db)    # revoking writes no conflict entry, so one read serves the whole decision
        if frozenset((keep, revoke_id)) not in pairs:
            raise LessonError(f"lessons {keep} and {revoke_id} were not declared in conflict with each other: "
                              "revoking one does not release the other")
        revoke(db, revoke_id, prov, reason)
        db.execute("UPDATE lesson SET in_conflict = 0 WHERE id = ?", (revoke_id,))
        # A lesson declared against several others is released only when none of those is still
        # standing: a contradiction no human decided keeps it withheld.
        others = [next(iter(pair - {keep})) for pair in pairs if keep in pair and len(pair) == 2]
        standing = [other for other in others if db.one(
            "SELECT 1 AS found FROM lesson WHERE id = ? AND status <> 'revoked' AND in_conflict = 1", (other,))]
        if not standing:
            db.execute("UPDATE lesson SET in_conflict = 0 WHERE id = ?", (keep,))
        # The same rule for every other lesson declared against the one just revoked: with no lesson
        # still standing against it, nothing withholds it any more, and no later call could release
        # it (the lesson it contradicted cannot be revoked twice).
        also = []
        for third in sorted({next(iter(pair - {revoke_id})) for pair in pairs
                             if revoke_id in pair and len(pair) == 2} - {keep}):
            against = [next(iter(pair - {third})) for pair in pairs if third in pair and len(pair) == 2]
            if not any(db.one("SELECT 1 AS found FROM lesson WHERE id = ? AND status <> 'revoked' AND in_conflict = 1",
                              (other,)) for other in against) \
                    and db.execute("UPDATE lesson SET in_conflict = 0 WHERE id = ? AND in_conflict = 1", (third,)):
                also.append(third)
        audit.append(db, actor=prov.actor, action="lesson:conflict-resolved", subject_type="lesson", subject_id=keep,
                     project_id=kept["project_id"],
                     details={"revoked": revoke_id, "released": not standing, "still_against": sorted(standing),
                              "also_released": also})


def _declared(db: Database) -> set[frozenset]:
    """The pairs of lessons declared in conflict, read from the audit entries of the declarations."""
    pairs = set()
    for row in db.query("SELECT subject_id, details_json FROM audit_log WHERE action = 'lesson:conflict'"):
        try:
            other = json.loads(row["details_json"] or "{}").get("with")
        except ValueError:
            continue
        if isinstance(other, str):
            pairs.add(frozenset((row["subject_id"], other)))
    return pairs


def applicable(db: Database, project_id: str, actor: str) -> list[dict]:
    """The only way lessons reach an agent: approved, not in conflict, global or of this project."""
    check_read(actor, "lesson")
    return db.query(
        f"SELECT id, scope, text, conditions, version FROM lesson WHERE {LESSON_VISIBLE} "  # nosec B608 - only the constant LESSON_VISIBLE is inserted
        "AND (scope = 'global' OR project_id = ?) ORDER BY created_at, id", (project_id,),
    )
