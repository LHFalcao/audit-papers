"""Append-only, hash-chained audit log.

Entries hold references, hashes and short redacted words: a text longer than ``MAX_STRING``, or a
list of more than 20 items, is kept as its length and hash. Each entry commits
to the previous one, so removing or editing an entry that has others after it
breaks the chain and ``verify`` reports where.

The chain has no key and no anchor outside the table. A log cut at the end, an
empty log, or a log whose hashes were all computed again after an edit still
verifies: that takes dropping the guards of the table, which someone with the
database file can do. ``head`` gives the number of entries and the hash of the
last one; a copy of it kept outside the database shows such a log when the two
are compared later. Where that copy is kept is not decided here.
"""

from __future__ import annotations

import json
from typing import Any

from .db import Database
from .hashing import canonical_json, sha256_bytes
from .ids import utcnow
from .security.redact import READ_PAST_CUT, redact, sensitive_field

GENESIS = "0" * 64
# A text of up to this many characters is kept as words (redacted); a longer one as its length
# and hash. Code that writes a reason meant to be read here cuts it with `as_words`.
MAX_STRING = 160


_MARK = "[REDACTED"                # how the mark a redaction leaves begins: [REDACTED] or [REDACTED:<rule>]


def as_words(said: str, limit: int | None = None) -> str:
    """``said`` as the audit log keeps it in words: redacted first, then cut to `MAX_STRING`.

    In that order (security/redact.py): a secret the cut falls in is too short to be recognized once
    cut, and its first characters would stay in the log. A cut that falls inside the mark a redaction
    left drops the mark too: the log redacts again what it is given, and half a mark after the name
    of a credential would be marked again, longer than the log keeps as words. A text that fits is
    kept whole, whatever it ends in.
    """
    limit = MAX_STRING if limit is None else limit
    full = redact(said[:limit + READ_PAST_CUT])[0]   # read past the cut, as redact_and_cut does
    cut = full[:limit]
    if len(full) <= limit:
        return cut
    mark = cut.rfind("[")
    left = cut[mark:] if mark >= 0 else ""
    half = "]" not in left and (left.startswith(_MARK) or _MARK.startswith(left))
    return cut[:mark].rstrip() if left and half else cut


def _minimize(value: Any) -> Any:
    """Keep the log small and free of raw content and secrets."""
    if isinstance(value, dict):
        return {redact(str(k))[0]: "[REDACTED]" if sensitive_field(str(k)) else _minimize(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) > 20:
            return {"items": len(value), "sha256": sha256_bytes(canonical_json(list(value)).encode())}
        return [_minimize(v) for v in value]
    if isinstance(value, str):
        clean, _ = redact(value)
        if len(clean) > MAX_STRING:
            return {"chars": len(value), "sha256": sha256_bytes(value.encode("utf-8"))}
        return clean
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(type(value).__name__)


def _entry_hash(prev_hash: str, body: dict) -> str:
    return sha256_bytes((prev_hash + canonical_json(body)).encode("utf-8"))


def append(
    db: Database,
    *,
    actor: str,
    action: str,
    subject_type: str,
    subject_id: str,
    project_id: str | None = None,
    details: dict | None = None,
) -> int:
    """Append one entry. Call inside the same transaction as the change it records."""
    with db.tx():
        if db.dialect == "postgres":
            db.execute("LOCK TABLE audit_log IN SHARE ROW EXCLUSIVE MODE")
        last = db.one("SELECT seq, entry_hash FROM audit_log ORDER BY seq DESC LIMIT 1")
        seq = (last["seq"] + 1) if last else 1
        prev_hash = last["entry_hash"] if last else GENESIS
        details_json = canonical_json(_minimize(details or {}))
        body = {
            "seq": seq,
            "ts": utcnow(),
            "actor": actor,
            "action": action,
            "subject_type": subject_type,
            "subject_id": subject_id,
            "project_id": project_id,
            "details_json": details_json,
        }
        db.execute(
            "INSERT INTO audit_log (seq, ts, actor, action, subject_type, subject_id, project_id,"
            " details_json, prev_hash, entry_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                seq, body["ts"], actor, action, subject_type, subject_id, project_id,
                details_json, prev_hash, _entry_hash(prev_hash, body),
            ),
        )
        return seq


def verify(db: Database) -> tuple[bool, int | None]:
    """Recompute the chain. Returns (ok, first broken seq or None)."""
    prev_hash = GENESIS
    expected_seq = 1
    for row in db.query("SELECT * FROM audit_log ORDER BY seq"):
        body = {
            "seq": row["seq"],
            "ts": row["ts"],
            "actor": row["actor"],
            "action": row["action"],
            "subject_type": row["subject_type"],
            "subject_id": row["subject_id"],
            "project_id": row["project_id"],
            "details_json": row["details_json"],
        }
        if (
            row["seq"] != expected_seq
            or row["prev_hash"] != prev_hash
            or row["entry_hash"] != _entry_hash(prev_hash, body)
        ):
            return False, row["seq"]
        prev_hash = row["entry_hash"]
        expected_seq += 1
    return True, None


def head(db: Database) -> dict:
    """What the log holds now: the number of entries, the last seq and the hash of the last entry.

    An empty log has the genesis hash. ``verify`` cannot see a log cut at the end, emptied
    or chained again; this value, kept outside the database and compared later, can.
    """
    count = db.one("SELECT COUNT(*) AS n FROM audit_log")["n"]
    last = db.one("SELECT seq, entry_hash FROM audit_log ORDER BY seq DESC LIMIT 1")
    return {"entries": count, "last_seq": last["seq"] if last else 0,
            "head": last["entry_hash"] if last else GENESIS}


def tail(db: Database, limit: int = 20) -> list[dict]:
    """The last ``limit`` entries, newest first, each with its ``details`` read back as a dict."""
    rows = db.query("SELECT * FROM audit_log ORDER BY seq DESC LIMIT ?", (limit,))
    for row in rows:
        row["details"] = json.loads(row.pop("details_json"))
    return rows
