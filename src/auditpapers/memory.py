"""Memory facade: episodic, semantic and procedural layers over the store.

  episodic    literal, dated observations (append-only) and the project timeline
  semantic    typed relations over a closed vocabulary: generated, uses, supports, contradicts
  procedural  approved lessons (see lessons.py)

Reads are always scoped to one project. Agent context is assembled from
approved material only and is cut to a token budget.
"""

from __future__ import annotations

import json

from . import lessons, store
from .db import Database
from .provenance import Provenance, check_read

PREDICATES = ("generated", "uses", "supports", "contradicts")


def observe(db: Database, project_id: str, text: str, prov: Provenance, observed_at: str | None = None) -> str:
    """Record a literal observation. It is never edited or deleted afterwards."""
    if not text.strip():
        raise ValueError("empty observation")
    return store.insert(db, "observation", {"project_id": project_id, "text": text,
                                            "observed_at": observed_at or prov.at}, prov)


def consolidate(db: Database, project_id: str, summary: str, observation_ids: list[str], prov: Provenance) -> str:
    """Summarize observations. The originals stay; the summary points at them."""
    if not observation_ids:
        raise ValueError("a consolidation must cite the observations it summarizes")
    found = db.query(
        f"SELECT id FROM observation WHERE project_id = ? AND id IN ({','.join('?' for _ in observation_ids)})",  # nosec B608
        [project_id, *observation_ids],
    )
    if len(found) != len(set(observation_ids)):
        raise ValueError("a cited observation does not exist in this project")
    return store.insert(db, "consolidation", {"project_id": project_id, "summary": summary,
                                              "observation_ids_json": sorted(set(observation_ids))}, prov)


def link(db: Database, project_id: str, src: tuple[str, str], predicate: str, dst: tuple[str, str],
         prov: Provenance) -> str:
    if predicate not in PREDICATES:
        raise ValueError(f"predicate must be one of {PREDICATES}")
    return store.insert(db, "relation", {"project_id": project_id, "src_type": src[0], "src_id": src[1],
                                         "predicate": predicate, "dst_type": dst[0], "dst_id": dst[1]}, prov)


def timeline(db: Database, project_id: str, actor: str = "human:owner", limit: int = 100) -> list[dict]:
    """What happened in a project, newest first, from the append-only records."""
    check_read(actor, "observation")
    return db.query(
        "SELECT 'observation' AS kind, id, observed_at AS at, actor, text AS summary FROM observation WHERE project_id = ? "
        "UNION ALL SELECT 'decision', id, created_at, actor, verdict || ' ' || subject_type || ':' || subject_id "
        "FROM decision WHERE project_id = ? "
        "UNION ALL SELECT 'run', id, started_at, actor, status FROM run WHERE project_id = ? "
        "ORDER BY at DESC LIMIT ?", (project_id, project_id, project_id, limit),
    )


def estimate_tokens(text: str) -> int:
    """Rough token count (about four characters per token)."""
    return (len(text) + 3) // 4


def agent_context(db: Database, project_id: str, actor: str, token_limit: int = 1500) -> dict:
    """Minimal context for an agent: protocol summary and applicable lessons, within a token budget.

    Proposed, rejected, revoked and conflicting lessons never appear. Nothing
    from another project appears.
    """
    check_read(actor, "protocol")
    parts: list[dict] = []
    used = 0
    protocol = db.one("SELECT name, version, sha256, signed, body_json FROM protocol WHERE project_id = ? "
                      "ORDER BY created_at DESC, id DESC LIMIT 1", (project_id,))
    if protocol:
        body = json.loads(protocol["body_json"])
        text = json.dumps({"id": body.get("id"), "task": body.get("task"), "split": body.get("split"),
                           "normalization": body.get("normalization"), "metrics": body.get("metrics"),
                           "protocol_sha256": protocol["sha256"], "signed": bool(protocol["signed"])},
                          sort_keys=True)
        parts.append({"kind": "protocol", "text": text})
        used += estimate_tokens(text)
    dropped = 0
    try:
        usable = lessons.applicable(db, project_id, actor)
    except PermissionError:
        usable = []
    for lesson in usable:
        text = f"[lesson {lesson['id']} v{lesson['version']}] {lesson['text']} (applies when: {lesson['conditions']})"
        cost = estimate_tokens(text)
        if used + cost > token_limit:
            dropped += 1
            continue
        parts.append({"kind": "lesson", "text": text})
        used += cost
    return {"project_id": project_id, "parts": parts, "tokens": used, "token_limit": token_limit,
            "lessons_dropped_for_budget": dropped}
