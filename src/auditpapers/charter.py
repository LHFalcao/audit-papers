"""Project charter: what one article is and under which constraints it is produced.

A project is one article. The charter is the first thing written for it: the
kind of article, the venue it aims at and that venue's policy on AI, where
experiments may run, how much may be spent, what may be sent to third parties
and what only the owner does.

What it constrains today is what this module checks: its own consistency, the
fields only the owner fills before it is signed, and, once it is signed and
recorded (ADR-061), three things in the project it names: a phase its article
type does not go through is refused (`outside_track`), a protocol that names the
article is not signed before the charter is (`without_charter`), and no manuscript
is opened in a project whose protocols name it as their article while it has no
charter in force (`claimed_without_charter`). `article.position` reads the track
from it. Its executors, GPU ceiling, budget, data classification, third-party rules and writing split are
recorded and signed, not enforced. Budgets come from `budget.yaml` through the
ledger, the data policy from the run context, and the sections an agent may
write from the manuscript's own rule (ADR-060: methods and results), whatever
`writing` says. Which field is to gate what is the owner's decision.

It is signed like a protocol: a lock file holds the hash of the body, who
signed it and when, and an edit after signing un-signs it. Signing is refused
while a field that only the owner can fill is still empty, and, given the hash
of the body shown, when the file no longer has it. `signing.sign` signs a body
once and records the decision with the lock; `charter sign` calls it through
`cli._sign` with the hash it showed.

STATUS: tested on the example charter and on charters written by the tests:
consistency rules, the fields left to the owner, a body changed after it was
shown, an edit after signing. The record and the three refusals are tested in
tests/test_article_charter.py and tests/test_article_refusals.py, on scratch
databases; no real article has a recorded charter yet.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from .contracts import validate
from .db import Database
from .ids import utcnow
from .protocol import body_hash

FILE_NAME = "charter.yaml"
LOCK_NAME = "charter.lock.json"

PHASES = {
    0: "charter", 1: "literature", 2: "ideation", 3: "study design", 4: "implementation",
    5: "execution", 6: "analysis", 7: "conclusions", 8: "manuscript", 9: "internal review",
    10: "submission", 11: "peer-review response", 12: "archive",
}
# The article type selects phases; it does not change them.
TRACKS = {
    "reproduction": (0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
    "new_method": tuple(PHASES),
    "survey": (0, 1, 7, 8, 9, 10, 11, 12),
}


class CharterError(ValueError):
    """The charter is inconsistent or not ready to be signed."""


@dataclass(frozen=True)
class Charter:
    """The body of a charter, its hash, whether the lock signs that hash, by whom and when."""

    body: dict
    sha256: str
    signed: bool
    signed_by: str | None
    directory: Path
    signed_at: str | None = None

    @property
    def phases(self) -> tuple[int, ...]:
        return TRACKS[self.body["article_type"]]


def _consistency(body: dict) -> list[str]:
    problems = []
    both = sorted(set(body["writing"]["agent_drafts"]) & set(body["writing"]["owner_rewrites"]))
    if both:
        problems.append(f"sections listed for the agent and for the owner: {', '.join(both)}")
    data = body["data"]
    if data["classification"] == "public" and data["private_data_may_go_to"]:
        problems.append("a project with public data names destinations for private data")
    if data["classification"] == "private" and "cluster_manual" not in body["compute"]["executors"]:
        problems.append("private data may only run on the cluster, which is not among the executors")
    return problems


def missing_for_signature(body: dict) -> list[str]:
    """What the owner still has to fill in before the charter can be signed."""
    missing = []
    policy = body["venue"]["ai_policy"]
    for key in ("url", "quoted_text", "read_on"):
        if not (policy[key] or "").strip():
            missing.append(f"venue.ai_policy.{key}")
    if not (body["venue"]["template"] or "").strip():
        missing.append("venue.template")
    return missing


def load(directory: str | Path) -> Charter:
    """Read and validate charter.yaml and read its lock; `CharterError` on an inconsistency."""
    directory = Path(directory)
    body = validate("charter", yaml.safe_load((directory / FILE_NAME).read_text(encoding="utf-8")))
    problems = _consistency(body)
    if problems:
        raise CharterError("; ".join(problems))
    digest = body_hash(body)
    lock_path = directory / LOCK_NAME
    signed, signed_by, signed_at = False, None, None
    if lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        signed = lock.get("sha256") == digest
        signed_by = lock.get("signed_by") if signed else None
        signed_at = lock.get("signed_at") if signed else None
    return Charter(body, digest, signed, signed_by, directory, signed_at)


def sign(directory: str | Path, signer: str, *, expected_sha256: str | None = None) -> Charter:
    """Freeze the charter. Only a human signs, and only a complete charter.

    The lock is written in the signer's name, now, even over an earlier signature of the
    same body; ``signing.sign``, the one caller in src, returns before this for a body
    already signed.
    With ``expected_sha256``, the hash of the body shown and checked, a file that no longer
    has that hash is not signed.
    """
    if not signer.startswith("human:"):
        raise PermissionError("a charter is signed by a human, never by an agent or a tool")
    charter = load(directory)
    if expected_sha256 is not None and charter.sha256 != expected_sha256:
        raise CharterError(f"the charter changed since it was shown: shown {expected_sha256[:16]}..., "
                           f"on disk {charter.sha256[:16]}...; nothing was signed")
    missing = missing_for_signature(charter.body)
    if missing:
        raise CharterError("the owner still has to fill in: " + ", ".join(missing))
    lock = {"sha256": charter.sha256, "signed_by": signer, "signed_at": utcnow(),
            "charter_id": charter.body["id"], "version": charter.body["version"]}
    (Path(directory) / LOCK_NAME).write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return load(directory)


def in_force(db: Database, project_id: str) -> dict | None:
    """The charter in force in a project, read from the database, or None (ADR-061).

    It is the one signed last: a project that has one is an article, and this is what the
    article is. ``signed_by`` and ``signed_at`` are those of the decision that signed it; a
    charter signed before the record existed was recorded later, by whoever ran `charter sign`
    again (``recorded_by``, ``recorded_at``).
    """
    row = db.one(
        "SELECT c.*, d.actor AS signed_by, d.created_at AS signed_at FROM charter c "
        "JOIN decision d ON d.id = c.decision_id WHERE c.project_id = ? "
        "ORDER BY d.created_at DESC, d.id DESC, c.id DESC LIMIT 1", (project_id,))
    if row is None:
        return None
    return {"id": row["id"], "name": row["name"], "version": row["version"], "sha256": row["sha256"],
            "article_type": row["article_type"], "phases": TRACKS[row["article_type"]],
            "body": json.loads(row["body_json"]), "decision_id": row["decision_id"],
            "signed_by": row["signed_by"], "signed_at": row["signed_at"],
            "recorded_by": row["actor"], "recorded_at": row["created_at"]}


def _track(phases) -> str:
    return ", ".join(f"{number} {PHASES[number]}" for number in phases)


def outside_track(db: Database, project: str, phase: int) -> str | None:
    """Why something of this phase may not be done in the project of this name, or None (ADR-061).

    Only an article refuses: a project with no charter in force is not one, and an article refuses
    only a phase its type does not go through. A phase of its track is never refused because an
    earlier one is still open: `article status` reports that.
    """
    row = db.one("SELECT id FROM project WHERE name = ?", (project,))
    found = row and in_force(db, row["id"])
    if not found or phase in found["phases"]:
        return None
    return (f"'{project}' is a {found['article_type']} article (charter {found['version']}, signed by "
            f"{found['signed_by']}): phase {phase} {PHASES[phase]} is not in its track ({_track(found['phases'])}). "
            "The type of an article changes only by a new charter its owner signs (ADR-061)")


def without_charter(db: Database, body: dict) -> str | None:
    """Why a protocol that names an article may not be signed yet, or None: the article it names
    has no charter in force. A body that names no article belongs to none and is not looked at."""
    name = body.get("article")
    if not name:
        return None
    row = db.one("SELECT id FROM project WHERE name = ?", (name,))
    if row and in_force(db, row["id"]):
        return None
    return (f"it names the article '{name}', which has no signed charter in the database: sign the charter of "
            "the article first (`auditpapers charter sign`), or leave `article` out of a protocol that "
            "belongs to no article (ADR-061)")


def claimed_without_charter(db: Database, project_id: str) -> str | None:
    """Why nothing new is opened in this project, or None: protocols recorded in it name it as their
    article, and it has no charter in force. A project nothing names as an article is not one."""
    if in_force(db, project_id):
        return None
    project = db.one("SELECT name FROM project WHERE id = ?", (project_id,))
    for row in db.query("SELECT name, body_json FROM protocol WHERE project_id = ? ORDER BY created_at, id",
                        (project_id,)):
        try:
            body = json.loads(row["body_json"] or "{}")
        except ValueError:
            continue
        if project and isinstance(body, dict) and body.get("article") == project["name"]:
            return (f"the protocol '{row['name']}' names '{project['name']}' as its article, and the article has "
                    "no signed charter in the database: sign its charter first (`auditpapers charter sign`) "
                    "(ADR-061)")
    return None
