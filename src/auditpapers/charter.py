"""Project charter: what one article is and under which constraints it is produced.

A project is one article. The charter is the first thing written for it and the
thing every later phase reads: the kind of article, the venue it aims at and
that venue's policy on AI, where experiments may run, how much may be spent,
what may be sent to third parties and what only the owner does.

It is signed like a protocol: a lock file holds the hash of the body, and an
edit after signing un-signs it. Signing is refused while a field that only the
owner can fill is still empty.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from .contracts import validate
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
    body: dict
    sha256: str
    signed: bool
    signed_by: str | None
    directory: Path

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
    directory = Path(directory)
    body = validate("charter", yaml.safe_load((directory / FILE_NAME).read_text(encoding="utf-8")))
    problems = _consistency(body)
    if problems:
        raise CharterError("; ".join(problems))
    digest = body_hash(body)
    lock_path = directory / LOCK_NAME
    signed, signed_by = False, None
    if lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        signed = lock.get("sha256") == digest
        signed_by = lock.get("signed_by") if signed else None
    return Charter(body, digest, signed, signed_by, directory)


def sign(directory: str | Path, signer: str) -> Charter:
    """Freeze the charter. Only a human signs, and only a complete charter."""
    if not signer.startswith("human:"):
        raise PermissionError("a charter is signed by a human, never by an agent or a tool")
    charter = load(directory)
    missing = missing_for_signature(charter.body)
    if missing:
        raise CharterError("the owner still has to fill in: " + ", ".join(missing))
    lock = {"sha256": charter.sha256, "signed_by": signer, "signed_at": utcnow(),
            "charter_id": charter.body["id"], "version": charter.body["version"]}
    (Path(directory) / LOCK_NAME).write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return load(directory)
