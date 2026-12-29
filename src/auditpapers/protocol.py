"""Pre-registered protocols.

A protocol is a YAML file validated against its contract. Signing writes a
lock file with the hash of the protocol body, who signed it and when. A
protocol counts as signed only while that hash still matches: editing a signed
protocol silently un-signs it, and whatever runs afterwards is exploratory.

Given the hash of the body that was shown and checked, signing refuses a file
that no longer has it, so the body signed is the body seen. `sign` writes the
lock in the signer's name each time it is called; the four sign commands of the
command line go through `signing.sign` (`cli._sign`), which signs a body once,
passes the hash it showed, and records the owner's decision with the lock.

STATUS: tested with a protocol of each contract (pilot, literature review,
study): loading, signing, a body changed after it was shown, an edit after
signing, and the sign commands signing through `signing.sign` with the shown
hash. `of_experiment` is tested on a project that holds a review and a study beside the
experiment's protocol, through the plan tool and the planner's step.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from .contracts import validate
from .data.windows import Split
from .hashing import sha256_json
from .ids import utcnow

LOCK_NAME = "protocol.lock.json"


class ProtocolChanged(ValueError):
    """The protocol on disk is not the body that was shown and checked."""


@dataclass(frozen=True)
class Protocol:
    """A protocol as loaded: the body of any of the three contracts (pilot, literature review,
    study) with its hash and signature.

    `split`, `lookback` and `horizon` read keys of the pilot's ``protocol`` contract only; on the
    others they raise KeyError.
    """

    body: dict
    sha256: str
    signed: bool
    signed_by: str | None
    directory: Path
    signed_at: str | None = None

    @property
    def split(self) -> Split:
        return Split.from_dict(self.body["split"])

    @property
    def lookback(self) -> int:
        return self.body["task"]["lookback"]

    @property
    def horizon(self) -> int:
        return self.body["task"]["horizon"]


def body_hash(body: dict) -> str:
    """Hash of everything except the cosmetic ``status`` field."""
    return sha256_json({k: v for k, v in body.items() if k != "status"})


def load(directory: str | Path, contract: str = "protocol") -> Protocol:
    """Read ``protocol.yaml`` against its contract (``review_protocol`` for a literature review)."""
    directory = Path(directory)
    body = validate(contract, yaml.safe_load((directory / "protocol.yaml").read_text(encoding="utf-8")))
    digest = body_hash(body)
    lock_path = directory / LOCK_NAME
    signed, signed_by, signed_at = False, None, None
    if lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        signed = lock.get("sha256") == digest
        signed_by = lock.get("signed_by") if signed else None
        signed_at = lock.get("signed_at") if signed else None
    return Protocol(body, digest, signed, signed_by, directory, signed_at)


def sign(directory: str | Path, signer: str, contract: str = "protocol", *,
         expected_sha256: str | None = None) -> Protocol:
    """Freeze the protocol. Only a human signs.

    The lock is written in the signer's name, now, even over an earlier signature of the
    same body: the sign commands print the signer and record a decision in that name, so
    the lock must say the same. ``signing.sign`` is what refuses to sign a body twice. With
    ``expected_sha256``, the hash of the body shown and checked, a file that no longer has
    that hash is not signed (ProtocolChanged).
    """
    if not signer.startswith("human:"):
        raise PermissionError("a protocol is signed by a human, never by an agent or a tool")
    protocol = load(directory, contract)
    if expected_sha256 is not None and protocol.sha256 != expected_sha256:
        raise ProtocolChanged(f"the protocol changed since it was shown: shown {expected_sha256[:16]}..., "
                              f"on disk {protocol.sha256[:16]}...; nothing was signed")
    lock = {"sha256": protocol.sha256, "signed_by": signer, "signed_at": utcnow(),
            "protocol_id": protocol.body["id"], "version": protocol.body["version"]}
    (Path(directory) / LOCK_NAME).write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return load(directory, contract)


# What tells the three kinds of recorded protocol apart: a key only that contract has.
_OTHER_KINDS = ("inclusion_criteria", "hypotheses")     # a literature review; a study


def of_experiment(db, project_id: str) -> dict | None:
    """The protocol an agents' experiment of the project is tied to: the newest recorded one that is
    neither a review's nor a study's. None when the project has none.

    An article holds its review and its experiment in one project (ADR-061), and a literature
    command records a newly signed version of the review when it runs: "the newest protocol of the
    project" would then be the review's. A row whose body cannot be read is passed over.
    Returns the row's ``name``, ``version``, ``sha256``, ``signed`` and ``body`` (parsed).
    """
    for row in db.query("SELECT name, version, sha256, signed, body_json FROM protocol WHERE project_id = ? "
                        "ORDER BY created_at DESC, id DESC", (project_id,)):
        try:
            body = json.loads(row["body_json"] or "{}")
        except ValueError:
            continue
        if isinstance(body, dict) and not any(key in body for key in _OTHER_KINDS):
            return {"name": row["name"], "version": row["version"], "sha256": row["sha256"],
                    "signed": row["signed"], "body": body}
    return None
