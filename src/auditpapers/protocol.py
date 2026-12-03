"""Pre-registered protocols.

A protocol is a YAML file validated against its contract. Signing writes a
lock file with the hash of the protocol body. A protocol counts as signed only
while that hash still matches: editing a signed protocol silently un-signs it,
and whatever runs afterwards is exploratory.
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


@dataclass(frozen=True)
class Protocol:
    body: dict
    sha256: str
    signed: bool
    signed_by: str | None
    directory: Path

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
    signed, signed_by = False, None
    if lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        signed = lock.get("sha256") == digest
        signed_by = lock.get("signed_by") if signed else None
    return Protocol(body, digest, signed, signed_by, directory)


def sign(directory: str | Path, signer: str, contract: str = "protocol") -> Protocol:
    """Freeze the protocol. Only a human signs."""
    if not signer.startswith("human:"):
        raise PermissionError("a protocol is signed by a human, never by an agent or a tool")
    protocol = load(directory, contract)
    lock = {"sha256": protocol.sha256, "signed_by": signer, "signed_at": utcnow(),
            "protocol_id": protocol.body["id"], "version": protocol.body["version"]}
    (Path(directory) / LOCK_NAME).write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return load(directory, contract)
