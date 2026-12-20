"""Signing a protocol or a charter, recorded as the owner's decision.

    sign(db, directory, prov, shown_sha256=..., contract="protocol", check=None) -> dict

A signature is two records: the lock file beside the body (which hash, who signed it and
when) and a decision row in the database. A sign command goes through here so that:

  - the body signed is the body shown. The person saw a hash and the command's checks ran
    on that body: a file that no longer has the hash is not signed, and ``check`` runs
    again on the body that is about to be signed (cli-M1).
  - a body already signed is not signed again. The lock keeps who signed it and when, and
    no second decision is recorded (cli-P3). Whether a re-signature is ever wanted is the
    owner's decision; there is no way to ask for one here. This check is made here, not in
    `protocol.sign` and `charter.sign`: those lower-level helpers write the lock in the
    signer's name each time they are called directly.
  - a lock with no decision in the database (left by a sign command whose database step
    failed) is reported, with ``decision_recorded`` False, and left as it is: nothing here
    records the missing decision. How such a signature gets one is part of the owner's
    decision on signing again; until then, a new version of the body is signed anew.
  - the lock and the decision stand or fall together. The decision is inserted in a
    transaction and the lock is written inside it: a lock that cannot be written rolls the
    decision back, and a failure after the lock was written puts the earlier lock back.

STATUS: tested with a protocol of each contract and with a charter, on an in-memory
database: a first signature, a second one, a lock with no decision, a body changed after
it was shown, checks that fail, a lock that cannot be written, a failure after it was
written, an agent as signer. The four sign commands of the command line call it
(cli._sign); tests/test_cli_requests.SignOnceTheBodyShown runs them: a body already signed,
a lock with no decision, a body changed while the prompt waits.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

from . import charter, protocol, store
from .db import Database
from .provenance import Provenance

# The rationale of the decision row, as the sign commands have always written it.
RATIONALE = {"protocol": "protocol signed", "review_protocol": "review protocol signed",
             "study_protocol": "study protocol signed", "charter": "charter signed"}


class SigningError(ValueError):
    """The body cannot be signed as it is now. Nothing was written."""


def _load(directory: str | Path, contract: str):
    return charter.load(directory) if contract == "charter" else protocol.load(directory, contract)


def _put_back(path: Path, earlier: bytes | None) -> None:
    """Leave the lock file as it was before the signature was attempted."""
    now = path.read_bytes() if path.exists() else None
    if now == earlier:
        return
    if earlier is None:
        path.unlink(missing_ok=True)
    else:
        path.write_bytes(earlier)


def sign(db: Database, directory: str | Path, prov: Provenance, *, shown_sha256: str, contract: str = "protocol",
         check: Callable[[object], Iterable[str]] | None = None) -> dict:
    """Sign the body that was shown, once, and record the decision. A refusal writes nothing.

    Returns {"already", "sha256", "signed_by", "signed_at", "project_id", "decision_id",
    "decision_recorded"}. ``already`` is True, with no project and no decision written, when
    this body was signed before; ``decision_recorded`` then says whether the database holds
    the decision of that signature (a lock written by an older sign command whose database
    step failed has none). ``check`` gives the problems that forbid signing a loaded body.
    """
    if contract not in RATIONALE:
        raise ValueError(f"unknown contract: {contract}")
    if not prov.actor.startswith("human:"):
        raise PermissionError("a signature is a human's act, never an agent's or a tool's")
    kind = "charter" if contract == "charter" else "protocol"
    found = _load(directory, contract)
    if found.sha256 != shown_sha256:
        raise SigningError(f"the {kind} changed since it was shown: shown {shown_sha256[:16]}..., "
                           f"on disk {found.sha256[:16]}...; nothing was signed")
    if found.signed:
        recorded = db.one("SELECT id FROM decision WHERE subject_type = ? AND subject_id = ? AND subject_sha256 = ? "
                          "AND verdict = 'approved' ORDER BY created_at, id LIMIT 1",
                          (kind, found.body["id"], found.sha256))
        return {"already": True, "sha256": found.sha256, "signed_by": found.signed_by,
                "signed_at": found.signed_at, "project_id": None, "decision_id": None,
                "decision_recorded": recorded is not None}
    problems = list(check(found)) if check else []
    if problems:
        raise SigningError(f"the {kind} cannot be signed: " + "; ".join(problems))
    lock = Path(directory) / (charter.LOCK_NAME if contract == "charter" else protocol.LOCK_NAME)
    earlier = lock.read_bytes() if lock.exists() else None
    try:
        with db.tx():
            project_id = store.ensure_project(db, found.body["id"], prov)
            decision_id = store.insert(db, "decision", {
                "project_id": project_id, "subject_type": kind, "subject_id": found.body["id"],
                "subject_sha256": shown_sha256, "verdict": "approved", "rationale": RATIONALE[contract]}, prov)
            if contract == "charter":
                signed = charter.sign(directory, prov.actor, expected_sha256=shown_sha256)
            else:
                signed = protocol.sign(directory, prov.actor, contract, expected_sha256=shown_sha256)
    except BaseException:
        _put_back(lock, earlier)
        raise
    return {"already": False, "sha256": shown_sha256, "signed_by": signed.signed_by, "signed_at": signed.signed_at,
            "project_id": project_id, "decision_id": decision_id, "decision_recorded": True}
