"""Signing a protocol or a charter, recorded as the owner's decision.

    sign(db, directory, prov, shown_sha256=..., contract="protocol", check=None) -> dict

A signature is two records: the lock file beside the body (which hash, who signed it and
when) and a decision row in the database. A sign command goes through here so that:

  - the body signed is the body shown. The person saw a hash and the command's checks ran
    on that body: a file that no longer has the hash is not signed, and ``check`` runs
    again on the body that is about to be signed.
  - a body already signed is not signed again. The lock keeps who signed it and when, and
    no second decision is recorded. Whether a re-signature is ever wanted is the
    owner's decision; there is no way to ask for one here. This check is made here, not in
    `protocol.sign` and `charter.sign`: those lower-level helpers write the lock in the
    signer's name each time they are called directly.
  - a lock with no decision in the database (left by a sign command whose database step
    failed) is reported, with ``decision_recorded`` False, and left as it is: nothing here
    records the missing decision. How such a signature gets one is part of the owner's
    decision on signing again; until then, a new version of the body is signed anew.
  - a signed charter is also a row (ADR-061): the body that was signed, in the table `charter`,
    written in the transaction of its decision. A charter signed before that table existed has a
    lock and a decision and no row: signing it again writes the row and nothing else. The
    reverse, a row with no lock that holds its body (the lock removed, or the file edited back to
    a body signed earlier), is refused with a SigningError: nothing here writes the lock again.
  - a signed review protocol is also a row: its version in the table `protocol`, which the
    commands of the literature work from, written in the transaction of its decision
    (`literature.register_protocol`). A review whose version cannot be written is not signed.
    A review signed before this was so, or by `protocol.sign` alone, has a lock and no row:
    the sign command records that version (cli._record_signed_review), nothing here does.
  - in an article the charter comes first (ADR-061). A protocol that names an article is not
    signed while the article has no charter in force, nor when its phase is not in the track of
    the article's type (a study in a survey). A protocol that names no article is not looked at.
  - the lock and the decision stand or fall together. The decision is inserted in a
    transaction and the lock is written inside it: a lock that cannot be written rolls the
    decision back, and a failure after the lock was written puts the earlier lock back.

STATUS: tested with a protocol of each contract and with a charter, on an in-memory
database: a first signature, a second one, a lock with no decision, a body changed after
it was shown, checks that fail, a lock that cannot be written, a failure after it was
written, a review whose version cannot be written, an agent as signer. The four sign commands of the command line call it
(cli._sign); tests/test_cli_requests.SignOnceTheBodyShown runs them: a body already signed,
a lock with no decision, a body changed while the prompt waits.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

from . import charter, protocol, store
from .db import Database
from .provenance import Provenance

# The rationale of the decision row. These words are recorded and read back (flow, article and
# article_acts find a signature by them), and rows already written carry them: do not reword.
RATIONALE = {"protocol": "protocol signed", "review_protocol": "review protocol signed",
             "study_protocol": "study protocol signed", "charter": "charter signed"}


# The phase the signature of each protocol belongs to: the review is the literature, a study or
# a pilot protocol is the design of an experiment (charter.PHASES).
PHASE = {"review_protocol": 1, "study_protocol": 3, "protocol": 3}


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


def _record_charter(db: Database, found, project_id: str, decision_id: str, prov: Provenance) -> str:
    """Write the signed charter as a row beside the decision that signed it (ADR-061)."""
    return store.insert(db, "charter", {
        "project_id": project_id, "name": found.body["id"], "version": found.body["version"],
        "sha256": found.sha256, "article_type": found.body["article_type"], "body_json": found.body,
        "decision_id": decision_id}, prov)


def _record_missing_charter(db: Database, found, prov: Provenance) -> bool:
    """Record a charter that was signed before its record existed. Whether a row was written.

    Such a charter has its lock and its decision, in the project it names, and no row. Nothing is
    signed here: the lock and the decision stay as they are, and the row names that decision. A
    lock with no decision gets no row either: the row is the record of a decision.
    """
    decision = db.one(
        "SELECT d.id, d.project_id FROM decision d JOIN project p ON p.id = d.project_id "
        "WHERE d.subject_type = 'charter' AND d.subject_id = ? AND d.subject_sha256 = ? AND d.verdict = 'approved' "
        "AND p.name = ? ORDER BY d.created_at, d.id LIMIT 1", (found.body["id"], found.sha256, found.body["id"]))
    if decision is None:
        return False
    with db.tx():
        if db.one("SELECT id FROM charter WHERE project_id = ? AND sha256 = ?", (decision["project_id"], found.sha256)):
            return False
        _record_charter(db, found, decision["project_id"], decision["id"], prov)
    return True


def sign(db: Database, directory: str | Path, prov: Provenance, *, shown_sha256: str, contract: str = "protocol",
         check: Callable[[object], Iterable[str]] | None = None) -> dict:
    """Sign the body that was shown, once, and record the decision. A refusal writes nothing.

    Returns {"already", "sha256", "signed_by", "signed_at", "project_id", "decision_id",
    "decision_recorded", "charter_recorded"}. ``already`` is True, with no project and no
    decision written, when this body was signed before; ``decision_recorded`` then says whether
    the database holds the decision of that signature (a lock written by an older sign command
    whose database step failed has none). ``charter_recorded`` says whether this call wrote the
    row of a signed charter: with its decision when it signs one, and alone when the charter was
    signed before the record existed (ADR-061). ``check`` gives the problems that forbid signing
    a loaded body.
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
        # The one write of this branch: the row of a charter signed before the table existed.
        charter_recorded = contract == "charter" and _record_missing_charter(db, found, prov)
        return {"already": True, "sha256": found.sha256, "signed_by": found.signed_by,
                "signed_at": found.signed_at, "project_id": None, "decision_id": None,
                "decision_recorded": recorded is not None,
                "charter_recorded": charter_recorded}
    if contract != "charter":
        # In an article the charter comes first and its type says which phases there are (ADR-061).
        refused = (charter.without_charter(db, found.body)
                   or charter.outside_track(db, store.project_name(found.body), PHASE[contract]))
        if not refused and contract == "study_protocol":
            # The modules of the literature come with this one: only a study needs them here.
            from . import ideas
            refused = ideas.study_problem(db, found.body)      # the idea a study names is approved in its article
        if refused:
            raise SigningError(f"the {kind} cannot be signed: {refused}")
    problems = list(check(found)) if check else []
    if problems:
        raise SigningError(f"the {kind} cannot be signed: " + "; ".join(problems))
    lock = Path(directory) / (charter.LOCK_NAME if contract == "charter" else protocol.LOCK_NAME)
    earlier = lock.read_bytes() if lock.exists() else None
    try:
        with db.tx():
            project_id = store.ensure_project(db, store.project_name(found.body), prov)
            if contract == "charter":
                # The lock says this body is not signed, but the database holds it as signed: the
                # lock was removed, or the file was edited back to a body signed earlier. A body
                # is signed once; raising inside the transaction undoes the project row too.
                on_record = db.one("SELECT id FROM charter WHERE project_id = ? AND sha256 = ?",
                                   (project_id, found.sha256))
                if on_record:
                    missing = f"; its lock file {charter.LOCK_NAME} is missing" if earlier is None else ""
                    raise SigningError(f"this body of the charter is already on record as signed in this database "
                                       f"(charter {on_record['id']}) and is not signed a second time{missing}; "
                                       "nothing was signed")
            decision_id = store.insert(db, "decision", {
                "project_id": project_id, "subject_type": kind, "subject_id": found.body["id"],
                "subject_sha256": shown_sha256, "verdict": "approved", "rationale": RATIONALE[contract]}, prov)
            if contract == "charter":
                _record_charter(db, found, project_id, decision_id, prov)
                signed = charter.sign(directory, prov.actor, expected_sha256=shown_sha256)
            else:
                signed = protocol.sign(directory, prov.actor, contract, expected_sha256=shown_sha256)
                if contract == "review_protocol":
                    # The version the literature's commands work from, written with the decision
                    # and from the body that was just signed, with no further reading of the folder.
                    from . import literature
                    literature.register_protocol(db, project_id, signed, prov)
    except BaseException:
        _put_back(lock, earlier)
        raise
    return {"already": False, "sha256": shown_sha256, "signed_by": signed.signed_by, "signed_at": signed.signed_at,
            "project_id": project_id, "decision_id": decision_id, "decision_recorded": True,
            "charter_recorded": contract == "charter"}
