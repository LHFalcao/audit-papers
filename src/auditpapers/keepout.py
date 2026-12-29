"""The keep-out list of an article: the terms its texts must not hold (rule M005).

The owner writes the list, one term per line (a line that starts with # is a comment), and
records it. The file is copied under `private/keep-out/` of the home, named by its hash; the
database keeps the hash, where the copy is and how many terms it has, and never a term. The
list in force is the one recorded last. A list with no term is a list: the owner said that
nothing is to be kept out.

A project with a charter in force is an article, and an article with no list on record is not
built (`missing`). A copy that is gone, or that is no longer the file that was recorded, is
refused: it is never read as "no list".

What this does not do: it does not look for the terms anywhere but where a caller gives them to
the manuscript check (the statements, a build, a submission bundle); it does not scan the
repository; and the terms reach the manuscript check in memory, so a refusal names the term it
found to whoever asked, the writer's model included when its own text held it.
"""

from __future__ import annotations

import os
from pathlib import Path

from . import charter, store
from .db import Database
from .hashing import sha256_bytes, sha256_file
from .manuscript_lint import term_hits as hits  # where a term is in a text: the one search
from .provenance import Provenance

TABLE = "keep_out_list"
FOLDER = "private/keep-out"


class KeepOutError(ValueError):
    """The list was not recorded, or the list on record cannot be read."""


def parse(text: str) -> tuple[str, ...]:
    """The terms of a list: one per line; a line that starts with # is a comment.

    A byte-order mark at the head of the file (some editors write one) is not part of the first line.
    """
    lines = text.removeprefix("\ufeff").splitlines()
    return tuple(line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#"))


def in_force(db: Database, project_id: str) -> dict | None:
    """The list recorded last in the project, or None."""
    return db.one(f"SELECT * FROM {TABLE} WHERE project_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",  # nosec B608
                  (project_id,))


def record(db: Database, project_id: str, path: str | Path, home: str | Path, prov: Provenance) -> dict:
    """Record the file at ``path`` as the keep-out list of the project. The owner's act.

    The same file as the list in force writes no row (and puts the copy back if it was lost).
    Returns the id of the record, the hash of the file, the number of terms and ``already``.
    """
    if not prov.actor.startswith("human:"):
        raise KeepOutError("the keep-out list is the owner's to record")
    try:
        raw = Path(path).read_bytes()
    except OSError as error:
        raise KeepOutError(f"the keep-out list cannot be read: {error.strerror or error}") from None
    try:
        parsed = parse(raw.decode("utf-8"))
    except UnicodeDecodeError:
        raise KeepOutError("the keep-out list is a text file in UTF-8, one term per line") from None
    digest = sha256_bytes(raw)
    uri = f"{FOLDER}/{project_id}/{digest}.txt"
    copy = Path(home) / uri
    with db.tx():
        current = in_force(db, project_id)
        already = current is not None and current["sha256"] == digest
        record_id = current["id"] if already else store.insert(db, TABLE, {
            "project_id": project_id, "sha256": digest, "uri": uri, "terms": len(parsed)}, prov)
        if not copy.is_file() or sha256_file(copy) != digest:
            # The bytes that were hashed, not the file read a second time: a file that changed in
            # between would leave a copy named by a hash it does not have. Moved into place whole.
            copy.parent.mkdir(parents=True, exist_ok=True)
            partial = copy.with_name(f".{copy.name}.{os.getpid()}.part")
            try:
                partial.write_bytes(raw)
                os.replace(partial, copy)
            finally:
                partial.unlink(missing_ok=True)
    return {"record": record_id, "sha256": digest, "terms": len(parsed), "already": already}


def terms(db: Database, project_id: str, home: str | Path) -> tuple[tuple[str, ...], dict | None]:
    """The terms of the list in force and its record; no terms and None when no list is on record."""
    row = in_force(db, project_id)
    if row is None:
        return (), None
    copy = Path(home) / row["uri"]
    again = "record the list again (`auditpapers article keep-out`)"
    if not copy.is_file():
        raise KeepOutError(f"the keep-out list on record ({row['id']}) is not under the home, at {row['uri']}: {again}")
    # Read once: the terms come from the bytes that were hashed, not from the file read a second time.
    raw = copy.read_bytes()
    if sha256_bytes(raw) != row["sha256"]:
        raise KeepOutError(f"the file at {row['uri']} is not the file that was recorded as the keep-out list "
                           f"({row['id']}): {again}")
    return parse(raw.decode("utf-8")), row


def lines(text: str, terms: tuple[str, ...]) -> list[int]:
    """The numbers of the lines of a text that hold a term of the list, in order, each once.

    The line is the one a find starts on; a line that holds two terms is named once.
    """
    return sorted({text.count("\n", 0, start) + 1 for term in terms for start in hits(text, term)})


def missing(db: Database, project_id: str) -> str | None:
    """Why an article cannot be built for want of a list, or None. A project with no charter is not asked."""
    if charter.in_force(db, project_id) is None or in_force(db, project_id) is not None:
        return None
    return ("the article has no keep-out list on record: write the terms its texts must not hold, one per line "
            "(none, if there are none), and record the file with `auditpapers article keep-out`")
