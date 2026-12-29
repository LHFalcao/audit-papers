"""The release bundle of an article (phase 12): a folder, a manifest, a hash for every item.

    make(db, project_id, home, prov)                -> the release: id, folder, hash, what to look at
    verify(db, project_id, release_id, home)        -> what no longer holds of it; empty when all holds
    newest(db, project_id), releases(db, project_id)
    not_in(db, project_id, release_row, home)       -> the approved builds a release does not hold

A release is what the article stands on, written out as the records hold it on one day:

    charter/<version>-<hash>.json each signed charter, as it was signed
    protocols/<name>-<version>-<hash>.json each signed protocol
    signatures.json               the decisions that signed them (the lock, as the database holds it)
    datasets.json                 each dataset: name, kind, hash, license, origin, split
    runs.json                     each run: commit, hash of the source tree, whether it was dirty,
                                  hash of its configuration, seed, executor, status
    predictions.json              each prediction table by its hash (the table is not copied)
    metrics.json, analyses.json   every number and every test on record
    builds/<build>/               the text, the bibliography and the record of what it was made
                                  from, for each build approved at gate 4. That record is written
                                  without the keep-out list it was checked against, so the hash
                                  recorded for it (`made_from_sha256`) is not the hash of this file
    review.json                   the readings of the internal review, the comments, the answers
    decisions.json                the decisions and the approval requests of the project
    submissions.json              the submissions the owner recorded
    response.json                 the answer to reviewers: each review received by its hash, the
                                  response items with the points they quote, the owner's
                                  decisions, the resubmissions with the hash of the letter and of
                                  the list of what changed
    manifest.json                 every file above with its hash and size, the counts, the position
                                  of the article read before this release was made (its phase 12
                                  names the release before it, if any), what is not in the folder,
                                  and what to look at before publishing it

Only the columns named in `_RELEASED` are written, so a column added later is not released by
default.
The environment and the configuration of a run are not written (a hash of the configuration is):
they can hold names of machines and paths. The keep-out list is not written, nor its hash: a
short list can be guessed from its hash.

The release is recorded as an artifact of kind `package` and format `release` (a submission bundle is also
a `package`, but depends on a build and has format `folder`; a release depends on nothing), whose hash is the
hash of the manifest. It is a snapshot: it does not go stale, and `verify` compares the folder
with the manifest and the manifest with that record, not with the records of today. A second
release of the same records returns the first. An approved build whose files changed on disk
stops the release. Nothing closes phase 12 here: archiving is the owner's act
(`auditpapers project status <name> archived`), and `article.position` says whether a release
exists.

`look` lists what a person should read before the folder leaves the machine: lines with a
hygiene finding (hygiene.py) and lines that hold a term of the keep-out list on record (the file
and the line, never the term). It stops nothing: the records cannot be edited, and whether the
folder is published, and when, is the owner's.

STATUS: tested on scratch databases. No release of a real article was made.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from . import charter, hygiene, keepout, manuscript_build, store
from .db import Database
from .hashing import sha256_bytes, sha256_json
from .ids import new_id
from .provenance import Provenance

ACTOR = "tool:release"
FOLDER = "releases"
FORMAT = "release"
MANIFEST = "manifest.json"
# A release is what leaves the owner's machine: what he decided about ideas, and why, stays.
_NOT_IDEAS = " AND subject_type <> 'idea'"
NOT_IN_IT = (
    "the prediction tables: predictions.json names each by its hash",
    "the datasets: datasets.json names each by its hash and its origin",
    "the code: runs.json names the commit and the hash of the source tree of each run",
    "the configuration and the environment of a run: runs.json holds the hash of the configuration",
    "the papers of the literature and their texts",
    "the counts of a review and the statements of its synthesis: a build names the ones it printed or rests on",
    ("the ideas of the article, the requests of gate 1 on them and the owner's decisions and reasons on them: "
     "a signed study names by its id the idea it tests"),
    "the keep-out list and its hash",
    "the reviews received: response.json names each by its hash, and holds the points the response items quote",
    "builds that were not approved at gate 4",
)


@dataclass(frozen=True)
class _Rows:
    """The rows of one table that a release writes: only these columns, oldest row first."""

    table: str
    columns: str
    where: str = ""                 # a condition on the rows, after the project's
    count: str | None = None        # the key of their number in the manifest's counts; None: not counted


# What leaves the machine of the records, file by file: the rows of one table, or an object with the
# rows of one table under each of its keys. Nothing else of the database is written but the signed
# charters and protocols (`_signed`) and the approved builds (`_approved_builds`).
_RELEASED: dict[str, _Rows | dict[str, _Rows]] = {
    "signatures.json": _Rows("decision", "id, subject_type, subject_id, subject_sha256, verdict, rationale, actor, "
                                         "created_at", " AND subject_type IN ('charter', 'protocol')", "signatures"),
    "datasets.json": _Rows("dataset", "id, name, kind, sha256, license, origin, split_json, created_at",
                           count="datasets"),
    "runs.json": _Rows("run", ("id, experiment_id, model_id, dataset_id, status, seed, config_sha256, code_commit, "
                               "code_tree_sha256, code_dirty, executor"), count="runs"),
    "predictions.json": _Rows("artifact", "id, run_id, uri, sha256, format, bytes, stale, stale_reason",
                              " AND kind = 'predictions'", "predictions"),
    "metrics.json": _Rows("metric", ("id, run_id, predictions_artifact_id, name, value, scale, n_obs, formula_ref, "
                                     "formula_sha256, status, supersedes_id, correction_reason, actor, created_at"),
                          count="metrics"),
    "analyses.json": _Rows("analysis", ("id, experiment_id, kind, test, design_json, result_json, protocol_sha256, "
                                        "deviation, actor, created_at"), count="analyses"),
    "submissions.json": _Rows("venue_submission", ("id, manuscript_id, build_id, tex_sha256, bundle_id, "
                                                   "bundle_sha256, venue, submitted_on, reference, actor, created_at"),
                              count="submissions"),
    "review.json": {
        "readings": _Rows("manuscript_review", "id, manuscript_id, build_id, profile, provider, model, family, "
                                               "summary, refused_json, actor, created_at", count="readings"),
        "comments": _Rows("review_comment", "id, manuscript_id, build_id, review_id, severity, target_kind, "
                                            "target_id, text, resolve_by, failure_scenario, actor, created_at",
                          count="comments"),
        "resolutions": _Rows("comment_resolution", "id, comment_id, resolution, reason, statement_id, actor, "
                                                   "created_at", count="resolutions")},
    "decisions.json": {
        "decisions": _Rows("decision", "id, subject_type, subject_id, subject_sha256, verdict, rationale, "
                                       "approval_id, actor, created_at", _NOT_IDEAS, "decisions"),
        "approvals": _Rows("approval", "id, gate, action, subject_type, subject_id, bundle_sha256, protocol_sha256, "
                                       "requested_by, state, state_reason, decided_by, decided_at, created_at",
                           _NOT_IDEAS, "approvals")},
    "response.json": {
        "reviews": _Rows("review_received", "id, submission_id, letter_manuscript_id, sha256, bytes, "
                                            "instruction_like, actor, created_at", count="reviews_received"),
        "items": _Rows("response_item", "id, review_id, quoted_point, action, proposal, targets_json, "
                                        "amendment_name, amendment_version, actor, created_at", count="response_items"),
        "decisions": _Rows("response_decision", "id, item_id, verdict, reason, actor, created_at"),
        "resubmissions": _Rows("resubmission", "id, answers_submission_id, submission_id, letter_build_id, "
                                               "letter_tex_sha256, diff_id, diff_sha256, actor, created_at",
                               count="resubmissions")},
}
_JSON_COLUMNS = ("split_json", "design_json", "result_json", "refused_json", "targets_json")


class ReleaseError(ValueError):
    """The release was not made."""


def _rows(db: Database, table: str, columns: str, project_id: str, where: str = "") -> list[dict]:
    rows = db.query(f"SELECT {columns} FROM {table} WHERE project_id = ?{where} ORDER BY created_at, id",  # nosec B608
                    (project_id,))                      # the table, the columns and the condition are fixed names
    for row in rows:
        for column in _JSON_COLUMNS:
            if isinstance(row.get(column), str):
                row[column] = json.loads(row[column])
    return rows


def _text(value) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def _file_name(*parts: str) -> str:
    return "-".join(re.sub(r"[^A-Za-z0-9._]+", "_", part) for part in parts) + ".json"


def _records(db: Database, project_id: str) -> tuple[dict[str, bytes], dict[str, int]]:
    """The files of `_RELEASED`, by their path in the folder, and the counts their rows give."""
    files: dict[str, bytes] = {}
    counts: dict[str, int] = {}
    for name, released in _RELEASED.items():
        if isinstance(released, _Rows):
            rows = _rows(db, released.table, released.columns, project_id, released.where)
            files[name] = _text(rows)
            counted = {released.count: len(rows)}
        else:
            groups = {group: _rows(db, part.table, part.columns, project_id, part.where)
                      for group, part in released.items()}
            files[name] = _text(groups)
            counted = {part.count: len(groups[group]) for group, part in released.items()}
        counts.update({key: number for key, number in counted.items() if key is not None})
    return files, counts


def _signed(db: Database, project_id: str) -> tuple[dict[str, bytes], dict[str, int]]:
    """Each charter and each signed protocol of the project, as it was signed, and how many of each."""
    files: dict[str, bytes] = {}
    charters = db.query("SELECT version, sha256, body_json FROM charter WHERE project_id = ? ORDER BY created_at, id",
                        (project_id,))
    for row in charters:
        # The hash is in the name, as for a protocol: two charters signed under one version are two files.
        files[f"charter/{_file_name(row['version'], row['sha256'][:12])}"] = _text(json.loads(row["body_json"]))
    protocols = db.query("SELECT name, version, sha256, body_json FROM protocol WHERE project_id = ? AND signed = 1 "
                         "ORDER BY created_at, id", (project_id,))
    for row in protocols:
        files[f"protocols/{_file_name(row['name'], row['version'], row['sha256'][:12])}"] = _text(
            json.loads(row["body_json"]) if row["body_json"] else {})
    return files, {"charters": len(charters), "protocols": len(protocols)}


def _approved_builds(db: Database, project_id: str, home: Path) -> tuple[dict[str, bytes], dict[str, int]]:
    """The text, the bibliography and the record of what it was made from of each build approved at gate 4.

    Raises ReleaseError when the files of an approved build are missing or changed since it was made:
    the release would not hold what was approved.
    """
    files: dict[str, bytes] = {}
    builds = db.query(
        "SELECT b.* FROM manuscript_build b JOIN approval a ON a.subject_id = b.id AND a.project_id = b.project_id "
        "AND a.gate = 4 AND a.subject_type = 'manuscript_build' AND a.state = 'approved' "
        "WHERE b.project_id = ? ORDER BY b.created_at, b.id", (project_id,))
    for row in builds:
        changed = [problem for problem in manuscript_build.verify(db, project_id, row["id"], home)
                   if "missing" in problem or "changed after the build" in problem]
        if changed:
            raise ReleaseError(f"the approved build {row['id']} is not released as it is: " + "; ".join(changed))
        files[f"builds/{row['id']}/main.tex"] = (home / row["tex_uri"]).read_bytes()
        files[f"builds/{row['id']}/references.bib"] = (home / row["bib_uri"]).read_bytes()
        # Invalidation cancels the approval of a build that goes stale; this reads the rows as they are.
        made_from = {key: value for key, value in json.loads(row["made_from_json"]).items()
                     if not key.startswith("keep_out")}           # the list is not released, nor its hash
        files[f"builds/{row['id']}/made_from.json"] = _text(
            {**made_from, "manuscript": row["manuscript_id"], "stale": bool(row["stale"]),
             "stale_reason": row["stale_reason"], "tex_sha256": row["tex_sha256"], "bib_sha256": row["bib_sha256"],
             "made_from_sha256": row["made_from_sha256"],
             "keep_out_checked": any(key.startswith("keep_out") and value
                                     for key, value in json.loads(row["made_from_json"]).items())})
    return files, {"builds": len(builds)}


def _collect(db: Database, project_id: str, home: Path) -> tuple[dict[str, bytes], dict[str, int]]:
    """The files of a release, by their path in the folder, and how many records of each kind."""
    files: dict[str, bytes] = {}
    counts: dict[str, int] = {}
    for found, counted in (_signed(db, project_id), _records(db, project_id),
                           _approved_builds(db, project_id, home)):
        files.update(found)
        counts.update(counted)
    return files, counts


def _look(db: Database, project_id: str, home: Path, files: dict[str, bytes]) -> list[str]:
    """What to read before the folder leaves the machine: hygiene findings, lines with a keep-out term."""
    try:
        terms = keepout.terms(db, project_id, home)[0]
        found = []
    except keepout.KeepOutError as error:
        terms, found = (), [f"the keep-out list could not be read, so no file was checked against it: {error}"]
    for name in sorted(files):
        text = files[name].decode("utf-8", errors="replace")
        found += [f"{name}, {finding}" for finding in hygiene.findings(text)]
        lines = set()
        for term in terms:
            lines |= {text.count("\n", 0, start) + 1 for start in keepout.hits(text, term)}
        found += [f"{name}, line {line}: a term of the keep-out list" for line in sorted(lines)]
    return found


def releases(db: Database, project_id: str) -> list[dict]:
    """The releases of the project, oldest first."""
    return db.query("SELECT id, uri, sha256, bytes, actor, created_at FROM artifact WHERE project_id = ? "
                    "AND kind = 'package' AND format = ? ORDER BY created_at, id", (project_id, FORMAT))


def newest(db: Database, project_id: str) -> dict | None:
    found = releases(db, project_id)
    return found[-1] if found else None


def _manifest(folder: Path) -> dict | None:
    """The manifest of a release folder, or None when it cannot be read.

    The file may have been edited by hand, so its shape is checked before anything is read from it:
    an object whose ``items`` is a list of objects, each with a string ``path`` and ``sha256``
    (the two keys read back). What the values say is left to `verify`.
    """
    try:
        found = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(found, dict) or not isinstance(found.get("items"), list):
        return None
    for item in found["items"]:
        if not (isinstance(item, dict) and isinstance(item.get("path"), str) and isinstance(item.get("sha256"), str)):
            return None
    return found


def not_in(db: Database, project_id: str, release_row: dict, home: str | Path) -> list[str] | None:
    """The builds approved at gate 4 that a release does not hold; None when its manifest cannot be read."""
    manifest = _manifest(Path(home) / release_row["uri"])
    if manifest is None:
        return None
    held = {item["path"].split("/")[1] for item in manifest["items"] if item["path"].startswith("builds/")}
    approved = db.query("SELECT subject_id FROM approval WHERE project_id = ? AND gate = 4 AND subject_type = "
                        "'manuscript_build' AND state = 'approved' ORDER BY created_at, id", (project_id,))
    return [row["subject_id"] for row in approved if row["subject_id"] not in held]


def make(db: Database, project_id: str, home: str | Path, prov: Provenance) -> dict:
    """Write the release of the article as the records are now, or return the one already made of them.

    Returns the release (the artifact's id), its folder, its hash, the counts, what to look at
    before publishing it, and ``already``.
    """
    if not prov.actor.startswith("human:"):
        raise ReleaseError("a release is made by a person, never by an agent or a tool on its own")
    found = charter.in_force(db, project_id)
    if found is None:
        raise ReleaseError("the project is not an article: no signed charter is recorded in it "
                           "(`auditpapers charter sign`)")
    home = Path(home)
    # If the transaction fails, its COMMIT included, the folder made here is removed: no folder is left
    # that no row names. `written` is set only once that folder exists, so the earlier release that
    # `folder` names on the way to it is never removed.
    written: Path | None = None
    try:
        with db.tx():
            files, counts = _collect(db, project_id, home)
            items = [{"path": name, "sha256": sha256_bytes(data), "bytes": len(data)} for name, data in sorted(files.items())]
            content = sha256_json(items)
            look = _look(db, project_id, home, files)
            last = newest(db, project_id)
            if last is not None:
                # The same records: the same files and the same look; the position is not compared.
                folder = home / last["uri"]
                earlier = _manifest(folder)
                if earlier and earlier.get("content_sha256") == content and earlier.get("look") == look \
                        and not verify(db, project_id, last["id"], home):
                    return {"release": last["id"], "folder": folder, "sha256": last["sha256"], "counts": counts,
                            "look": look, "already": True}
            # article.position reads the releases: imported here, not at the top
            from . import article

            position = article.position(db, project_id, home)
            release_id = new_id(store._PREFIX["artifact"])
            maker = Provenance(ACTOR, f"release asked by {prov.actor}", run_ref=prov.run_ref or release_id)
            manifest = _text({
                "release": release_id, "project": position.project, "made_by": prov.actor,
                "charter": {"name": found["name"], "version": found["version"], "sha256": found["sha256"],
                            "article_type": found["article_type"]},
                "position": [{"number": phase.number, "name": phase.name, "state": phase.state, "what": phase.what}
                             for phase in position.phases],
                "counts": counts, "items": items, "content_sha256": content, "not_in_it": list(NOT_IN_IT), "look": look})
            folder = home / FOLDER / project_id / release_id
            folder.mkdir(parents=True, exist_ok=False)
            written = folder
            for name, data in files.items():
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            (folder / MANIFEST).write_bytes(manifest)
            digest = sha256_bytes(manifest)
            store.insert(db, "artifact", {
                "id": release_id, "project_id": project_id, "run_id": None, "kind": "package",
                "uri": folder.relative_to(home).as_posix(), "sha256": digest, "format": FORMAT,
                "bytes": len(manifest) + sum(item["bytes"] for item in items)}, maker)
    except BaseException:
        if written is not None:
            shutil.rmtree(written, ignore_errors=True)
        raise
    return {"release": release_id, "folder": folder, "sha256": digest, "counts": counts, "look": look,
            "already": False}


def verify(db: Database, project_id: str, release_id: str, home: str | Path) -> list[str]:
    """What no longer holds of a release: every hash is computed again. Empty when all holds.

    The folder is compared with its manifest, and the manifest with the hash recorded when the
    release was made. The records of today are not looked at: a release is a snapshot.
    """
    row = db.one("SELECT uri, sha256 FROM artifact WHERE project_id = ? AND id = ? AND kind = 'package' "
                 "AND format = ?", (project_id, release_id, FORMAT))
    if row is None:
        return [f"{release_id} is not a release of this project"]
    folder = Path(home) / row["uri"]
    if not (folder / MANIFEST).is_file():
        return [f"the manifest {row['uri']}/{MANIFEST} is missing"]
    wrong = []
    if sha256_bytes((folder / MANIFEST).read_bytes()) != row["sha256"]:
        wrong.append(f"{MANIFEST} is not the manifest that was recorded")
    manifest = _manifest(folder)
    if manifest is None:
        return [*wrong, f"{MANIFEST} cannot be read"]
    named = set()
    for item in manifest["items"]:
        named.add(item["path"])
        path = folder / item["path"]
        if not path.is_file():
            wrong.append(f"{item['path']} is missing")
        elif sha256_bytes(path.read_bytes()) != item["sha256"]:
            wrong.append(f"{item['path']} is not the file the manifest names")
    on_disk = sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())
    wrong += [f"{name} is not in the manifest" for name in on_disk if name not in named and name != MANIFEST]
    return wrong
