"""Submission of an article to its venue (phase 10): the checklist, the bundle, the owner's record.

The table of this module is `venue_submission`; table `submission` holds remote jobs and
belongs to `execution.py`.

Code prepares and checks. It never submits, sends or contacts a venue: the owner submits by hand
and records that he did. No gate is added: the text was approved at gate 4 as a build.

- `checklist` reads the newest build of a manuscript, the charter in force and the internal review,
  and says of each item `passed`, `failed` or `the owner's judgment`. Code passes or fails only
  what it can read: the build is approved and not stale, its files are the ones built, the review
  is closed, no file holds a term of the keep-out list on record, no file has a hygiene finding
  (hygiene.py), the statement of the use of AI is in the text, the charter names a template. The
  rest is shown and left to the owner: whether the text follows the template, the venue's policy
  on AI as it was quoted, the page limit (no PDF is made here), each requirement of the venue.
- `bundle` copies the files of that build to a new folder and records it as an artifact of kind
  `package` that depends on the build, so it goes stale with it. Any failed item stops it and
  nothing is written. The bundle holds the files of the manuscript and nothing else.
- `record` is the owner's act: one row of `venue_submission` for one bundle, with the day he
  states. Refused when the bundle on disk is no longer the one exported, or its build went stale.
- `state` says where the submission of an article stands, for `article.position`: closed when a
  submission is on record whose build is still approved and not stale.

"Anonymized" here means checked: the keep-out list is the owner's list of what must not show,
and the hygiene check knows a few shapes. Neither proves that a text does not identify its
authors; that judgment is the owner's.

STATUS: tested on scratch databases. No bundle of a real article was made.
"""

from __future__ import annotations

import datetime
import json
import shutil
from pathlib import Path

from . import charter, hygiene, keepout, manuscript_build, manuscript_lint, manuscript_review, store
from .db import Database
from .hashing import sha256_bytes, sha256_json
from .provenance import Provenance

ACTOR = "tool:submission"
FOLDER = "submissions"
FILES = ("main.tex", "references.bib")
PASSED, FAILED, OWNERS = "passed", "failed", "the owner's judgment"


class SubmissionError(ValueError):
    """The bundle was not exported, or the submission was not recorded."""


def _article(db: Database, project_id: str) -> dict:
    found = charter.in_force(db, project_id)
    if found is None:
        raise SubmissionError("the project is not an article: no signed charter is recorded in it "
                              "(`auditpapers charter sign`)")
    return found


def file_findings(texts: dict[str, str], terms: tuple[str, ...]) -> dict[str, list[str]]:
    """Where the files hold a keep-out term or a hygiene finding. A term found is located, not repeated."""
    found: dict[str, list[str]] = {"hygiene": [], "keep_out": []}
    for name, text in texts.items():
        found["hygiene"] += [f"{name}, {finding}" for finding in hygiene.findings(text)]
        found["keep_out"] += [f"{name}, line {line}" for line in keepout.lines(text, terms)]
    return found


def bundle_hash(folder: str | Path) -> str:
    """The hash of a bundle: the name and the bytes of each of its files."""
    return sha256_json({path.name: sha256_bytes(path.read_bytes()) for path in sorted(Path(folder).iterdir())
                        if path.is_file()})


def _approved(db: Database, project_id: str, build_id: str) -> bool:
    return db.one("SELECT 1 AS yes FROM approval WHERE project_id = ? AND gate = 4 AND subject_type = "
                  "'manuscript_build' AND subject_id = ? AND state = 'approved'", (project_id, build_id)) is not None


def checklist(db: Database, project_id: str, manuscript_id: str, home: str | Path) -> dict:
    """The items of the submission checklist for the newest build of a manuscript. Writes nothing.

    Returns the build, the items (``key``, ``state``, ``what``) and the keys that failed.
    """
    venue = _article(db, project_id)["body"]["venue"]
    home = Path(home)
    items: list[dict] = []

    def say(key: str, state: str, what: str) -> None:
        items.append({"key": key, "state": state, "what": what})

    newest = manuscript_review.newest_build(db, project_id, manuscript_id)
    if newest is None:
        say("build", FAILED, "the manuscript has no build (`auditpapers manuscript build`)")
        return {"build": None, "items": items, "failed": ["build"]}
    build = db.one("SELECT * FROM manuscript_build WHERE project_id = ? AND id = ?", (project_id, newest["id"]))
    approved = _approved(db, project_id, build["id"])
    wrong = ([] if approved else ["it is not approved at gate 4"]) + (["it is stale"] if build["stale"] else [])
    say("build", FAILED if wrong else PASSED,
        f"the newest build is {build['id']}: " + ("; ".join(wrong) if wrong else "approved at gate 4, not stale"))
    changed = [problem for problem in manuscript_build.verify(db, project_id, build["id"], home)
               if not problem.startswith("the build is stale")]
    say("files", FAILED if changed else PASSED,
        "; ".join(changed) if changed else "the text and the bibliography are the files the build wrote")
    review = manuscript_review.state(db, project_id, manuscript_id)
    say("review", PASSED if review["closed"] else FAILED,
        ("the internal review is " if review["closed"] else "the internal review: ")
        + manuscript_review.sentence(review))

    texts = {}
    for name, uri in (("main.tex", build["tex_uri"]), ("references.bib", build["bib_uri"])):
        path = home / uri
        if path.is_file():
            texts[name] = path.read_text(encoding="utf-8", errors="replace")
    try:
        terms, listed = keepout.terms(db, project_id, home)
        unread = None if listed else "no keep-out list is on record (`auditpapers article keep-out`)"
    except keepout.KeepOutError as error:
        terms, listed, unread = (), None, str(error)
    found = file_findings(texts, terms)
    made = json.loads(build["made_from_json"]).get("keep_out") or {}
    other = ""
    if listed is not None and made.get("record") != listed["id"]:
        other = f" (the build was checked against another list: build again to have it checked against {listed['id']})"
    if unread:
        say("keep_out", FAILED, unread)
    elif found["keep_out"]:
        say("keep_out", FAILED, "a term of the keep-out list is in " + "; ".join(found["keep_out"]) + other)
    else:
        say("keep_out", PASSED, f"no term of the keep-out list on record ({listed['id']}, {listed['terms']} term(s)) "
                                f"is in a file of the build{other}")
    say("hygiene", FAILED if found["hygiene"] else PASSED,
        "; ".join(found["hygiene"]) if found["hygiene"] else
        "no address, personal path, person or secret was found in a file of the build")
    no_statement = [finding.message for finding in manuscript_lint.lint(texts.get("main.tex", ""))
                    if finding.rule == "M004"]
    say("ai_statement", FAILED if no_statement or "main.tex" not in texts else PASSED,
        "; ".join(no_statement) if no_statement else
        "the statement of the use of AI is in the text, before the first section")

    template = (venue.get("template") or "").strip()
    say("template_named", PASSED if template else FAILED,
        f"the charter names the venue's template: {template}" if template else "the charter names no template")
    say("template_followed", OWNERS, "whether the text follows that template is not checked by code")
    policy = venue["ai_policy"]
    say("ai_policy", OWNERS, f"the venue's policy on AI, as read on {policy['read_on']} at {policy['url']}: "
                             f"\"{policy['quoted_text']}\". Whether the text and its statement comply is yours to say")
    say("ai_footnote", OWNERS, "whether that policy asks for a first-page footnote on the use of AI: the build writes "
                               "the statement before the first section and no footnote")
    limit = venue.get("page_limit")
    say("page_limit", OWNERS, f"the venue's limit is {limit} pages; not checked: no PDF is made here" if limit else
        "the charter states no page limit; not checked: no PDF is made here")
    for number, asked in enumerate(venue.get("requirements") or [], 1):
        say(f"requirement_{number}", OWNERS, f"the venue asks for {asked['asks']}: \"{asked['quoted_text']}\" "
                                             f"({asked['url']})")
    return {"build": build["id"], "items": items, "failed": [item["key"] for item in items if item["state"] == FAILED]}


def bundles(db: Database, project_id: str) -> list[dict]:
    """The bundles of the project, oldest first: the artifact, its build and manuscript, whether it is stale.

    A bundle and a release are both artifacts of kind `package`. A bundle is the one that depends on a
    build (its dependency row, which is also how the guard of migration 017 knows it; its format is
    `folder`); a release has format `release` and depends on nothing, so it never goes stale.
    """
    return db.query(
        "SELECT a.id AS bundle, a.uri, a.sha256, a.stale, b.id AS build, b.manuscript_id AS manuscript, "
        "b.stale AS build_stale FROM artifact a JOIN dependency d ON d.dependent_id = a.id "
        "AND d.dependent_type = 'artifact' AND d.depends_on_type = 'manuscript_build' "
        "AND d.project_id = a.project_id JOIN manuscript_build b ON b.id = d.depends_on_id "
        "WHERE a.project_id = ? AND a.kind = 'package' ORDER BY a.created_at, a.id", (project_id,))


def bundle(db: Database, project_id: str, manuscript_id: str, home: str | Path, prov: Provenance) -> dict:
    """Export the newest build of the manuscript as a submission bundle, or refuse and write nothing.

    A second export of the same build returns the bundle already made, when it still holds.
    Returns the artifact's id, the folder, its hash, the build, ``already``, and ``owners``: how
    many items of the checklist it ran are left to the owner's judgment.
    """
    if prov.actor.startswith("agent:"):
        raise SubmissionError("a bundle is exported by a person or a tool, never by an agent")
    home = Path(home)
    # If the transaction fails, its COMMIT included, the folder made here is removed: no folder is left
    # that no row names. `written` is set only once that folder exists, so an earlier bundle that
    # `folder` names in the loop is never removed.
    written: Path | None = None
    try:
        with db.tx():
            found = checklist(db, project_id, manuscript_id, home)
            if found["failed"]:
                said = "; ".join(f"{item['key']}: {item['what']}" for item in found["items"]
                                 if item["state"] == FAILED)
                raise SubmissionError(f"the bundle was not exported: {said}")
            owners = sum(item["state"] == OWNERS for item in found["items"])
            build = db.one("SELECT * FROM manuscript_build WHERE project_id = ? AND id = ?",
                           (project_id, found["build"]))
            for row in bundles(db, project_id):
                folder = home / row["uri"]
                if row["build"] == build["id"] and not row["stale"] and folder.is_dir() \
                        and bundle_hash(folder) == row["sha256"]:
                    return {"bundle": row["bundle"], "folder": folder, "sha256": row["sha256"],
                            "build": build["id"], "already": True, "owners": owners}
            bundle_id = store.new_row_id("artifact")
            folder = home / FOLDER / manuscript_id / bundle_id
            folder.mkdir(parents=True, exist_ok=False)
            written = folder
            for name, uri in zip(FILES, (build["tex_uri"], build["bib_uri"]), strict=True):
                shutil.copyfile(home / uri, folder / name)
            digest = bundle_hash(folder)
            maker = Provenance(ACTOR, f"bundle of {build['id']} asked by {prov.actor}",
                               run_ref=prov.run_ref or bundle_id)
            store.insert(db, "artifact", {
                "id": bundle_id, "project_id": project_id, "run_id": None, "kind": "package",
                "uri": folder.relative_to(home).as_posix(), "sha256": digest, "format": "folder",
                "bytes": sum((folder / name).stat().st_size for name in FILES)}, maker)
            store.insert(db, "dependency", {"project_id": project_id, "dependent_type": "artifact",
                                            "dependent_id": bundle_id, "depends_on_type": "manuscript_build",
                                            "depends_on_id": build["id"]}, maker)
    except BaseException:
        if written is not None:
            shutil.rmtree(written, ignore_errors=True)
        raise
    return {"bundle": bundle_id, "folder": folder, "sha256": digest, "build": build["id"], "already": False,
            "owners": owners}


def record(db: Database, project_id: str, bundle_id: str, submitted_on: str, home: str | Path, prov: Provenance, *,
           reference: str | None = None) -> dict:
    """Record that the owner submitted this bundle to the venue of the charter in force, on that day."""
    if not prov.actor.startswith("human:"):
        raise SubmissionError("a submission is recorded by the person who submitted")
    venue = _article(db, project_id)["body"]["venue"]["name"]
    try:
        day = datetime.date.fromisoformat(submitted_on)
        if day.isoformat() != submitted_on:
            raise ValueError(submitted_on)
    except (TypeError, ValueError):
        raise SubmissionError("the day of the submission is written YYYY-MM-DD") from None
    if day > datetime.date.today() + datetime.timedelta(days=1):       # a day of slack for the time zone of the venue
        raise SubmissionError(f"{submitted_on} has not come: a submission is recorded after it was made")
    with db.tx():
        row = next((item for item in bundles(db, project_id) if item["bundle"] == bundle_id), None)
        if row is None:
            raise SubmissionError(f"{bundle_id} is not a bundle of this project (`auditpapers article bundle`)")
        if db.one("SELECT 1 AS yes FROM venue_submission WHERE bundle_id = ?", (bundle_id,)):
            raise SubmissionError(f"{bundle_id} is already recorded as submitted")
        if row["stale"] or row["build_stale"]:
            raise SubmissionError(f"the build of {bundle_id} went stale: build again, have it read, export a new bundle")
        if not _approved(db, project_id, row["build"]):
            raise SubmissionError(f"the build of {bundle_id} is not approved at gate 4")
        folder = Path(home) / row["uri"]
        if not folder.is_dir() or bundle_hash(folder) != row["sha256"]:
            raise SubmissionError(f"the folder {row['uri']} is not the bundle that was exported as {bundle_id}: "
                                  "export it again")
        build = db.one("SELECT tex_sha256 FROM manuscript_build WHERE project_id = ? AND id = ?",
                       (project_id, row["build"]))
        submission = store.insert(db, "venue_submission", {
            "project_id": project_id, "manuscript_id": row["manuscript"], "build_id": row["build"],
            "tex_sha256": build["tex_sha256"], "bundle_id": bundle_id, "bundle_sha256": row["sha256"],
            "venue": venue, "submitted_on": submitted_on, "reference": (reference or "").strip() or None}, prov)
    return {"submission": submission, "venue": venue, "build": row["build"], "submitted_on": submitted_on}


def state(db: Database, project_id: str) -> dict:
    """Where the submission of the project stands: its bundles, its recorded submissions, and whether one holds."""
    exported = bundles(db, project_id)
    rows = db.query(
        "SELECT s.id, s.bundle_id AS bundle, s.build_id AS build, s.venue, s.submitted_on, s.reference, "
        "b.stale AS build_stale FROM venue_submission s JOIN manuscript_build b ON b.id = s.build_id "
        "WHERE s.project_id = ? ORDER BY s.created_at, s.id", (project_id,))
    holds = [row for row in rows if not row["build_stale"] and _approved(db, project_id, row["build"])]
    return {"bundles": exported, "submissions": rows, "holding": holds, "closed": bool(holds)}


def sentence(found: dict) -> str:
    """What `state` found, in one sentence."""
    if found["holding"]:
        last = found["holding"][-1]
        named = f" as {last['reference']}" if last["reference"] else ""
        return f"the build {last['build']} was submitted to {last['venue']} on {last['submitted_on']}{named}"
    if found["submissions"]:
        last = found["submissions"][-1]
        return (f"the build submitted to {last['venue']} on {last['submitted_on']} ({last['build']}) went stale or "
                "lost its approval: what was sent no longer stands on the records")
    fresh = [row for row in found["bundles"] if not row["stale"]]
    if fresh:
        return (f"the bundle {fresh[-1]['bundle']} of the build {fresh[-1]['build']} is exported; no submission is "
                "recorded (`auditpapers article submitted`, after you submit by hand)")
    if found["bundles"]:
        return "every bundle exported went stale with its build: export a new one (`auditpapers article bundle`)"
    return "no bundle was exported (`auditpapers article checklist`, then `auditpapers article bundle`)"
