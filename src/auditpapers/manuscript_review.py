"""The internal review of a manuscript (phase 9): readings, comments and the owner's answers.

    found = record_round(db, project_id, build_id, "statistician", provider=..., model=..., family=...,
                         answer=..., run_ref=...)
    resolve(db, project_id, comment_id, "fix", "The sentence will name the split.", owner)
    state(db, project_id, manuscript_id)["closed"]

A reading is one profile, run on one model family, reading one build of a manuscript. What it
says is a set of comments, each a proposal that points at one thing of that build: a statement,
a claim a statement rests on, the run of a metric a statement prints, a section, or a citation.
A comment that points at nothing of the build is refused and kept with the reading that made it.

Who may read (`judge_problem`):

  - no judge is of the family that wrote the text (ADR-047). Who wrote a statement is read from
    the record of the call that proposed it (`task`), for every wording of the statement, not
    only the one in the text; the provider that wrote is refused whatever family it declares,
    and a statement written in an agent's name with no call on record keeps every judge out;
  - a build that is stale is not read; a judge (a profile on a family) reads a build once, and
    at most three builds of a manuscript that are not stale.

Only a person resolves a comment: fix, accept as a stated limitation, or reject, with a reason.
An answer is changed by giving another; the one given last is in force.

The phase is closed for a manuscript (`state`) when all of this holds:

  - its newest build is approved at gate 4 and is not stale;
  - every required profile read a build of it that is not stale, the board with two judges of
    two families. A reading of an earlier build counts (the owner's choice E2 of 2026-12-20): a
    reworded statement leaves the earlier build as it was read. A reading of a build that went
    stale does not: the records under that text changed;
  - no comment of the manuscript is without an answer, on whichever build it was made;
  - a judge one of whose comments was answered "fix" read a build made after that answer. After
    its third reading the fix is the owner's to check.

The order of two records of different tables is read from their ids, which sort by the time
they were made (`ids.new_id`); `created_at` is the time of the provenance, which a caller may
have made earlier.

Nothing here asks a model: `agents/manuscript_reviewer.py` does, and gives the answer to
`record_round`. Nothing here approves anything.

STATUS: tested on scratch databases with answers written by the tests; what real models have read
through the reviewer is said in `agents/manuscript_reviewer.py`.
"""

from __future__ import annotations

import json
from collections import Counter

from . import contracts, manuscript, store
from .db import Database
from .provenance import Provenance

ACTOR = manuscript.ACTOR
ROLE = "agent:manuscript-reviewer"
CONTRACT = "review_comments"

# Each profile is a lens on the same build: what this reading looks for, in the reviewer's prompt.
PROFILES = {
    "statistician": "You read as a statistician. Look at each test and each number: whether the test fits the "
                    "comparison it is used for, whether a difference is called significant only where a test of the "
                    "records says so, whether the correction for several comparisons is said, and whether a sentence "
                    "claims more than its number supports.",
    "results_auditor": "You read as an auditor of results. Take each sentence that states a result and compare it "
                       "with the record it is bound to: the value, the metric, the scale, the direction of the "
                       "comparison. Look for a sentence that states a result and rests on no record.",
    "reproducibility_assessor": "You read as someone who will try to reproduce the work from the text alone. Look "
                                "for what a reader would need and the text does not say: the data and its split, "
                                "the settings, the seeds, the stopping rule, the code that made each run.",
    "devils_advocate": "You read to argue the other side. For each conclusion, look for the strongest reason it "
                       "could be wrong or smaller than stated: another explanation, a comparison that is not fair, "
                       "a limit the text does not state.",
    "board": "You read as a member of the editorial board of an international venue would. Judge the article by the "
             "appraisal questions you are given, the ones it applied to the papers it reviewed, and say where it "
             "does not meet one. You have no veto: you comment.",
    "language_editor": "You read as a language editor. Look for a sentence that is unclear, ambiguous or says "
                       "something other than what it means to say. Leave the content to the other readers.",
}
BOARD = "board"
# The profiles that must have read for the phase to close (the owner's choice E3 of 2026-12-20);
# the language editor may read and is not required (ADR-047 made it the first cut).
REQUIRED = ("statistician", "results_auditor", "reproducibility_assessor", "devils_advocate", BOARD)
BOARD_FAMILIES = 2        # ADR-047: two judges of two families, neither the writer's
MAX_READINGS = 3          # of one judge, over the builds of one manuscript that are not stale
# The refusals of judge_problem and state, and the module docstring, say these two numbers in words.
# What a comment may point at: the target_kind of the contract review_comments, and the keys of targets().
TARGETS = ("statement", "claim", "run", "section", "citation")
RESOLUTIONS = ("fix", "limitation", "rejected")
# The family of the providers whose calls code can name. A provider that is not here (a stand-in,
# a gateway) has no known family: it is told apart by its name alone.
# `antigravity` is the Antigravity CLI pinned to one Gemini model by the model's name (its adapter refuses any other).
FAMILIES = {"claude-code": "anthropic", "codex": "openai", "antigravity": "google"}


class ReviewError(ValueError):
    """This reading, comment or answer is not recorded: the message says why."""


def _made(row_id: str) -> str:
    """The part of an id that sorts by the time the row was made, whatever its table."""
    return row_id.split("_", 1)[-1]


def made_after(row_id: str, other_id: str) -> bool:
    """Whether one row was made after another, read from their ids, whatever their tables."""
    return _made(row_id) > _made(other_id)


def _build(db: Database, project_id: str, build_id: str) -> dict:
    row = db.one("SELECT * FROM manuscript_build WHERE project_id = ? AND id = ?", (project_id, build_id))
    if row is None:
        raise ReviewError(f"{build_id} is not a build of this project")
    return row


def newest_build(db: Database, project_id: str, manuscript_id: str) -> dict | None:
    """The newest build of a manuscript, with the state of the newest request on it at gate 4."""
    build = db.one("SELECT id, stale, stale_reason FROM manuscript_build WHERE project_id = ? AND manuscript_id = ? "
                   "ORDER BY created_at DESC, id DESC LIMIT 1", (project_id, manuscript_id))
    if build is None:
        return None
    asked = db.one("SELECT id, state FROM approval WHERE project_id = ? AND gate = 4 AND subject_type = "
                   "'manuscript_build' AND subject_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",
                   (project_id, build["id"]))
    return {**build, "approval": asked and asked["id"], "state": asked and asked["state"]}


def build_to_read(db: Database, project_id: str, manuscript_id: str, build_id: str | None = None) -> str:
    """The id of the build a reviewer is to read: the one given, if it is a build of this
    manuscript, or the manuscript's newest. Refused when there is none."""
    if build_id is None:
        newest = newest_build(db, project_id, manuscript_id)
        if newest is None:
            raise ReviewError("the manuscript has no build to read: `auditpapers manuscript build`")
        return newest["id"]
    if db.one("SELECT id FROM manuscript_build WHERE project_id = ? AND manuscript_id = ? AND id = ?",
              (project_id, manuscript_id, build_id)) is None:
        raise ReviewError(f"{build_id} is not a build of this manuscript")
    return build_id


# -- who wrote the text, and what a comment may point at ---------------------------------------

def writers(db: Database, project_id: str, build_id: str) -> dict:
    """Who wrote the text of a build: the providers, their families, and what is not on record.

    Every wording of every statement of the build counts, not only the one in the text: a
    statement an agent drafted and the owner reworded was still drafted by that family.
    ``unknown`` lists the statements written in an agent's name with no call on record.
    """
    record = json.loads(_build(db, project_id, build_id)["made_from_json"])
    providers, unknown = set(), []
    for item in record["statements"]:
        for wording in manuscript.chain(db, project_id, item["statement"]):
            if not wording["actor"].startswith("agent:"):
                continue
            run = db.one("SELECT run_ref FROM statement WHERE project_id = ? AND id = ?",
                         (project_id, wording["id"]))["run_ref"]
            calls = db.query("SELECT DISTINCT provider FROM task WHERE project_id = ? AND role = ? AND run_ref = ? "
                             "AND status = 'ok'", (project_id, wording["actor"], run))
            if not calls:
                unknown.append(wording["id"])
            providers.update(row["provider"] for row in calls)
    return {"providers": sorted(providers),
            "families": sorted({FAMILIES[name] for name in providers if name in FAMILIES}),
            "unknown": unknown}


def targets(db: Database, project_id: str, build_id: str) -> dict[str, set[str]]:
    """What a comment on this build may point at, by kind: the ids, and for a section or a citation its key."""
    build = _build(db, project_id, build_id)
    record = json.loads(build["made_from_json"])
    outline = db.one("SELECT body_json FROM manuscript_outline WHERE project_id = ? AND id = ?",
                     (project_id, build["outline_id"]))
    # Each binding of the build's record is the list [kind, record, field, printed] (manuscript_build).
    bound = [(key, kind, record_id) for item in record["statements"]
             for key, (kind, record_id, _field, _printed) in item["bindings"].items()]
    metrics = sorted({record_id for _, kind, record_id in bound if kind == "metric"})
    runs = set()
    for metric_id in metrics:
        row = db.one("SELECT run_id FROM metric WHERE project_id = ? AND id = ?", (project_id, metric_id))
        if row and row["run_id"]:
            runs.add(row["run_id"])
    return {"statement": {item["statement"] for item in record["statements"]},
            "claim": {record_id for _, kind, record_id in bound if kind == "claim"},
            "run": runs,
            "section": {section["key"] for section in json.loads(outline["body_json"])["sections"]},
            "citation": {key for key, kind, _ in bound if kind == "citation"}}


def judge_problem(db: Database, project_id: str, build_id: str, profile: str, *, provider: str,
                  family: str) -> str | None:
    """Why this judge does not read this build, or None. See the module docstring."""
    if profile not in PROFILES:
        return f"'{profile}' is not a profile of the internal review: {', '.join(PROFILES)}"
    build = _build(db, project_id, build_id)
    if build["stale"]:
        return f"the build {build_id} is stale ({build['stale_reason']}): a stale build is not reviewed, build again"
    wrote = writers(db, project_id, build_id)
    if wrote["unknown"]:
        return ("who wrote " + ", ".join(wrote["unknown"]) + " is not on record (a statement in an agent's name "
                "with no recorded call): no judge can be shown to be of another family")
    if provider in wrote["providers"]:
        return f"the provider {provider} wrote statements of this build: no judge is the writer (ADR-047)"
    if family in wrote["families"]:
        return (f"statements of this build were written by the family {family}: no judge is of the family that "
                "wrote the text (ADR-047)")
    readings = db.query(
        "SELECT r.build_id FROM manuscript_review r JOIN manuscript_build b ON b.id = r.build_id "
        "WHERE r.project_id = ? AND r.manuscript_id = ? AND r.profile = ? AND r.family = ? AND b.stale = 0",
        (project_id, build["manuscript_id"], profile, family))
    if any(row["build_id"] == build_id for row in readings):
        return f"the {profile} of the family {family} already read the build {build_id}: a judge reads a build once"
    if len(readings) >= MAX_READINGS:
        return (f"the {profile} of the family {family} read three builds of this manuscript: what is left of its "
                "comments is the owner's to check")
    return None


# -- a reading ---------------------------------------------------------------------------------

def record_round(db: Database, project_id: str, build_id: str, profile: str, *, provider: str, model: str,
                 family: str, answer: dict, run_ref: str) -> dict:
    """Record one reading and its comments, or refuse and write nothing.

    ``answer``: what the judge said, in the contract ``review_comments``. A comment that points
    at nothing of the build is left out and kept in the reading's ``refused_json`` with why.
    Returns the id of the reading, the ids of the comments and the refused comments.
    """
    refused = judge_problem(db, project_id, build_id, profile, provider=provider, family=family)
    if refused:
        raise ReviewError(refused)
    found = contracts.errors_for(CONTRACT, answer)
    if found:
        raise ReviewError("the answer is not a set of review comments: " + "; ".join(found))
    if not answer["summary"].strip():
        raise ReviewError("the answer says nothing of the text as a whole")
    build = _build(db, project_id, build_id)
    known = targets(db, project_id, build_id)
    kept, left_out = [], []
    for item in answer["comments"]:
        if item["target"] in known[item["target_kind"]]:
            kept.append(item)
        else:
            left_out.append({"target_kind": item["target_kind"], "target": item["target"],
                             "severity": item["severity"], "comment": item["comment"],
                             "why": f"{item['target']} is not a {item['target_kind']} of this build"})
    source = f"review of {build_id} as {profile}"
    with db.tx():
        review_id = store.insert(db, "manuscript_review", {
            "project_id": project_id, "manuscript_id": build["manuscript_id"], "build_id": build_id,
            "profile": profile, "provider": provider, "model": model, "family": family,
            "summary": answer["summary"].strip(), "refused_json": left_out},
            Provenance(ACTOR, source, run_ref=run_ref))
        comments = [store.insert(db, "review_comment", {
            "project_id": project_id, "manuscript_id": build["manuscript_id"], "build_id": build_id,
            "review_id": review_id, "severity": item["severity"], "target_kind": item["target_kind"],
            "target_id": item["target"], "text": item["comment"], "resolve_by": item["resolve_by"],
            "failure_scenario": item["failure_scenario"]}, Provenance(ROLE, source, run_ref=run_ref))
            for item in kept]
    return {"review": review_id, "comments": comments, "refused": left_out}


def rounds(db: Database, project_id: str, manuscript_id: str) -> list[dict]:
    """The readings of a manuscript, in the order they were made, with whether their build is stale."""
    return db.query(
        "SELECT r.id, r.build_id, r.profile, r.provider, r.model, r.family, r.summary, r.refused_json, b.stale, "
        "(SELECT COUNT(*) FROM review_comment c WHERE c.review_id = r.id) AS comments "
        "FROM manuscript_review r JOIN manuscript_build b ON b.id = r.build_id "
        "WHERE r.project_id = ? AND r.manuscript_id = ? ORDER BY r.id", (project_id, manuscript_id))


# -- comments and the owner's answers ----------------------------------------------------------

def comments(db: Database, project_id: str, manuscript_id: str) -> list[dict]:
    """Every comment of a manuscript, in the order they were made, each with the answer in force (or none)."""
    rows = db.query(
        "SELECT c.id, c.build_id AS build, c.review_id AS review, r.profile, r.family, r.provider, c.severity, "
        "c.target_kind, c.target_id AS target, c.text, c.resolve_by, c.failure_scenario "
        "FROM review_comment c JOIN manuscript_review r ON r.id = c.review_id "
        "WHERE c.project_id = ? AND c.manuscript_id = ? ORDER BY c.id", (project_id, manuscript_id))
    for row in rows:
        answer = db.one("SELECT id, resolution, reason, statement_id, actor FROM comment_resolution "
                        "WHERE project_id = ? AND comment_id = ? ORDER BY id DESC LIMIT 1", (project_id, row["id"]))
        row.update({"resolution": answer and answer["resolution"], "reason": answer and answer["reason"],
                    "statement": answer and answer["statement_id"], "resolved_by": answer and answer["actor"],
                    "resolution_id": answer and answer["id"]})
    return rows


def resolve(db: Database, project_id: str, comment_id: str, resolution: str, reason: str, prov: Provenance, *,
            statement: str | None = None) -> str:
    """Record the owner's answer to one comment. Returns the id of the answer.

    ``statement``: for a limitation, the statement of the same manuscript that states it. The
    store refuses anyone who is not a person.
    """
    if resolution not in RESOLUTIONS:
        raise ReviewError(f"a comment is resolved as {', '.join(RESOLUTIONS)}, not '{resolution}'")
    if not isinstance(reason, str) or not reason.strip():
        raise ReviewError("an answer needs a reason: what is to change, the limitation, or why the comment is "
                          "rejected")
    row = db.one("SELECT manuscript_id FROM review_comment WHERE project_id = ? AND id = ?", (project_id, comment_id))
    if row is None:
        raise ReviewError(f"{comment_id} is not a comment of this project")
    if statement is not None:
        if resolution != "limitation":
            raise ReviewError("only a limitation names the statement that states it")
        stated = db.one("SELECT manuscript_id FROM statement WHERE project_id = ? AND id = ?",
                        (project_id, statement))
        if stated is None or stated["manuscript_id"] != row["manuscript_id"]:
            raise ReviewError(f"{statement} is not a statement of the manuscript the comment is on")
    return store.insert(db, "comment_resolution", {
        "project_id": project_id, "comment_id": comment_id, "resolution": resolution, "reason": reason.strip(),
        "statement_id": statement}, prov)


# -- where the review of a manuscript stands ---------------------------------------------------

def state(db: Database, project_id: str, manuscript_id: str) -> dict:
    """Where the internal review of one manuscript stands, and whether it is closed. See the module docstring.

    ``missing``: what is not there yet, one sentence each, the build first. ``open``: the comments
    without an answer. ``rereads``: the judges that are to read a build made after a fix.
    """
    build = newest_build(db, project_id, manuscript_id)
    read = rounds(db, project_id, manuscript_id)
    fresh = [row for row in read if not row["stale"]]
    said = comments(db, project_id, manuscript_id)
    missing = []
    if build is None:
        missing.append("the manuscript has no build to read (`manuscript build`)")
    elif build["stale"]:
        missing.append(f"the newest build {build['id']} is stale: build again")
    elif build["state"] != "approved":
        missing.append(f"the newest build {build['id']} is not approved at gate 4 "
                       f"({build['state'] or 'no request on it'})")
    readers = {profile: sorted({row["family"] for row in fresh if row["profile"] == profile}) for profile in PROFILES}
    for profile in REQUIRED:
        families = readers[profile]
        if profile == BOARD and len(families) < BOARD_FAMILIES:
            missing.append("the board is to read a build that is not stale with two judges of two families "
                           "(ADR-047): " + (f"read so far by {', '.join(families)}" if families else "none read yet"))
        elif not families:
            missing.append(f"the {profile} is to read a build that is not stale")
    readings = Counter((row["profile"], row["family"]) for row in fresh)
    rereads = []
    for item in said:
        judge = (item["profile"], item["family"])
        if item["resolution"] != "fix" or readings[judge] >= MAX_READINGS:
            continue
        if not any(made_after(row["build_id"], item["resolution_id"]) for row in fresh
                   if (row["profile"], row["family"]) == judge):
            rereads.append({"profile": item["profile"], "family": item["family"], "comment": item["id"]})
    unanswered = [item["id"] for item in said if item["resolution"] is None]
    answered = Counter(item["resolution"] for item in said if item["resolution"])
    return {"manuscript": manuscript_id, "build": build and build["id"], "rounds": len(read), "readers": readers,
            "comments": len(said), "answered": {name: answered[name] for name in RESOLUTIONS},
            "missing": missing, "open": unanswered, "rereads": rereads,
            "closed": not missing and not unanswered and not rereads}


def sentence(found: dict) -> str:
    """One sentence for what `state` found."""
    counted = ", ".join(f"{found['answered'][name]} {name}" for name in RESOLUTIONS)
    if found["closed"]:
        return (f"closed: every required profile read a build, the board with the families "
                f"{', '.join(found['readers'][BOARD])}; {found['comments']} comment(s), each answered ({counted})")
    said = list(found["missing"])
    if found["open"]:
        said.append(f"{len(found['open'])} comment(s) wait for the owner's answer (`manuscript comments`)")
    said += [f"the {item['profile']} of the family {item['family']} is to read a build made after the fix of "
             f"{item['comment']}" for item in found["rereads"]]
    return "; ".join(said)


def rubric(db: Database, project_id: str) -> list[dict]:
    """The appraisal questions of the article's review protocol, the newest that has them: the board's standard."""
    for row in db.query("SELECT body_json FROM protocol WHERE project_id = ? ORDER BY created_at DESC, id DESC",
                        (project_id,)):
        questions = json.loads(row["body_json"]).get("appraisal")
        if isinstance(questions, list) and questions:
            return [{"id": item["id"], "text": item["text"]} for item in questions]
    return []
