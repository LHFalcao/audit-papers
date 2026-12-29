"""The counts of a review, as records (decisions G9 and G10).

    counts(db, project_id, protocol_id) -> [(name, whole number)], as the tables stand now
    report(db, project_id, protocol_id, prov) -> one row per count, on the owner's order
    current(db, project_id, count_id) -> whether a count may still be printed
    count_problem(db, project_id, count_id) -> why it may not, in one sentence, or None

Code counts, with ``len`` and a walk over the owner's decisions; no model counts anything. The
names, in the order they are written (a name is split on ``:``; a search id, a stage, a criterion
id and a field name hold none):

  returned:<search>             the records the registry sent for the search (`search_run.n_hits`)
  kept:<search>                 those kept as papers of the review (its `search_hit` rows)
  papers                        the distinct papers of the review (`literature.inclusion`)
  from_leads                    those no search of this review found (a resolved lead of the
                                project, or a paper a person decided on)
  decided:<stage>               the papers the owner included or excluded at the stage, among those
                                that reached it; `unsure` is not a decision
  excluded:<stage>:<criterion>  those he excluded there under the criterion; one row for each
                                exclusion criterion of the protocol, a zero included
  not_retrieved                 included by title and abstract, no text stored
  included                      included at the last stage the protocol names
  field:<name>:yes | no | not_reported | no_answer
                                for each boolean extraction field, among the included papers, by
                                the owner's latest answer; a proposal of an extractor is no answer

The decisions and answers are those of one recorded version of the review protocol: a newly signed
version starts from zero. Every count of a review reads every resolved lead of its project
(`literature.found_papers`).

A report is the rows one run writes: they share ``report`` and the hash of the state they were
counted from (``state_sha256``: the protocol, the inclusion list with the owner's decisions, each
search with what it returned and kept, and the owner's answer rows for the boolean fields). A
proposal of an agent is in neither the counts nor the state. A count is current while it belongs
to the newest report of its review and the state is still the state of the database: any decision
of his makes every count of the report out of date, also those whose number did not move, and
`literature report` writes new rows. Writing a report marks stale what a manuscript wrote on an
earlier count whose number changed (the statements, the builds made from them; the approval of
such a build is cancelled). A statement that prints a number that did not change is left as it
is, and is bound again before the next build.

STATUS: tested on temporary databases with made-up papers, decisions and answers. No review of a
real article was counted with it.
"""

from __future__ import annotations

from . import invalidation, literature, store
from .db import Database
from .hashing import sha256_json
from .ids import new_id
from .provenance import Provenance

ACTOR = "tool:review-report"
ANSWERS = ("yes", "no", "not_reported", "no_answer")
OUT_OF_DATE = "the review changed since this count: run `literature report` again"
# What a count whose number changed reaches: the text that printed it and the builds made from that text.
_REACHES = frozenset({"statement", "manuscript_build"})


class ReportError(ValueError):
    """A report of a review that cannot be written."""


def _review(db: Database, project_id: str, protocol_id: str) -> tuple[dict, dict]:
    try:
        return literature._review_protocol(db, project_id, protocol_id)
    except literature.LiteratureError as error:
        raise ReportError(str(error)) from error


def excluded_by_criterion(listed: dict) -> dict[str, dict[str, int]]:
    """Per stage and criterion, how many papers of an inclusion list the owner excluded there."""
    excluded: dict[str, dict[str, int]] = {stage: {} for stage in listed["stages"]}
    for paper in listed["papers"]:
        if paper["state"] != "excluded":
            continue
        stage, decision = next((stage, found) for stage, found in paper["decisions"].items()
                               if found and found["verdict"] == "exclude")
        excluded[stage][decision["criterion"]] = excluded[stage].get(decision["criterion"], 0) + 1
    return excluded


def _searches(db: Database, project_id: str, protocol_id: str) -> list[dict]:
    """The searches of a review, oldest first, each with what it returned and the papers it kept."""
    return [{**run, "papers": sorted(hit["paper_id"] for hit in db.query(
        "SELECT paper_id FROM search_hit WHERE search_run_id = ?", (run["id"],)))} for run in db.query(
        "SELECT id, registry, query, n_hits FROM search_run WHERE project_id = ? AND protocol_id = ? ORDER BY id",
        (project_id, protocol_id))]


def _booleans(body: dict) -> list[str]:
    return [field["name"] for field in body["extraction_fields"] if field["type"] == "boolean"]


def _answers(db: Database, project_id: str, protocol_id: str, body: dict, included: list[str]) -> list[dict]:
    """The owner's latest answer row for each boolean field of each included paper, or None."""
    found = []
    for paper_id in included:
        status = literature.extraction_status(db, project_id=project_id, protocol_id=protocol_id, paper_id=paper_id)
        found += [{"paper_id": paper_id, "field": name, "owner": (status.get(name) or {}).get("owner")}
                  for name in _booleans(body)]
    return found


def _answer(owner: dict | None) -> str:
    if owner is None:
        return "no_answer"
    if not owner["reported"]:
        return "not_reported"
    return "yes" if owner["value_json"] == "true" else "no"


def counts(db: Database, project_id: str, protocol_id: str) -> list[tuple[str, int]]:
    """Every count of a review as the tables stand now, by name, in a fixed order. Writes nothing."""
    _, body = _review(db, project_id, protocol_id)
    listed = literature.inclusion(db, project_id=project_id, protocol_id=protocol_id)
    found: list[tuple[str, int]] = []
    searched: set[str] = set()
    for run in _searches(db, project_id, protocol_id):
        found += [(f"returned:{run['id']}", run["n_hits"]), (f"kept:{run['id']}", len(run["papers"]))]
        searched.update(run["papers"])
    papers = [paper["paper_id"] for paper in listed["papers"]]
    found += [("papers", len(papers)), ("from_leads", len([paper_id for paper_id in papers if paper_id not in searched]))]
    decided = dict.fromkeys(listed["stages"], 0)
    for paper in listed["papers"]:
        for stage in listed["stages"]:                  # a decision past the stage that decided is not read
            verdict = (paper["decisions"][stage] or {}).get("verdict")
            if verdict in ("include", "exclude"):
                decided[stage] += 1
            if verdict != "include":
                break
    excluded = excluded_by_criterion(listed)
    for stage in listed["stages"]:
        found.append((f"decided:{stage}", decided[stage]))
        found += [(f"excluded:{stage}:{criterion['id']}", excluded[stage].get(criterion["id"], 0))
                  for criterion in body["exclusion_criteria"]]
    found += [("not_retrieved", len(listed["not_retrieved"])), ("included", len(listed["included"]))]
    answers = _answers(db, project_id, protocol_id, body, listed["included"])
    for name in _booleans(body):
        given = [_answer(item["owner"]) for item in answers if item["field"] == name]
        found += [(f"field:{name}:{answer}", given.count(answer)) for answer in ANSWERS]
    return found


def state_sha256(db: Database, project_id: str, protocol_id: str) -> str:
    """The hash of what ``counts`` reads: a count is current while this is what it was counted from."""
    row, body = _review(db, project_id, protocol_id)
    listed = literature.inclusion(db, project_id=project_id, protocol_id=protocol_id)
    answers = _answers(db, project_id, protocol_id, body, listed["included"])
    return sha256_json({
        "protocol": row["sha256"], "list": listed["sha256"],
        "searches": [[run["id"], run["n_hits"], run["papers"]] for run in _searches(db, project_id, protocol_id)],
        "answers": [[item["paper_id"], item["field"], item["owner"] and item["owner"]["id"]] for item in answers]})


def newest(db: Database, project_id: str, protocol_id: str) -> dict | None:
    """The newest report of a review: its id, the state it was counted from and its rows; None without one."""
    last = db.one("SELECT report FROM review_count WHERE project_id = ? AND protocol_id = ? ORDER BY id DESC LIMIT 1",
                  (project_id, protocol_id))                  # ids sort in the order rows were written
    if last is None:
        return None
    rows = db.query("SELECT id, name, value, state_sha256 FROM review_count WHERE report = ? ORDER BY id",
                    (last["report"],))
    return {"report": last["report"], "state_sha256": rows[0]["state_sha256"],
            "counts": [{"id": row["id"], "name": row["name"], "value": row["value"]} for row in rows]}


def report(db: Database, project_id: str, protocol_id: str, prov: Provenance) -> dict:
    """Write the counts of a review as rows, on the owner's order.

    Returns ``{report, state_sha256, counts: [{id, name, value}], written, stale}``. When nothing
    the counts read changed since the newest report, nothing is written and that report is handed
    back (``written`` False). Otherwise the rows are written in the name of ``ACTOR``, and what a
    manuscript wrote on an earlier count of this review whose number is another now goes stale
    (``stale``: ``(kind, id)`` of the statements and builds marked).
    """
    if not prov.actor.startswith("human:"):
        raise ReportError("the owner orders a report of a review: it is not made by an agent or a tool")
    with db.tx():                       # what is counted is what is hashed
        row, _ = _review(db, project_id, protocol_id)
        if not row["signed"]:
            raise ReportError(f"version {row['version']} of the review protocol {row['name']} is not signed")
        state = state_sha256(db, project_id, protocol_id)
        former = newest(db, project_id, protocol_id)
        if former is not None and former["state_sha256"] == state:
            return {**former, "written": False, "stale": []}
        # every former report: a statement may be bound to a count of any of them
        earlier = db.query("SELECT id, name, value FROM review_count WHERE project_id = ? AND protocol_id = ? "
                           "ORDER BY id", (project_id, protocol_id))
        counted = counts(db, project_id, protocol_id)
        for name, value in counted:
            # A count is a whole number. SQLite refuses a fraction by a guard; PostgreSQL would round
            # it on the way in and store it, so the refusal is made here, before any row.
            if isinstance(value, bool) or not isinstance(value, int):
                raise ReportError(f"the count '{name}' is not a whole number: {value!r}")
        report_id = new_id("rep")
        writer = Provenance(ACTOR, f"review:{protocol_id} asked by {prov.actor}", run_ref=prov.run_ref or report_id)
        written = []
        for name, value in counted:
            count_id = store.insert(db, "review_count", {
                "project_id": project_id, "protocol_id": protocol_id, "report": report_id, "name": name,
                "value": value, "state_sha256": state}, writer)
            written.append({"id": count_id, "name": name, "value": value})
        now = {item["name"]: item["value"] for item in written}
        stale: list[tuple[str, str]] = []
        for old in earlier:
            if now.get(old["name"]) != old["value"]:
                became = now.get(old["name"], "no count")
                stale += invalidation.propagate(
                    db, project_id, "review_count", old["id"],
                    f"the count {old['name']} of the review {row['name']} was {old['value']} and is {became} in the "
                    f"report {report_id}", writer, only=_REACHES)
    return {"report": report_id, "state_sha256": state, "counts": written, "written": True, "stale": stale}


def _count(db: Database, project_id: str, count_id: str) -> dict | None:
    return db.one("SELECT * FROM review_count WHERE project_id = ? AND id = ?", (project_id, count_id))


def count_problem(db: Database, project_id: str, count_id: str) -> str | None:
    """Why a statement may not print this count now, in one sentence; None when it may."""
    row = _count(db, project_id, count_id)
    if row is None:
        return f"{count_id} is not a count of this project"
    last = newest(db, project_id, row["protocol_id"])
    state = state_sha256(db, project_id, row["protocol_id"])
    if last["report"] != row["report"] and last["state_sha256"] == state:
        again = [item["id"] for item in last["counts"] if item["name"] == row["name"]]
        return (f"the count {count_id} ({row['name']}) is of a former report: " + (
            f"the newest report holds it as {again[0]}; say the statement again with that count" if again
            else "the newest report has no count of that name"))
    if last["report"] != row["report"] or state != row["state_sha256"]:
        return f"the count {count_id} ({row['name']}): {OUT_OF_DATE}"
    return None


def current(db: Database, project_id: str, count_id: str) -> bool:
    """Whether a count belongs to the newest report of its review and the state it was counted from is
    still the state of the database."""
    return count_problem(db, project_id, count_id) is None


def about(db: Database, project_id: str, count_id: str) -> str:
    """What a count is, in words: for the writer and for whoever reads a build."""
    row = _count(db, project_id, count_id)
    if row is None:
        raise ReportError(f"{count_id} is not a count of this project")
    review = _review(db, project_id, row["protocol_id"])[0]["name"]
    kind, _, rest = row["name"].partition(":")
    if kind in ("returned", "kept"):
        search = db.one("SELECT registry FROM search_run WHERE id = ?", (rest,))
        registry = search["registry"] if search else "a"
        if kind == "returned":
            return f"the records the {registry} search {rest} of the review {review} returned"
        return f"the records of the {registry} search {rest} of the review {review} kept as papers"
    if kind == "decided":
        return f"the papers the owner included or excluded at {rest} in the review {review}"
    if kind == "excluded":
        stage, _, criterion = rest.partition(":")
        return f"the papers excluded under {criterion} at {stage} in the review {review}"
    if kind == "field":
        name, _, answer = rest.partition(":")
        if answer == "no_answer":
            return f"the included papers of the review {review} with no answer of the owner for {name}"
        if answer == "not_reported":
            return f"the included papers of the review {review} that do not report {name}, by the owner's answer"
        return f"the included papers of the review {review} where {name} is {answer}, by the owner's answer"
    return {"papers": f"the distinct papers of the review {review}",
            "from_leads": f"the papers of the review {review} that no search of it found",
            "not_retrieved": f"the papers of the review {review} included by title and abstract whose text was "
                             "never retrieved",
            "included": f"the papers included in the review {review}"}.get(row["name"], f"{row['name']} of the "
                                                                                         f"review {review}")
