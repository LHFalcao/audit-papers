"""The records of a manuscript (ADR-060): its outline, its statements, and the bindings that tie a statement to evidence.

    paper = create(db, project_id, "article", owner)
    found = record_outline(db, project_id, paper, {"sections": [...], "open": [...]}, owner)
    # the owner approves found["approval"] at gate 1 (inbox approve)
    add_statement(db, project_id, paper, "results", r"The model reaches \\res{m1}.",
                  [{"key": "m1", "kind": "metric", "record": metric_id}], prov)

**The outline.** Before any drafting, the owner approves the outline at gate 1: the sections in
order, what each one is to say, whose each one is, and the open list of what only the owner can
supply. A statement is recorded only in a section of the outline approved last. An outline is
never edited: a change is a new version, approved again. A section keeps its key and its role
(introduction, methods, results, discussion, other) from the first outline that names it, even when the owner
rejects that version: the sections are recorded with the version, so a key recorded with the wrong role is
replaced by a new key.

**Statements.** A statement holds a result macro (`\\res{<key>}`) or a citation only when every
key in it has a binding; a binding is given with the statement, or taken from another current
statement of the manuscript, not stale, that binds the same key, and checked again either way. A key means
the same record in every current statement that holds it; a citation key names one paper, and a
paper has one key. The text is read by `manuscript_text` (a closed list of commands) and by the
manuscript check (`manuscript_lint`): what the build would refuse is refused here, when the
statement is recorded, not left for the build.

**Bindings.** A binding names a current metric of a final run, a recorded test of a hypothesis
(with the number of it the macro prints), a judged claim that is not stale, a citation (the
link between a claim and the words of a passage, verified at the four levels, the fourth by a
person), or a count of a review: a row of its newest report, while nothing the report read has
changed (`literature_report`). A claim may also be bound without a key in the text: the statement
rests on it. A statement of a review is bound while the grade it holds is the grade the owner's
judgments give now (`review_conclusions.current_problem`).

**Who writes.** A statement records who wrote it: a person or an agent. The writer (an agent)
writes only in a methods or results section, and revises or withdraws only what an agent wrote.
A binding is written in the name of the person who recorded the statement, or of this module:
never of an agent. A statement's text is never edited: a new wording supersedes the old one and
takes its place; a withdrawal supersedes it with the reason.

**Staleness.** A statement depends on every record it is bound to. When one of them is
invalidated (`invalidation.propagate`), the statement is marked stale, and a build that holds
it fails until the statement is revised or withdrawn (`to_revise`).

Nothing here formats a number or writes LaTeX: that is the build (`manuscript_build`), with the
rule of how a value is printed in `manuscript_text.format_value`, which a binding is checked with.
"""

from __future__ import annotations

import json
import math
from typing import Any

from . import (
    approvals,
    charter,
    conclusions,
    literature,
    literature_report,
    manuscript_lint,
    manuscript_text,
    results,
    review_conclusions,
    store,
)
from .db import Database
from .hashing import sha256_json
from .provenance import Provenance

ACTOR = "tool:manuscript"
ROLES = ("introduction", "methods", "results", "discussion", "other")
# ADR-060: the writer proposes statements for the methods and the results.
WRITER_ROLES = ("methods", "results")
KINDS = ("metric", "analysis", "claim", "citation", "count")
# The tests of a hypothesis a statement may be bound to: the study's, and the pilot's.
TESTS = ("hypothesis_test", "diebold_mariano")
# What the result macro may print of a test, and where the number is in its record.
FIELDS = {
    "p_value": (("p_value",), ("result", "p_value")),
    "adjusted_p_value": (("adjusted_p_value",),),
    "statistic": (("result", "statistic"),),
    "mean_difference": (("result", "mean_difference"),),
    "n": (("result", "n"),),
    "alpha": (("alpha",),),
}
OUTLINE_GATE = 1
OUTLINE_SUBJECT = "manuscript_outline"
# What a statement depends on, by the kind of its binding.
_DEPENDS = {"metric": "metric", "analysis": "analysis", "claim": "claim", "citation": "claim_passage",
            "count": "review_count"}
_PRINTED = ("metric", "analysis", "count")


class ManuscriptError(ValueError):
    """A manuscript, an outline or a statement cannot be recorded as asked."""


# -- the manuscript and its outline --------------------------------------------------------------

def _not_an_agent(prov: Provenance, what: str) -> None:
    if prov.actor.startswith("agent:"):
        raise ManuscriptError(f"{what} is the owner's: an agent proposes statements only")


def create(db: Database, project_id: str, name: str, prov: Provenance) -> str:
    """Open a manuscript of the project. One name, one manuscript."""
    _not_an_agent(prov, "opening a manuscript")
    if not isinstance(name, str) or not name.strip():
        raise ManuscriptError("a manuscript needs a name")
    refused = charter.claimed_without_charter(db, project_id)
    if refused:
        raise ManuscriptError(f"no manuscript is opened here: {refused}")
    if db.one("SELECT id FROM manuscript WHERE project_id = ? AND name = ?", (project_id, name)):
        raise ManuscriptError(f"the project already has a manuscript named '{name}'")
    return store.insert(db, "manuscript", {"project_id": project_id, "name": name}, prov)


def _manuscript(db: Database, project_id: str, manuscript_id: str) -> dict:
    row = db.one("SELECT * FROM manuscript WHERE project_id = ? AND id = ?", (project_id, manuscript_id))
    if row is None:
        raise ManuscriptError(f"{manuscript_id} is not a manuscript of this project")
    return row


def outline_problems(body: Any) -> list[str]:
    """What is wrong with the body of an outline; an empty list when nothing is."""
    if not isinstance(body, dict):
        return ["an outline is a mapping with 'sections' and 'open'"]
    wrong = [f"an outline has no field '{name}'" for name in sorted(map(str, set(body) - {"sections", "open"}))]
    sections, open_list = body.get("sections"), body.get("open")
    if not isinstance(sections, list) or not sections:
        wrong.append("an outline lists its sections, in order")
        sections = []
    if not isinstance(open_list, list) or not all(isinstance(item, str) and item.strip() for item in open_list):
        wrong.append("'open' lists what only the owner can supply, one non-empty line each (it may be empty)")
    keys = []
    for number, section in enumerate(sections, 1):
        if not isinstance(section, dict):
            wrong.append(f"section {number} is not a mapping")
            continue
        wrong += [f"section {number} has no field '{name}'"
                  for name in sorted(map(str, set(section) - {"key", "title", "role", "says"}))]
        key, title, role, says = (section.get(name) for name in ("key", "title", "role", "says"))
        if not isinstance(key, str) or not manuscript_text.is_key(key):
            wrong.append(f"section {number}: '{key}' is not a key a section can have")
        elif key in keys:
            wrong.append(f"section {number}: the key '{key}' is used twice")
        else:
            keys.append(key)
        if not isinstance(title, str) or not title.strip():
            wrong.append(f"section {number} has no title")
        else:
            reading = manuscript_text.read(title)
            if reading.results or reading.cited:
                wrong.append(f"section {number}: a title holds no result and no citation")
            wrong += [f"section {number}, title: {problem}" for problem in reading.problems]
            if not reading.problems:
                # Without the keep-out list: an outline is checked on its own, and is given none. A kept-out
                # term in a title is found later, by the build, whose check reads the whole text, titles included.
                wrong += [f"section {number}, title: {finding}" for finding in lint_statement(title, reading)]
        if role not in ROLES:
            wrong.append(f"section {number}: the role is one of {', '.join(ROLES)}")
        if not isinstance(says, str) or not says.strip():
            wrong.append(f"section {number}: say what the section is to say")
    return wrong


def protocol_of(db: Database, project_id: str) -> str:
    """The hash of the newest signed protocol of the project, or "unsigned": what a request at a gate is tied to."""
    row = db.one("SELECT sha256 FROM protocol WHERE project_id = ? AND signed = 1 ORDER BY created_at DESC, id DESC "
                 "LIMIT 1", (project_id,))
    return row["sha256"] if row else "unsigned"


def record_outline(db: Database, project_id: str, manuscript_id: str, body: dict, prov: Provenance) -> dict:
    """Record a version of the outline and send it to gate 1, where the owner approves it.

    Returns the outline's id, its version, the sections it names for the first time, and the
    id of the approval request. The sections are recorded with the version, not when it is
    approved: a version the owner rejects still fixes the role of each section it named.
    """
    _not_an_agent(prov, "the outline")
    with db.tx():
        _manuscript(db, project_id, manuscript_id)
        wrong = outline_problems(body)
        known = {row["key"]: row for row in db.query(
            "SELECT key, role FROM manuscript_section WHERE manuscript_id = ?", (manuscript_id,))}
        if not wrong:
            wrong += [f"the section '{section['key']}' has the role {known[section['key']]['role']}: its role stays; "
                      "give a new key to a section of another role"
                      for section in body["sections"]
                      if section["key"] in known and known[section["key"]]["role"] != section["role"]]
        if wrong:
            raise ManuscriptError("the outline was not recorded: " + "; ".join(wrong))
        version = db.one("SELECT COALESCE(MAX(version), 0) AS n FROM manuscript_outline WHERE manuscript_id = ?",
                         (manuscript_id,))["n"] + 1
        digest = sha256_json(body)
        outline_id = store.insert(db, "manuscript_outline", {
            "project_id": project_id, "manuscript_id": manuscript_id, "version": version, "body_json": body,
            "body_sha256": digest}, prov)
        added = []
        for section in body["sections"]:
            if section["key"] not in known:
                store.insert(db, "manuscript_section", {
                    "project_id": project_id, "manuscript_id": manuscript_id, "outline_id": outline_id,
                    "key": section["key"], "role": section["role"]}, prov)
                added.append(section["key"])
        requester = Provenance(ACTOR, f"manuscript:{manuscript_id}", run_ref=prov.run_ref or outline_id)
        approval = approvals.request(
            db, project_id=project_id, gate=OUTLINE_GATE, action="approve_outline", subject_type=OUTLINE_SUBJECT,
            subject_id=outline_id,
            bundle={"code": digest, "data": sha256_json([manuscript_id, version]),
                    "config": sha256_json(body["open"])},
            max_budget_usd=0.0, protocol_sha256=protocol_of(db, project_id), prov=requester)
    return {"outline": outline_id, "version": version, "new_sections": added, "approval": approval}


def outline(db: Database, project_id: str, manuscript_id: str) -> dict | None:
    """The outline the owner approved last: its sections in order, with their ids, and the open list.

    None when no version of the outline is approved. An approval counts only for the exact body
    it was given for.
    """
    rows = db.query(
        "SELECT o.id, o.version, o.body_json, o.body_sha256, a.bundle_json FROM manuscript_outline o "
        "JOIN approval a ON a.subject_type = ? AND a.subject_id = o.id AND a.project_id = o.project_id "
        "WHERE o.project_id = ? AND o.manuscript_id = ? AND a.gate = ? AND a.state = 'approved' "
        "ORDER BY o.version DESC, a.created_at DESC", (OUTLINE_SUBJECT, project_id, manuscript_id, OUTLINE_GATE))
    row = next((row for row in rows if json.loads(row["bundle_json"]).get("code") == row["body_sha256"]
                and sha256_json(json.loads(row["body_json"])) == row["body_sha256"]), None)
    if row is None:
        return None
    body = json.loads(row["body_json"])
    anchors = {a["key"]: a for a in db.query(
        "SELECT id, key, role FROM manuscript_section WHERE manuscript_id = ?", (manuscript_id,))}
    sections = [{**section, "position": number, "section_id": anchors[section["key"]]["id"]}
                for number, section in enumerate(body["sections"], 1)]
    return {"id": row["id"], "version": row["version"], "sections": sections, "open": body["open"],
            "body_sha256": row["body_sha256"]}


def outline_at_gate(db: Database, row: dict) -> dict | None:
    """The outline a request of gate 1 is about, as it is stored, approved or not: its version, its
    sections and the open list. None when the request names no outline of its project."""
    stored = db.one("SELECT version, body_json FROM manuscript_outline WHERE project_id = ? AND id = ?",
                    (row["project_id"], row["subject_id"]))
    if stored is None:
        return None
    body = json.loads(stored["body_json"])
    return {"version": stored["version"], "sections": body.get("sections", []), "open": body.get("open") or []}


# -- reading what is recorded ------------------------------------------------------------------

_CURRENT = ("NOT EXISTS (SELECT 1 FROM statement n WHERE n.supersedes_id = s.id) AND s.withdrawn = 0")


def statements(db: Database, project_id: str, manuscript_id: str) -> list[dict]:
    """The current statements of the manuscript: a revised or withdrawn one is left out.

    In the order of the outline approved last, then of their place in the section; a statement
    whose section that outline no longer has comes after, with ``in_outline`` false.
    """
    rows = db.query(
        "SELECT s.id, s.section_id, c.key AS section, c.role, s.position, s.text, s.stale, s.stale_reason, "  # nosec B608 - only the constant _CURRENT is inserted
        "s.actor, s.supersedes_id, s.created_at FROM statement s JOIN manuscript_section c ON c.id = s.section_id "
        f"WHERE s.project_id = ? AND s.manuscript_id = ? AND {_CURRENT} "
        "ORDER BY s.position, s.created_at, s.id", (project_id, manuscript_id))
    current = outline(db, project_id, manuscript_id)
    order = {section["key"]: section["position"] for section in (current["sections"] if current else [])}
    for row in rows:
        row["in_outline"] = row["section"] in order
    return sorted(rows, key=lambda row: (row["section"] not in order, order.get(row["section"], 0), row["section"],
                                         row["position"]))


def bindings(db: Database, project_id: str, statement_id: str) -> dict:
    """What each key of one statement is bound to: ``{key: {"kind", "record", "field", "binding"}}``."""
    rows = db.query("SELECT id, key, kind, record_id, field FROM binding WHERE project_id = ? AND statement_id = ? "
                    "ORDER BY created_at, id", (project_id, statement_id))
    return {row["key"]: {"kind": row["kind"], "record": row["record_id"], "field": row["field"],
                         "binding": row["id"]} for row in rows}


def chain(db: Database, project_id: str, statement_id: str) -> list[dict]:
    """The wordings of one statement, from the first to this one: who wrote each, and when."""
    found = []
    current = statement_id
    while current:
        row = db.one("SELECT id, text, actor, withdrawn, supersedes_id, created_at FROM statement "
                     "WHERE project_id = ? AND id = ?", (project_id, current))
        if row is None:
            break
        found.append(row)
        current = row["supersedes_id"]
    return list(reversed(found))


def bindings_in_force(db: Database, project_id: str, manuscript_id: str) -> list[dict]:
    """The bindings of the current statements that are not stale, in the order they were written.

    Each row: ``key``, ``kind``, ``record_id``, ``field`` and ``statement_id``.
    """
    return db.query(
        "SELECT b.key, b.kind, b.record_id, b.field, b.statement_id FROM binding b JOIN statement s "  # nosec B608 - only the constant _CURRENT is inserted
        f"ON s.id = b.statement_id WHERE b.project_id = ? AND b.manuscript_id = ? AND {_CURRENT} AND s.stale = 0 "
        "ORDER BY b.created_at, b.id", (project_id, manuscript_id))


def _current_keys(db: Database, project_id: str, manuscript_id: str, leaving: str | None) -> dict:
    """``{key: [binding, ...]}`` over the current statements that are not stale, but ``leaving``."""
    found: dict[str, list[dict]] = {}
    for row in bindings_in_force(db, project_id, manuscript_id):
        if row["statement_id"] != leaving:
            found.setdefault(row["key"], []).append(row)
    return found


def _ever_bound(db: Database, project_id: str, manuscript_id: str, key: str) -> bool:
    """Whether the key was bound at least once in the manuscript, in a statement of any state."""
    return db.one("SELECT 1 AS found FROM binding WHERE project_id = ? AND manuscript_id = ? AND key = ?",
                  (project_id, manuscript_id, key)) is not None


# -- what a record must be to be bound -----------------------------------------------------------

def analysis_value(result: dict, field: str) -> float | None:
    """The number ``field`` of a recorded test, or None when the test has none."""
    for path in FIELDS.get(field, ()):
        value: Any = result
        for step in path:
            value = value.get(step) if isinstance(value, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isfinite(value):
            return value
    return None


def _unprintable(value: Any, field: str) -> str | None:
    """Why the build could not print this value truthfully; None when it can. The build prints
    with the same rule (`manuscript_text.format_value`)."""
    try:
        manuscript_text.format_value(value, field)
    except manuscript_text.Unprintable as error:
        return str(error)
    return None


def citation_verified(db: Database, project_id: str, claim_passage_id: str) -> bool:
    """The four checks of a citation passed: the last row of levels 1 to 3, and a person's at level 4.

    A model's reading at level 4 is a proposal: whether the words support the claim is settled
    by a person (P-31). The rows are read as `literature.citation_status` reads them: in the
    order they were written (their ids, not the clock of the provenance they carry), and with
    level 4 settled by `literature.fourth_level`, so the manuscript binds no citation the
    literature calls unverified.
    """
    rows = db.query("SELECT level, outcome, method FROM citation_check WHERE project_id = ? AND claim_passage_id = ? "
                    "ORDER BY id", (project_id, claim_passage_id))
    last = {row["level"]: row["outcome"] for row in rows if row["level"] < 4}
    settled = literature.fourth_level([row for row in rows if row["level"] == 4])
    judged = settled is not None and settled["method"] == "human-judgment" and settled["outcome"] == "pass"
    return judged and all(last.get(level) == "pass" for level in (1, 2, 3))


def paper_of(db: Database, project_id: str, claim_passage_id: str) -> str | None:
    """The id of the paper a citation quotes (through its passage and document), or None when it is not one."""
    row = db.one("SELECT d.paper_id FROM claim_passage cp JOIN passage p ON p.id = cp.passage_id "
                 "JOIN document d ON d.id = p.document_id WHERE cp.project_id = ? AND cp.id = ?",
                 (project_id, claim_passage_id))
    return row["paper_id"] if row else None


def _kind_problem(kind: str) -> str | None:
    """The sentence for a kind of record a statement cannot be bound to; None for a known kind."""
    if kind not in KINDS:
        return f"'{kind}' is not a kind of record a statement is bound to ({', '.join(KINDS)})"
    return None


def record_problem(db: Database, project_id: str, kind: str, record: str, field: str | None = None) -> str | None:
    """Why a statement may not be bound to this record now; None when it may."""
    if problem := _kind_problem(kind):
        return problem
    if not isinstance(record, str) or not record:
        return "a binding names its record"
    if kind != "analysis" and field is not None:
        return f"a {kind} binding names no field: only a test prints one of its numbers"
    if kind == "metric":
        row = db.one("SELECT m.status, m.value, r.plan_key FROM metric m JOIN run r ON r.id = m.run_id "
                     "WHERE m.project_id = ? AND m.id = ?", (project_id, record))
        if row is None:
            return f"{record} is not a metric of this project"
        if row["status"] != "current":
            return f"the metric {record} is not current: it was corrected"
        if results.is_tuning(row["plan_key"]):
            return f"the metric {record} is of a tuning run: the test metric of a tuning run is not a result"
        problem = _unprintable(row["value"], "metric")
        return f"the metric {record}: {problem}" if problem else None
    if kind == "analysis":
        row = db.one("SELECT test, result_json FROM analysis WHERE project_id = ? AND id = ?", (project_id, record))
        if row is None:
            return f"{record} is not an analysis of this project"
        if row["test"] not in TESTS:
            return f"{record} is not a recorded test of a hypothesis ({row['test']})"
        if field not in FIELDS:
            return f"a test prints one of its numbers: name the field ({', '.join(FIELDS)})"
        value = analysis_value(json.loads(row["result_json"]), field)
        if value is None:
            return f"the test {record} has no {field}: it could not be computed, or it does not give one"
        problem = _unprintable(value, field)
        return f"the test {record}: {problem}" if problem else None
    if kind == "claim":
        row = db.one("SELECT assessment, stale FROM claim WHERE project_id = ? AND id = ?", (project_id, record))
        if row is None:
            return f"{record} is not a claim of this project"
        if row["stale"]:
            return f"the claim {record} is stale"
        if row["assessment"] == conclusions.UNJUDGED:
            return f"the claim {record} was not judged"
        return review_conclusions.current_problem(db, project_id, record)
    if kind == "count":
        return literature_report.count_problem(db, project_id, record)
    row = db.one("SELECT id FROM claim_passage WHERE project_id = ? AND id = ?", (project_id, record))
    if row is None:
        return f"{record} is not a citation of this project"
    if not citation_verified(db, project_id, record):
        return (f"the citation {record} is not verified: its four checks have not all passed, the fourth by a "
                "person")
    return None


# -- recording a statement ---------------------------------------------------------------------

def _given(bound: Any) -> tuple[dict, list[str]]:
    """The bindings given with a statement, by key, and what is wrong with their form."""
    if not isinstance(bound, (list, tuple)):
        return {}, ["the bindings are a list of {key, kind, record} (and a field for a test)"]
    given, wrong = {}, []
    for item in bound:
        if not isinstance(item, dict):
            wrong.append("a binding is a mapping of key, kind, record (and a field for a test)")
            continue
        extra = sorted(set(item) - {"key", "kind", "record", "field"})
        if extra:
            wrong.append(f"a binding has no field {', '.join(extra)}")
        key, kind, record, field = (item.get(name) for name in ("key", "kind", "record", "field"))
        if not isinstance(key, str) or not manuscript_text.is_key(key):
            wrong.append(f"'{key}' is not a key a binding can have")
            continue
        if key in given:
            wrong.append(f"'{key}' is bound twice")
            continue
        if not isinstance(kind, str) or not isinstance(record, str) or not (field is None or isinstance(field, str)):
            wrong.append(f"'{key}': kind, record and field are words")
            continue
        given[key] = {"kind": kind, "record": record, "field": field}
    return given, wrong


def _uses(kind: str, key: str, results: list[str], cited: list[str]) -> str | None:
    """Why a binding of this kind may not serve this key as the text uses it; None when it may."""
    if key in results and kind not in _PRINTED:
        return f"\\res{{{key}}} prints a number: it is bound to a metric, a test or a count, not to a {kind}"
    if key in cited and kind != "citation":
        return f"'{key}' is cited, so it is bound to a passage of a paper, not to a {kind}"
    if key not in results and key not in cited and kind != "claim":
        return f"'{key}' is bound and not used in the text"
    return None


def _same(one: dict, other: dict) -> bool:
    return (one["kind"], one["record"], one.get("field")) == (other["kind"], other["record_id"], other["field"])


def _consistency(db: Database, project_id: str, key: str, binding: dict, others: list[dict]) -> str | None:
    """Why ``key`` may not mean ``binding`` here, given what it means in the other current statements."""
    if binding["kind"] == "citation":
        paper = paper_of(db, project_id, binding["record"])
        for other in others:
            if other["kind"] != "citation" or paper_of(db, project_id, other["record_id"]) != paper:
                return (f"'{key}' names another paper in statement {other['statement_id']}: a citation key "
                        "names one paper")
        return None
    for other in others:
        if not _same(binding, other):
            return (f"'{key}' names {other['kind']} {other['record_id']} in statement {other['statement_id']}: "
                    "use another key, or revise that statement first")
    return None


def _check_bindings(db: Database, project_id: str, manuscript_id: str, reading, given: dict,
                    leaving: str | None) -> tuple[dict, list[str]]:
    """The binding of each key the statement holds or rests on, and why any of them may not be."""
    current = _current_keys(db, project_id, manuscript_id, leaving)
    usable, wrong = {}, []
    for key in reading.keys:
        if key in given:
            usable[key] = given[key]
            continue
        others = current.get(key, [])
        if not others:
            if _ever_bound(db, project_id, manuscript_id, key):
                wrong.append(f"'{key}' is bound only in statements that are stale, revised or withdrawn: bind it "
                             "again, to the record that holds now")
            elif key in reading.results:
                wrong.append(f"\\res{{{key}}} has no binding")
            else:
                wrong.append(f"the citation '{key}' has no binding")
            continue
        first = others[0]
        usable[key] = {"kind": first["kind"], "record": first["record_id"], "field": first["field"]}
    for key, binding in given.items():
        if key not in usable:
            usable[key] = binding
    papers: dict[str, str] = {}
    for key, binding in usable.items():
        problem = (_kind_problem(binding["kind"])
                   or _uses(binding["kind"], key, reading.results, reading.cited)
                   or record_problem(db, project_id, binding["kind"], binding["record"], binding["field"])
                   or _consistency(db, project_id, key, binding, current.get(key, [])))
        if problem:
            wrong.append(problem)
            continue
        if binding["kind"] == "citation":
            paper = paper_of(db, project_id, binding["record"])
            if paper in papers:
                wrong.append(f"'{key}' and '{papers[paper]}' cite the same paper: a paper has one key")
            papers[paper] = key
            elsewhere = sorted({row["key"] for rows in current.values() for row in rows
                                if row["kind"] == "citation" and row["key"] != key
                                and paper_of(db, project_id, row["record_id"]) == paper})
            if elsewhere:
                wrong.append(f"the paper of '{key}' is cited as '{elsewhere[0]}' in the manuscript: a paper has one key")
    return usable, wrong


def lint_statement(text: str, reading, keep_out: tuple[str, ...] | list[str] = ()) -> list[str]:
    """What the manuscript check would find in this statement alone."""
    found = manuscript_lint.lint(text, results=set(reading.results), citations=set(reading.cited),
                                 keep_out=keep_out, require_ai_statement=False)
    return [f"{finding.rule}: {finding.message}" for finding in found]


def _place(db: Database, project_id: str, manuscript_id: str, section: str, prov: Provenance,
           supersedes: str | None) -> tuple[dict | None, list[str]]:
    """Where the statement goes, and why it may not go there."""
    current = outline(db, project_id, manuscript_id)
    if current is None:
        return None, [("a section is drafted only under an approved outline (ADR-060): record the outline "
                       "and approve it at gate 1")]
    named = {entry["key"]: entry for entry in current["sections"]}
    if section not in named:
        return None, [f"the approved outline has no section '{section}'"]
    entry = named[section]
    wrong = []
    agent = prov.actor.startswith("agent:")
    if agent and entry["role"] not in WRITER_ROLES:
        wrong.append(f"the {entry['role']} is the owner's: the writer proposes statements for the methods and the "
                     "results")
    if supersedes is None:
        position = db.one("SELECT COALESCE(MAX(position), 0) AS n FROM statement WHERE section_id = ?",
                          (entry["section_id"],))["n"] + 1
        return {"section_id": entry["section_id"], "position": position, "role": entry["role"]}, wrong
    old = db.one("SELECT section_id, position, actor FROM statement WHERE project_id = ? AND manuscript_id = ? "
                 "AND id = ?", (project_id, manuscript_id, supersedes))
    if old is None or old["section_id"] != entry["section_id"]:
        return None, wrong + [f"{supersedes} is not a statement of the section '{section}'"]
    if db.one("SELECT id FROM statement WHERE supersedes_id = ?", (supersedes,)):
        wrong.append(f"{supersedes} was already revised or withdrawn: revise its latest wording")
    if agent and not old["actor"].startswith("agent:"):
        wrong.append(f"{supersedes} was written by {old['actor']}: an agent revises only what an agent wrote")
    return {"section_id": entry["section_id"], "position": old["position"], "role": entry["role"]}, wrong


def add_statement(db: Database, project_id: str, manuscript_id: str, section: str, text: str, bound: list[dict],
                  prov: Provenance, *, supersedes: str | None = None, keep_out: tuple[str, ...] = ()) -> dict:
    """Record one statement and its bindings, or refuse and record nothing.

    ``bound``: ``{"key", "kind", "record"}``, and ``"field"`` for a test, for the keys of the text
    that no current statement of the manuscript binds yet, and for each claim the statement rests
    on. ``supersedes``: the statement this wording replaces. Returns the id of the statement and
    of the bindings written.
    """
    if not isinstance(text, str):
        raise ManuscriptError("a statement is text")
    binder = Provenance(ACTOR, prov.source, run_ref=prov.run_ref) if prov.actor.startswith("agent:") else prov
    with db.tx():
        _manuscript(db, project_id, manuscript_id)
        place, wrong = _place(db, project_id, manuscript_id, section, prov, supersedes)
        reading = manuscript_text.read(text)
        wrong += reading.problems
        given, problems = _given(bound)
        wrong += problems
        usable, problems = _check_bindings(db, project_id, manuscript_id, reading, given, supersedes)
        wrong += problems
        if not reading.problems:
            wrong += lint_statement(text, reading, keep_out)
        if wrong:
            raise ManuscriptError("the statement was not recorded: " + "; ".join(dict.fromkeys(wrong)))
        statement = store.insert(db, "statement", {
            "project_id": project_id, "manuscript_id": manuscript_id, "section_id": place["section_id"],
            "position": place["position"], "text": text, "supersedes_id": supersedes}, prov)
        written, depends = [], {}
        for key, binding in usable.items():
            written.append(store.insert(db, "binding", {
                "project_id": project_id, "manuscript_id": manuscript_id, "statement_id": statement, "key": key,
                "kind": binding["kind"], "record_id": binding["record"], "field": binding["field"]}, binder))
            depends[(_DEPENDS[binding["kind"]], binding["record"])] = True
        for kind, record in depends:
            store.insert(db, "dependency", {"project_id": project_id, "dependent_type": "statement",
                                            "dependent_id": statement, "depends_on_type": kind,
                                            "depends_on_id": record}, binder)
    return {"statement": statement, "bindings": written}


def withdraw(db: Database, project_id: str, manuscript_id: str, statement_id: str, reason: str,
             prov: Provenance) -> str:
    """Take a statement out of the manuscript: a row in its place, with the reason, that supersedes it."""
    if not isinstance(reason, str) or not reason.strip():
        raise ManuscriptError("say why the statement is withdrawn")
    with db.tx():
        _manuscript(db, project_id, manuscript_id)
        old = db.one("SELECT s.section_id, s.position, s.actor, s.withdrawn, c.key FROM statement s "
                     "JOIN manuscript_section c ON c.id = s.section_id "
                     "WHERE s.project_id = ? AND s.manuscript_id = ? AND s.id = ?",
                     (project_id, manuscript_id, statement_id))
        if old is None:
            raise ManuscriptError(f"{statement_id} is not a statement of this manuscript")
        wrong = []
        if old["withdrawn"]:
            wrong.append(f"{statement_id} is a withdrawal")
        if db.one("SELECT id FROM statement WHERE supersedes_id = ?", (statement_id,)):
            wrong.append(f"{statement_id} was already revised or withdrawn: withdraw its latest wording")
        if prov.actor.startswith("agent:") and not old["actor"].startswith("agent:"):
            wrong.append(f"{statement_id} was written by {old['actor']}: an agent withdraws only what an agent wrote")
        if wrong:
            raise ManuscriptError("the statement was not withdrawn: " + "; ".join(wrong))
        return store.insert(db, "statement", {
            "project_id": project_id, "manuscript_id": manuscript_id, "section_id": old["section_id"],
            "position": old["position"], "text": reason, "supersedes_id": statement_id, "withdrawn": 1}, prov)


# -- the whole manuscript ---------------------------------------------------------------------

def problems(db: Database, project_id: str, manuscript_id: str, *, keep_out: tuple[str, ...] = ()) -> list[str]:
    """Everything that keeps the manuscript from being built, over every current statement.

    The same rules as `add_statement`, checked again over the records as they are now, whoever
    wrote the rows: a record may have been corrected, a claim judged again, a citation found
    wrong, the outline changed.
    """
    _manuscript(db, project_id, manuscript_id)
    current = outline(db, project_id, manuscript_id)
    if current is None:
        return ["no outline of the manuscript is approved"]
    rows = statements(db, project_id, manuscript_id)
    if not rows:
        return ["the manuscript has no statement"]
    wrong = []
    meaning: dict[str, tuple[str, tuple]] = {}
    papers: dict[str, str] = {}
    for row in rows:
        name = f"{row['id']} ({row['section']})"
        if not row["in_outline"]:
            wrong.append(f"{name}: the approved outline no longer has the section '{row['section']}'")
        if row["stale"]:
            wrong.append(f"{name} is stale: {row['stale_reason']}")
        if row["actor"].startswith("agent:") and row["role"] not in WRITER_ROLES:
            wrong.append(f"{name} was written by an agent in the {row['role']}")
        reading = manuscript_text.read(row["text"])
        wrong += [f"{name}: {problem}" for problem in reading.problems]
        bound = bindings(db, project_id, row["id"])
        wrong += [f"{name}: '{key}' has no binding" for key in reading.keys if key not in bound]
        for key, binding in bound.items():
            problem = (_uses(binding["kind"], key, reading.results, reading.cited)
                       or record_problem(db, project_id, binding["kind"], binding["record"], binding["field"]))
            if problem:
                wrong.append(f"{name}: {problem}")
                continue
            # What the key means across the manuscript: a record (and the number printed), or a paper.
            if binding["kind"] == "citation":
                paper = paper_of(db, project_id, binding["record"])
                means: tuple = ("citation", paper)
                if papers.setdefault(paper, key) != key:
                    wrong.append(f"{name}: '{key}' cites the paper cited as '{papers[paper]}'")
            else:
                means = (binding["kind"], binding["record"], binding["field"])
            first = meaning.setdefault(key, (row["id"], means))
            if first[1] != means:
                wrong.append(f"{name}: '{key}' does not name what it names in {first[0]}")
        if not reading.problems:
            wrong += [f"{name}: {finding}" for finding in lint_statement(row["text"], reading, keep_out)]
    return list(dict.fromkeys(wrong))


def to_revise(db: Database, project_id: str, manuscript_id: str) -> list[dict]:
    """The current statements a correction left stale, with why, for whoever wrote them to revise."""
    return [{"statement": row["id"], "section": row["section"], "actor": row["actor"], "text": row["text"],
             "reason": row["stale_reason"]}
            for row in statements(db, project_id, manuscript_id) if row["stale"]]
