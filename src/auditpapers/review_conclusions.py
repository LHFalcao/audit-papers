"""The conclusions of a review: a grade for each statement, and gate 4 over them (decision G8).

    grade(citations) -> the grade the fixed rule gives a statement, with the reasons
    conclude(db, project_id, protocol_id, prov) -> grades the statements of the newest synthesis
    regrade(db, project_id, claim_id, prov, cause=...) -> gives a graded statement the grade the rule gives now (a refusal lowers it)
    problems / submit / refusal / shown / state -> the request of gate 4, like gate 6's two

**The rule.** Code grades a statement from the owner's judgments; no model does. Read on the
citations of the statement as `literature_gate.citations` gives them, where a citation is usable
when its four checks passed, the fourth by the owner, and its paper is on the inclusion list:

  every citation usable, every one recorded as `supports`      supported
  every citation usable, some `supports`, some `contradicts`   weak
  anything else                                                proposed (no grade), with the reasons

So `supported` and `weak` both need a usable supporting citation, and one citation that is not
usable keeps the statement without a grade: a citation he refused, one that waits for him, a
check that failed or was never made (the version of a file he did not attest), a paper that left
the list. For a link recorded as `contradicts`, usable means he confirmed that the link is right.
`refuted` is never given here.

**A grade is given again, the statement is never stale.** `conclude` runs on the owner's order
(`literature conclude`), writes each grade that changed in a tool's name with an audit row and an
observation that keeps the reasons, and touches only the statements of the newest synthesis. When
a grade that was given changes, what a manuscript wrote on the former grade goes stale (the
statements bound to the review statement, the builds made from them; the approval of such a build
is cancelled). A first grade marks nothing. When the owner refuses a citation, the grade of its
statement falls at once, inside the same act (`synthesis.judge` calls `regrade`); it rises again
only when he runs `conclude`. Between a change that is not a refusal (a cited paper excluded, a
check that fails) and the next `conclude`, the stored grade is out of date: `current_problem`
says so, a manuscript binds no such statement and builds on none, and the request of gate 4 is
neither made nor approved. A graded statement of an earlier synthesis keeps its grade and may
still be bound; it is lowered like any other, and nothing raises it again.

**Gate 4.** One request per review, action `approve_synthesis`, on the recorded, signed version of
the review protocol. The owner asks (`literature submit --part conclusions`); the request is
written in a tool's name, so the person who decides is never the requester. It hashes the
statements with their stored grades, their citations as gate 6 hashes them, and the counts of the
newest report with the state of the review. It is refused while a stored grade is not what the
rule gives, while no statement has a grade, and while the review has no report that is current;
so is its approval, which is also refused when what it hashed changed. It does not ask that gate
6 be approved: the phases are read apart. Phase 7 of a survey is closed when, for each review of
the project, the newest request is approved and still holds.

STATUS: tested on temporary databases with made-up papers, texts and statements, and with
scripted answers in place of every model. No review of a real article went through it.
"""

from __future__ import annotations

import json

from . import approvals, audit, invalidation, literature_gate, review_report, store, synthesis
from .db import Database
from .hashing import sha256_json
from .provenance import Provenance

GATE = 4
ACTION = "approve_synthesis"
SUBJECT = "review_conclusions"            # the subject id is the protocol row of the review
PART = "conclusions"                      # `literature submit --part conclusions`
ACTOR = literature_gate.ACTOR             # the requester, as for the two requests of gate 6
GRADER = "tool:review-conclusions"        # who a grade is written by
UNGRADED = "proposed"
NOUN = "the conclusions of the review"
# What each hash of a request stands for, in the words a refusal uses.
_HASHED = {"code": "the statements and their grades",
           "data": "the citations (a judgment, a check, or whether a cited paper is on the inclusion list)",
           "config": "the counts of the review"}
# What a grade that changed reaches: the text written on it and the builds made from that text.
_REACHES = frozenset({"statement", "manuscript_build"})
NOT_ASKED = literature_gate.NOT_ASKED


class ConclusionsError(ValueError):
    """An act on the conclusions of a review that cannot be done. ``problems``: one sentence per reason."""

    def __init__(self, message: str, problems: list[str] | None = None):
        super().__init__(message)
        self.problems = list(problems or [])


def _review(db: Database, project_id: str, protocol_id: str) -> dict:
    try:
        return literature_gate._review(db, project_id, protocol_id)
    except literature_gate.GateError as error:
        raise ConclusionsError(str(error)) from error


# -- the rule ----------------------------------------------------------------------------------

def _why_not(link: dict) -> list[str]:
    """Why one citation is not usable, in the words the owner can act on."""
    name = f"the citation {link['claim_passage_id']}"
    found = []
    if not link["on_list"]:
        found.append(f"{name} is of a paper that is not on the inclusion list")
    for level, outcome in enumerate(link["checks"], start=1):
        if outcome is None:
            found.append(f"check {level} of {name} was never made" + (
                " (`literature attest-version` records the version of a file)" if level == 2 else ""))
        elif outcome != "pass":
            found.append(f"check {level} of {name} failed")
    if link["owner"] == "does not support":
        found.append(f"{name} was refused by the owner")
    elif link["owner"] is None:
        found.append(f"{name} waits for the owner's judgment")
    return found


def grade(citations: list[dict]) -> dict:
    """The grade the rule gives a statement with these citations: ``{"grade", "reasons"}``.

    ``citations`` are the links of one statement as `literature_gate.citations` gives them.
    ``reasons`` is empty for a grade and says why there is none otherwise. Reads no database.
    """
    if not citations:
        return {"grade": UNGRADED, "reasons": ["it has no citation"]}
    unusable = [link for link in citations if not link["usable"]]
    if unusable:
        reasons = [reason for link in unusable for reason in _why_not(link)]
        # Reached when nothing above explains it: today, the stored words of the citation are no
        # longer in its stored passage (literature.citation_status; a restored or edited database).
        return {"grade": UNGRADED, "reasons": reasons or [
            f"the citation {link['claim_passage_id']} is not usable" for link in unusable]}
    relations = {link["relation"] for link in citations}
    if "supports" not in relations:
        return {"grade": UNGRADED, "reasons": ["no usable citation supports it"]}
    return {"grade": "weak" if "contradicts" in relations else "supported", "reasons": []}


def review_of(db: Database, project_id: str, claim_id: str) -> str | None:
    """The review (its recorded protocol version) a claim is a statement of, or None for any other claim."""
    row = db.one("SELECT actor, source FROM claim WHERE project_id = ? AND id = ?", (project_id, claim_id))
    if row is None or row["actor"] != synthesis.SYNTHESIZER or not row["source"].startswith("synthesis:"):
        return None
    return row["source"].split(":")[1]


def _stored(db: Database, project_id: str, claim_id: str) -> dict:
    return db.one("SELECT assessment, stale FROM claim WHERE project_id = ? AND id = ?", (project_id, claim_id))


def graded(db: Database, project_id: str, protocol_id: str) -> list[dict]:
    """The statements of the newest synthesis: the grade the database holds and the one the rule gives now.

    Per statement: ``claim_id``, ``text``, ``stored``, ``stale``, ``grade`` and ``reasons`` (the
    rule, now), ``citations``.
    """
    found = []
    for item in literature_gate.citations(db, project_id, protocol_id):
        row = _stored(db, project_id, item["claim_id"])
        found.append({**item, "stored": row["assessment"], "stale": bool(row["stale"]), **grade(item["citations"])})
    return found


def current_problem(db: Database, project_id: str, claim_id: str) -> str | None:
    """Why the stored grade of a statement of a review cannot be written on now, or None.

    None for a claim that is no statement of a review, and for one whose stored grade is what the
    rule gives. Otherwise the sentence says both grades and how to bring them together.
    """
    protocol_id = review_of(db, project_id, claim_id)
    if protocol_id is None:
        return None
    stored = _stored(db, project_id, claim_id)["assessment"]
    now = grade(literature_gate.links_of(db, project_id, protocol_id, claim_id))
    if now["grade"] == stored:
        return None
    return (f"the grade of the statement {claim_id} is {stored} and the records now give "
            f"{_named(now['grade'])} ({'; '.join(now['reasons']) or 'every citation is usable'}): "
            "`literature conclude` grades it again")


def _named(value: str) -> str:
    return "no grade" if value == UNGRADED else value


# -- grading -----------------------------------------------------------------------------------

def _set(db: Database, project_id: str, protocol_id: str, claim_id: str, was: str, found: dict, prov: Provenance,
         cause: str) -> list[tuple[str, str]]:
    """Write one grade that changed. Returns ``(kind, id)`` of what went stale with the former grade."""
    grader = Provenance(GRADER, f"review:{protocol_id} {cause}", run_ref=prov.run_ref or claim_id)
    with db.tx():
        db.execute("UPDATE claim SET assessment = ? WHERE id = ? AND project_id = ?",
                   (found["grade"], claim_id, project_id))
        audit.append(db, actor=GRADER, action="claim:assessed", subject_type="claim", subject_id=claim_id,
                     project_id=project_id, details={"assessment": found["grade"], "was": was, "cause": cause,
                                                     "reasons": found["reasons"], "run_ref": grader.run_ref})
        store.insert(db, "observation", {
            "project_id": project_id, "observed_at": grader.at,
            "text": f"grade of the review statement {claim_id}: {_named(found['grade'])} (was {_named(was)}), {cause}"
                    + (": " + " | ".join(found["reasons"]) if found["reasons"] else "")}, grader)
        # A statement that held no grade (a first grade, or one that fell and is given again) reaches
        # nothing: a manuscript binds no claim without a grade, and what was bound before the fall
        # is stale already. The preview `reach` leaves the same cases out.
        if was == UNGRADED:
            return []
        return invalidation.propagate(
            db, project_id, "claim", claim_id,
            f"the grade of the review statement {claim_id} went from {_named(was)} to {_named(found['grade'])}, "
            f"{cause}", grader, only=_REACHES)


def conclude(db: Database, project_id: str, protocol_id: str, prov: Provenance) -> dict:
    """Grade the statements of the newest synthesis of a review, on the owner's order.

    Returns ``{"statements": [...], "stale": [(kind, id)]}``. Per statement: ``claim_id``,
    ``text``, ``grade`` (what it holds now), ``was``, ``changed``, ``reasons`` (why it has no
    grade) and ``stale``. A statement that is stale is left as it is. A run with nothing changed
    writes nothing. ``reach`` says, before, what a run would mark stale.
    """
    if not prov.actor.startswith("human:"):
        raise ConclusionsError("the owner orders the grading of a review's statements: it is not asked by an "
                               "agent or a tool")
    with db.tx():                       # what is read is what is graded
        _review(db, project_id, protocol_id)
        found = graded(db, project_id, protocol_id)
        if not found:
            raise ConclusionsError("no statement of a synthesis is recorded for this review")
        said, stale = [], []
        for item in found:
            entry = {"claim_id": item["claim_id"], "text": item["text"], "grade": item["stored"], "was": item["stored"],
                     "changed": False, "reasons": item["reasons"], "stale": item["stale"]}
            if item["stale"]:
                entry["reasons"] = ["the statement is stale"]
            elif item["grade"] != item["stored"]:
                stale += _set(db, project_id, protocol_id, item["claim_id"], item["stored"], item, prov,
                              f"graded on the order of {prov.actor}")
                entry.update(grade=item["grade"], changed=True)
            said.append(entry)
    return {"statements": said, "stale": stale}


def reach(db: Database, project_id: str, protocol_id: str) -> list[tuple[str, str]]:
    """What ``conclude`` would mark stale now: text of a manuscript written on a grade that would change."""
    found: list[tuple[str, str]] = []
    for item in graded(db, project_id, protocol_id):
        if not item["stale"] and item["stored"] not in (UNGRADED, item["grade"]):
            found += [key for key in invalidation.reach(db, project_id, "claim", item["claim_id"], only=_REACHES)
                      if key not in found]
    return found


def _graded_statement(db: Database, project_id: str, claim_id: str) -> str | None:
    """The review of a statement that holds a grade and is not stale, or None."""
    protocol_id = review_of(db, project_id, claim_id)
    if protocol_id is None:
        return None
    row = _stored(db, project_id, claim_id)
    return None if row["stale"] or row["assessment"] == UNGRADED else protocol_id


def regrade(db: Database, project_id: str, claim_id: str, prov: Provenance, *, cause: str) -> list[tuple[str, str]]:
    """Give a statement that holds a grade the grade the rule gives now. Returns what went stale.

    It gives no first grade: a statement without one, a stale one and a claim that is no
    statement of a review are left as they are. `synthesis.judge` calls it when the owner
    refuses a citation, so the grade falls in the same act.
    """
    protocol_id = _graded_statement(db, project_id, claim_id)
    if protocol_id is None:
        return []
    was = _stored(db, project_id, claim_id)["assessment"]
    found = grade(literature_gate.links_of(db, project_id, protocol_id, claim_id))
    return _set(db, project_id, protocol_id, claim_id, was, found, prov, cause) if found["grade"] != was else []


def refusal_reach(db: Database, project_id: str, claim_passage_id: str) -> list[tuple[str, str]]:
    """What a refusal of this citation reaches through the grade of its statement: the text of a
    manuscript bound to the statement and the builds made from it, those not stale already. Reads only."""
    link = db.one("SELECT claim_id FROM claim_passage WHERE project_id = ? AND id = ?", (project_id, claim_passage_id))
    if link is None or _graded_statement(db, project_id, link["claim_id"]) is None:
        return []
    return invalidation.reach(db, project_id, "claim", link["claim_id"], only=_REACHES)


# -- gate 4 ------------------------------------------------------------------------------------

def is_request(row: dict) -> bool:
    """Whether an approval row is a request of gate 4 on the conclusions of a review."""
    return (row["gate"], row["action"], row["subject_type"]) == (GATE, ACTION, SUBJECT)


def bundle(db: Database, project_id: str, protocol_id: str) -> dict:
    """The three hashes a request keeps: the statements with their stored grades; their citations
    with the checks, his judgments and whether each paper is on the list; the counts of the newest
    report with the protocol and the state of the review now."""
    row = _review(db, project_id, protocol_id)
    found = graded(db, project_id, protocol_id)
    last = review_report.newest(db, project_id, protocol_id)
    return {"code": sha256_json([[item["claim_id"], item["text"], item["stored"], item["stale"]] for item in found]),
            "data": literature_gate.hashed_links(found),
            "config": sha256_json({
                "protocol": row["sha256"], "report": last and last["report"],
                "counts": last and [[item["name"], item["value"]] for item in last["counts"]],
                "state": review_report.state_sha256(db, project_id, protocol_id)})}


def problems(db: Database, project_id: str, protocol_id: str) -> list[str]:
    """What stops a request of gate 4 on the conclusions of a review, one sentence each."""
    found = literature_gate.version_problems(db, project_id, _review(db, project_id, protocol_id))
    statements = graded(db, project_id, protocol_id)
    if not statements:
        return [*found, "no statement of a synthesis is recorded for this review"]
    fresh = [item for item in statements if not item["stale"]]
    for item in fresh:
        if item["stored"] != item["grade"]:
            held = "has no grade" if item["stored"] == UNGRADED else f"is graded {item['stored']}"
            found.append(f"{item['claim_id']} {held} and the records now give {_named(item['grade'])}: "
                         "run `literature conclude`")
    if not any(item["grade"] != UNGRADED for item in fresh):
        found.append("no statement of the newest synthesis can be given a grade: `literature conclude` says why")
    last = review_report.newest(db, project_id, protocol_id)
    if last is None:
        found.append("no report of the review is recorded: run `literature report`")
    elif last["state_sha256"] != review_report.state_sha256(db, project_id, protocol_id):
        found.append("the review changed since its report: run `literature report` again")
    return found


def _newest(db: Database, project_id: str, protocol_id: str) -> dict | None:
    return db.one("SELECT * FROM approval WHERE project_id = ? AND gate = ? AND action = ? AND subject_type = ? "
                  "AND subject_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",
                  (project_id, GATE, ACTION, SUBJECT, protocol_id))


def submit(db: Database, project_id: str, protocol_id: str, prov: Provenance) -> str:
    """Ask for gate 4 on the conclusions of a review, on the owner's order. Returns the approval id.

    As for gate 6 (`literature_gate.submit`): the newest request is handed back while it waits or
    is approved and the records are what it was made for; otherwise a new one is written, also
    after a rejection and when the records are back at a state asked for before. The request is
    written in the name of ``ACTOR`` and its source names who ordered it.
    """
    if not prov.actor.startswith("human:"):
        raise ConclusionsError("the owner asks for gate 4 on the conclusions of a review: a request is not made by "
                               "an agent or a tool")
    with db.tx():                       # what is checked is what is hashed
        stopped = problems(db, project_id, protocol_id)
        if stopped:
            raise ConclusionsError(f"the request for {NOUN} cannot be made: " + "; ".join(stopped), stopped)
        row = _review(db, project_id, protocol_id)
        kept = bundle(db, project_id, protocol_id)
        newest = _newest(db, project_id, protocol_id)
        if newest is not None and newest["state"] in ("waiting", "approved") and not changed(db, newest):
            return newest["id"]
        key = None if newest is None else sha256_json(
            [PART, protocol_id, approvals.bundle_sha256(kept), "after", newest["id"]])
        requester = Provenance(ACTOR, f"review:{protocol_id}:{PART} asked by {prov.actor}",
                               run_ref=prov.run_ref or protocol_id)
        asked = approvals.request(
            db, project_id=project_id, gate=GATE, action=ACTION, subject_type=SUBJECT, subject_id=protocol_id,
            bundle=kept, max_budget_usd=0.0, protocol_sha256=row["sha256"], prov=requester, idempotency_key=key)
        # A request still waiting on an earlier version of the review could only be refused.
        canceller = Provenance("tool:gates", f"approval:{asked}", run_ref=prov.run_ref or asked)
        for old in db.query(
                "SELECT a.id FROM approval a JOIN protocol p ON p.id = a.subject_id WHERE a.project_id = ? AND a.gate = ? "
                "AND a.action = ? AND a.subject_type = ? AND a.state = 'waiting' AND p.name = ? AND p.id <> ? "
                "ORDER BY a.id", (project_id, GATE, ACTION, SUBJECT, row["name"], protocol_id)):
            approvals.invalidate(db, old["id"], f"a newer signed version of the review {row['name']} was asked for: "
                                                f"{asked}", canceller)
        return asked


def changed(db: Database, row: dict) -> list[str]:
    """Which parts of what a request hashed are no longer what the database holds."""
    if not is_request(row):
        return []
    kept = row["bundle"] if "bundle" in row else json.loads(row["bundle_json"])
    now = bundle(db, row["project_id"], row["subject_id"])
    return [name for key, name in _HASHED.items() if kept.get(key) != now[key]]


def refusal(db: Database, row: dict) -> str | None:
    """Why an approval of this request is refused now, or None (`approvals.decide`)."""
    if not is_request(row):
        return None
    found = changed(db, row)
    if found:
        return f"{NOUN} changed after the request ({' and '.join(found)}); ask again"
    stopped = problems(db, row["project_id"], row["subject_id"])
    if stopped:
        return f"{NOUN} cannot be approved: " + "; ".join(stopped)
    return None


def shown(db: Database, row: dict) -> dict:
    """What a request of gate 4 on a review is about, as the records stand now, and whether that is what
    it hashed: each statement that holds a grade with its counted strength and its citations, the
    statements left out with the reasons, and the counts of the newest report."""
    if not is_request(row):
        raise ConclusionsError(f"{row['id']} is not a request of gate 4 on the conclusions of a review")
    project_id, protocol_id = row["project_id"], row["subject_id"]
    review = _review(db, project_id, protocol_id)
    different = changed(db, row)
    statements, left_out = [], []
    for item in graded(db, project_id, protocol_id):
        if item["stale"] or item["stored"] == UNGRADED:
            left_out.append({"claim_id": item["claim_id"], "text": item["text"],
                             "reasons": ["the statement is stale"] if item["stale"] else (
                                 item["reasons"] or ["`literature conclude` has not graded it yet"])})
            continue
        statements.append({
            "claim_id": item["claim_id"], "text": item["text"], "grade": item["stored"], "now": item["grade"],
            "strength": {**synthesis.strength(db, project_id, item["claim_id"]),
                         "usable": sum(1 for link in item["citations"] if link["usable"])},
            "citations": [{key: link[key] for key in ("claim_passage_id", "relation", "paper", "quote", "left_out",
                                                      "owner", "on_list", "usable")} for link in item["citations"]]})
    last = review_report.newest(db, project_id, protocol_id)
    return {"review": review["name"], "version": review["version"], "same": not different, "changed": different,
            "problems": problems(db, project_id, protocol_id), "statements": statements, "left_out": left_out,
            "report": last and last["report"], "counts": last["counts"] if last else []}


def state(db: Database, project_id: str) -> list[dict]:
    """Per review of the project: the newest request on its conclusions and whether it is approved and holds.

    ``statements`` counts the statements of the newest synthesis; ``current`` says whether what
    the request hashed is still what the database holds; ``closed`` is approved and current.
    """
    found = []
    for review in literature_gate.reviews(db, project_id):
        row = _newest(db, project_id, review["id"])
        asked = ({"approval": None, "state": NOT_ASKED, "current": None} if row is None else
                 {"approval": row["id"], "state": row["state"], "current": not changed(db, row)})
        found.append({"review": review["name"], "version": review["version"], "protocol_id": review["id"], **asked,
                      "statements": len(synthesis.statements(db, project_id, review["id"])),
                      "closed": asked["state"] == "approved" and bool(asked["current"])})
    return found
