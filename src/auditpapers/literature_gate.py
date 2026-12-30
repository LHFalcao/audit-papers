"""Gate 6: what the owner approves of a review, and what closes the literature phase.

    problems(db, project_id, protocol_id, part) -> [what stops the request, one sentence each]
    submit(db, project_id, protocol_id, part, prov) -> the approval id
    shown(db, approval row) -> what the request is about, as the records stand now
    refusal(db, approval row) -> why an approval is refused now, or None
    state(db, project_id) -> per review of the project, its two requests and whether both hold

Read by other modules too: `part_of` (which part a request is about), `citations`, `links_of`
and `hashed_links` (the statements of a review with their links and the hash of them),
`reviews` (the newest signed version of each review) and `version_problems` (why a version
gets no request). `bundle` and `changed` are what a request hashes and compares; tests call them.

Two requests per review, both at gate 6, told apart by their action (P-32):

  inclusion   `approve_inclusion`   the inclusion list: `literature.inclusion`, the owner's
                                    screening decisions at the last stage the protocol names
  citations   `approve_citations`   the statements of the newest synthesis, each with its links,
                                    quotes and the state of the checks

The subject of both is the recorded, signed version of the review protocol. The owner asks
(`literature submit`); the request is written in a tool's name, so the person who decides is never
the requester, and no agent asks (`approvals.request` refuses these two kinds from anyone else). A
request is refused while something on it is still the owner's to decide: a paper with no decision
of his, or `unsure`; a citation he has not judged, of a paper on the list. So is its approval.
Nothing here decides anything: his decisions stay the many small ones they are (P-58), and the
request is one approval over them. A citation of a paper that is not on the inclusion list is
shown and is not usable; it needs no judgment, and excluding a cited paper after an approval of
the citations makes that approval stop holding.

Each request hashes what it is about. `approvals.decide` refuses an approval when that changed
since the request and cancels it; a newer request replaces the one still waiting. The literature
phase of an article is closed when, for each review of the project, the newest request of each
part is approved and what it hashed is still what the database holds. That is computed each time
it is asked, from the records: nothing is marked stale for it.

What is not here: the "must find" papers (P-48) and the sampling of ADR-014, a request for the
citations of one manuscript, a citation written by hand.

STATUS: tested on temporary databases with made-up papers, texts and statements, and with
scripted answers in place of every model. No review of a real article went through it.
"""

from __future__ import annotations

import json

from . import approvals, literature, literature_report, synthesis
from .db import Database
from .hashing import sha256_json
from .protocol import body_of, kind_of
from .provenance import Provenance

# The kinds of request and their requester are written once, in approvals.py.
GATE = approvals.INCLUSION[0]
ACTOR = approvals.LITERATURE_ACTOR
# part -> (action, subject_type); the subject id is the protocol row of the review.
PARTS = {"inclusion": approvals.INCLUSION[1:], "citations": approvals.CITATIONS[1:]}
NOUN = {"inclusion": "the inclusion list", "citations": "the citations"}
# What each hash of a request stands for, in the words a refusal uses.
_HASHED = {"inclusion": {"code": "the owner's decisions", "data": "the papers found and the texts waiting for a decision"},
           "citations": {"code": "the statements", "data": "the checks of the citations"}}
NOT_ASKED = "not asked"
# How `problems` ends the sentence of a citation the owner has not judged. `article_acts` counts
# those sentences to say whether a second reader may read first.
UNJUDGED = "has no judgment of the owner"


class GateError(ValueError):
    """A request of gate 6 that cannot be made. ``problems`` holds one sentence for each reason."""

    def __init__(self, message: str, problems: list[str] | None = None):
        super().__init__(message)
        self.problems = list(problems or [])


def part_of(row: dict) -> str | None:
    """The part of gate 6 an approval row is a request of, or None."""
    for part, (action, subject) in PARTS.items():
        if (row["gate"], row["action"], row["subject_type"]) == (GATE, action, subject):
            return part
    return None


def review_row(db: Database, project_id: str, protocol_id: str) -> dict:
    """The row of a review protocol of this project; the refusal of `literature.review_protocol` as a GateError."""
    try:
        row, _ = literature.review_protocol(db, project_id, protocol_id)
    except literature.LiteratureError as error:
        raise GateError(str(error)) from error
    return row


def citations(db: Database, project_id: str, protocol_id: str) -> list[dict]:
    """The statements of the newest synthesis of a review, each with its citations as they stand.

    Per citation: the relation the link records, the key of the paper and its id, the words quoted, what the
    quote leaves out of its sentence (negations and hedges), the last outcome of checks 1 to 3,
    the owner's judgment (None while he gave none), whether its paper is on the inclusion list
    now (``on_list``) and whether the citation may be used: the four checks passed and the paper
    is on the list. A citation of a paper that left the list is shown and is not usable.
    """
    listed = set(literature.inclusion(db, project_id=project_id, protocol_id=protocol_id)["included"])
    return [{"claim_id": claim["id"], "text": claim["text"],
             "citations": _links(db, project_id, protocol_id, claim["id"], listed)}
            for claim in synthesis.statements(db, project_id, protocol_id)]


def _links(db: Database, project_id: str, protocol_id: str, claim_id: str, listed: set[str]) -> list[dict]:
    keys = synthesis.keys_of(db, project_id, protocol_id, claim_id)
    links = []
    for link in literature.citation_status(db, project_id=project_id, claim_id=claim_id):
        judged = synthesis.fourth_check(db, link["claim_passage_id"])
        owner = None
        if judged and judged["by"] == "owner":
            owner = "supports" if judged["outcome"] == "pass" else "does not support"
        quote = db.one("SELECT quote FROM claim_passage WHERE id = ?", (link["claim_passage_id"],))["quote"]
        links.append({
            "claim_passage_id": link["claim_passage_id"], "relation": link["relation"],
            "paper": keys.get(link["paper_id"], link["paper_id"]), "paper_id": link["paper_id"], "quote": quote,
            "left_out": link["context"]["negations"] + link["context"]["hedges"],
            "owner": owner, "on_list": link["paper_id"] in listed,
            "usable": bool(link["verified"]) and link["paper_id"] in listed, "passage_id": link["passage_id"],
            "checks": [link["levels"][level] for level in (1, 2, 3)]})
    return links


def links_of(db: Database, project_id: str, protocol_id: str, claim_id: str) -> list[dict]:
    """The citations of one statement of a review as they stand, whatever synthesis wrote it (``citations``)."""
    listed = set(literature.inclusion(db, project_id=project_id, protocol_id=protocol_id)["included"])
    return _links(db, project_id, protocol_id, claim_id, listed)


def hashed_links(statements: list[dict]) -> str:
    """The hash of the citations of statements: what a request over them is approved for."""
    return sha256_json([[item["claim_id"], [
        [link["claim_passage_id"], link["relation"], link["passage_id"], link["quote"], link["checks"],
         link["owner"], link["on_list"]] for link in item["citations"]]] for item in statements])


def bundle(db: Database, project_id: str, protocol_id: str, part: str) -> dict:
    """The three hashes a request of this part keeps: what it is approved for.

    For the list: his decisions at each stage; the papers on it and those whose stored text waits
    for his full-text decision (a text that changes the state of no paper changes nothing); the
    protocol. For the citations: the statements; each citation with its checks, his judgment and
    whether its paper is on the list; the protocol.
    """
    row = review_row(db, project_id, protocol_id)
    if part == "inclusion":
        found = literature.inclusion(db, project_id=project_id, protocol_id=protocol_id)
        decided = [[paper["paper_id"], paper["decisions"]] for paper in found["papers"]
                   if any(paper["decisions"].values())]
        return {"code": sha256_json({"stages": found["stages"], "decisions": decided}),
                "data": sha256_json({"found": [paper["paper_id"] for paper in found["papers"]],
                                     "to_read": found["to_read"]}),
                "config": row["sha256"]}
    statements = citations(db, project_id, protocol_id)
    return {"code": sha256_json([[item["claim_id"], item["text"]] for item in statements]),
            "data": hashed_links(statements), "config": row["sha256"]}


def problems(db: Database, project_id: str, protocol_id: str, part: str) -> list[str]:
    """What stops a request of this part, one sentence each; empty when it can be made."""
    if part not in PARTS:
        raise GateError(f"'{part}' is not a part of gate 6 ({', '.join(PARTS)})")
    found = version_problems(db, project_id, review_row(db, project_id, protocol_id))
    if part == "inclusion":
        listed = literature.inclusion(db, project_id=project_id, protocol_id=protocol_id)
        found += [item["why"] for item in listed["waiting"]]
        if not listed["included"]:
            found.append("no paper is included")
        return found
    statements = citations(db, project_id, protocol_id)
    if not statements:
        return [*found, "no statement of a synthesis is recorded for this review"]
    links = [(item["claim_id"], link) for item in statements for link in item["citations"]]
    found += [f"the citation {link['claim_passage_id']} of {claim_id} {UNJUDGED}"
              for claim_id, link in links if link["owner"] is None and link["on_list"]]
    if not any(link["usable"] for _, link in links):
        found.append("no citation is usable")
    return found


def version_problems(db: Database, project_id: str, row: dict) -> list[str]:
    """Why no request is made for this version of a review: it is not signed, or another signed
    version of the review was recorded after it (``reviews``: the newest is the one recorded
    last, whatever the version numbers say)."""
    if not row["signed"]:
        return [f"version {row['version']} of the review protocol {row['name']} is not signed"]
    newest = next((review for review in reviews(db, project_id) if review["name"] == row["name"]), row)
    if newest["id"] != row["id"]:
        return [(f"version {row['version']} of the review protocol {row['name']} is not its newest signed "
                 f"version ({newest['version']}): the literature phase reads the newest one")]
    return []


def submit(db: Database, project_id: str, protocol_id: str, part: str, prov: Provenance) -> str:
    """Ask for gate 6 on one part of a review, on the owner's order. Returns the approval id.

    The newest request of the part is handed back while it can still be used: it waits, or it is
    approved, and the records are what it was made for. Otherwise a new request is written: after
    a rejection, after a cancellation, and when the records changed, also when they are back at a
    state an earlier request was made for (he decides the list again: an approval is never taken
    from an older request). The request is written in the name of ``ACTOR`` and its source names
    who ordered it: the owner orders it and the owner decides it, and whoever asks cannot decide.
    """
    if part not in PARTS:
        raise GateError(f"'{part}' is not a part of gate 6 ({', '.join(PARTS)})")
    if not prov.actor.startswith("human:"):
        raise GateError("the owner asks for gate 6: a request is not made by an agent or a tool")
    # problems, bundle and changed each read the records again; inside this one transaction the
    # three readings are one state, so what is checked is what is hashed.
    with db.tx():
        stopped = problems(db, project_id, protocol_id, part)
        if stopped:
            raise GateError(f"the request for {NOUN[part]} cannot be made: " + "; ".join(stopped), stopped)
        row = review_row(db, project_id, protocol_id)
        kept = bundle(db, project_id, protocol_id, part)
        return ask(db, project_id, protocol_id, prov, kind=(GATE, *PARTS[part]), part=part, review=row, kept=kept,
                   changed=changed)


def ask(db: Database, project_id: str, protocol_id: str, prov: Provenance, *, kind: tuple[int, str, str], part: str,
        review: dict, kept: dict, changed) -> str:
    """Hand back the newest request of one kind on a review, or write a new one. Returns the approval id.

    The step the three requests on a review share (the two parts of gate 6 here, the conclusions
    of gate 4 in `review_conclusions`), once the caller has checked that the request can be made.
    ``kind`` is (gate, action, subject type), ``part`` the name the owner asks it by, ``review``
    the protocol row, ``kept`` the bundle of what the request is on, and ``changed(db, request)``
    says what of an earlier request no longer holds. Called inside the caller's transaction, so
    that what was checked is what is hashed.

    The newest request is handed back while it waits or is approved and nothing changed under it.
    A new one is written in the name of ``ACTOR``, its source naming who ordered it; its key names
    the request it comes after, so that the same records can be asked for again after a rejection.
    Requests of the kind still waiting on another version of the same review are then cancelled:
    they could only be refused.
    """
    gate, action, subject = kind
    newest = newest_request(db, project_id, protocol_id, kind)
    if newest is not None and newest["state"] in ("waiting", "approved") and not changed(db, newest):
        return newest["id"]
    key = None if newest is None else sha256_json(
        [part, protocol_id, approvals.bundle_sha256(kept), "after", newest["id"]])
    requester = Provenance(ACTOR, f"review:{protocol_id}:{part} asked by {prov.actor}",
                           run_ref=prov.run_ref or protocol_id)
    asked = approvals.request(
        db, project_id=project_id, gate=gate, action=action, subject_type=subject, subject_id=protocol_id,
        bundle=kept, max_budget_usd=0.0, protocol_sha256=review["sha256"], prov=requester, idempotency_key=key)
    canceller = Provenance(approvals.GATES_ACTOR, f"approval:{asked}", run_ref=prov.run_ref or asked)
    for old in db.query(
            "SELECT a.id FROM approval a JOIN protocol p ON p.id = a.subject_id WHERE a.project_id = ? AND a.gate = ? "
            "AND a.action = ? AND a.subject_type = ? AND a.state = 'waiting' AND p.name = ? AND p.id <> ? "
            "ORDER BY a.id", (project_id, gate, action, subject, review["name"], protocol_id)):
        approvals.invalidate(db, old["id"], f"a newer signed version of the review {review['name']} was asked for: "
                                            f"{asked}", canceller)
    return asked


def changed(db: Database, row: dict) -> list[str]:
    """Which parts of what a request hashed are no longer what the database holds."""
    part = part_of(row)
    if part is None:
        return []
    # the row comes with its bundle parsed (``approvals.get``: ``approvals.decide`` through
    # ``refusal``, and ``shown`` from the command line) or with ``bundle_json`` only (``db.one``
    # in ``newest_request``: ``submit`` and ``_part``)
    kept = row["bundle"] if "bundle" in row else json.loads(row["bundle_json"])
    now = bundle(db, row["project_id"], row["subject_id"], part)
    return [name for key, name in _HASHED[part].items() if kept.get(key) != now[key]]


def refusal(db: Database, row: dict) -> str | None:
    """Why an approval of this request is refused now, or None (`approvals.decide`).

    The records changed since the request; or they did not, and something on it still waits for
    the owner (a request ``submit`` would not have made).
    """
    part = part_of(row)
    if part is None:
        return None
    found = changed(db, row)
    if found:
        return f"{NOUN[part]} changed after the request ({' and '.join(found)}); ask again"
    stopped = problems(db, row["project_id"], row["subject_id"], part)
    if stopped:
        return f"{NOUN[part]} cannot be approved: " + "; ".join(stopped)
    return None


def _titled(db: Database, project_id: str, paper_ids: list[str]) -> list[dict]:
    return [{"paper_id": paper_id, "title": db.one("SELECT title FROM paper WHERE id = ? AND project_id = ?",
                                                   (paper_id, project_id))["title"]} for paper_id in paper_ids]


def shown(db: Database, row: dict) -> dict:
    """What a request of gate 6 is about, as the records stand now, and whether that is what it hashed.

    For the list: what each search found, the distinct papers, how many the owner excluded under
    each criterion at each stage, the papers not retrieved and the included ones by title. For the
    citations: each statement with its counted strength and its citations.
    """
    part = part_of(row)
    if part is None:
        raise GateError(f"{row['id']} is not a request of gate 6 on a review")
    project_id, protocol_id = row["project_id"], row["subject_id"]
    # changed, problems and the list or citations below each read the records as they stand now;
    # shown is a display and takes no transaction.
    different = changed(db, row)
    said = {"part": part, "same": not different, "changed": different,
            "problems": problems(db, project_id, protocol_id, part)}
    if part == "citations":
        statements = citations(db, project_id, protocol_id)
        return {**said, "statements": [{
            "claim_id": item["claim_id"], "text": item["text"],
            # The counted strength, with the gate's own count of what is usable: its paper on the list too.
            "strength": {**synthesis.strength(db, project_id, item["claim_id"]),
                         "usable": sum(1 for link in item["citations"] if link["usable"]),
                         "off_list": sum(1 for link in item["citations"] if not link["on_list"])},
            "citations": [{key: link[key] for key in ("claim_passage_id", "relation", "paper", "quote", "left_out",
                                                      "owner", "on_list", "usable")} for link in item["citations"]],
        } for item in statements]}
    listed = literature.inclusion(db, project_id=project_id, protocol_id=protocol_id)
    excluded = literature_report.excluded_by_criterion(listed)
    searches = [{"registry": run["registry"], "query": run["query"], "found": run["found"]} for run in db.query(
        "SELECT s.registry, s.query, (SELECT COUNT(*) FROM search_hit h WHERE h.search_run_id = s.id) AS found "
        "FROM search_run s WHERE s.project_id = ? AND s.protocol_id = ? ORDER BY s.id", (project_id, protocol_id))]
    return {**said, "stages": listed["stages"], "searches": searches, "distinct": len(listed["papers"]),
            "excluded": excluded, "waiting": [item["why"] for item in listed["waiting"]],
            "not_retrieved": _titled(db, project_id, listed["not_retrieved"]),
            "included": _titled(db, project_id, listed["included"])}


def reviews(db: Database, project_id: str) -> list[dict]:
    """The reviews of a project: for each name, the newest recorded version that is signed."""
    newest: dict[str, dict] = {}
    for row in db.query("SELECT id, name, version, sha256, signed, body_json FROM protocol WHERE project_id = ? "
                        "ORDER BY id", (project_id,)):     # ids sort in the order rows were written
        body = body_of(row)
        if row["signed"] and body is not None and kind_of(body) == "review":
            newest[row["name"]] = row
    return [newest[name] for name in sorted(newest)]


def newest_request(db: Database, project_id: str, protocol_id: str, kind: tuple[int, str, str]) -> dict | None:
    """The newest request of one kind (gate, action, subject type) on one review, whatever its state."""
    return db.one("SELECT * FROM approval WHERE project_id = ? AND gate = ? AND action = ? AND subject_type = ? "
                  "AND subject_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",
                  (project_id, *kind, protocol_id))


def _part(db: Database, project_id: str, protocol_id: str, part: str) -> dict:
    row = newest_request(db, project_id, protocol_id, (GATE, *PARTS[part]))
    if row is None:
        return {"approval": None, "state": NOT_ASKED, "current": None}
    return {"approval": row["id"], "state": row["state"], "current": not changed(db, row)}


def state(db: Database, project_id: str) -> list[dict]:
    """Per review of the project: the newest request of each part, and whether both are approved and hold.

    ``current`` says whether what a request hashed is still what the database holds. A review is
    ``closed`` when both parts are approved and current.
    """
    found = []
    for review in reviews(db, project_id):
        parts = {part: _part(db, project_id, review["id"], part) for part in PARTS}
        found.append({"review": review["name"], "version": review["version"], "protocol_id": review["id"], **parts,
                      "closed": all(item["state"] == "approved" and item["current"] for item in parts.values())})
    return found
