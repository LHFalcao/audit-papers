"""The ideas of a new-method article: what it would contribute (phase 2; ADR-013, ADR-061).

An idea is one sentence saying the contribution and one saying the result that would refute it.
The owner writes his own (`record`); one role, the ideator, proposes others from the statements
of the review whose citations may all be used (`shown`, `record_proposals`). What an idea rests on
is a statement of the review or a paper of the article, each with one line saying why.

Nothing here judges an idea. No code and no role says whether an idea is new: no field holds
such a verdict, and the ideator is shown no idea and no decision of anyone.

The owner decides. He sends an idea to gate 1 (`select`: one request per idea, written in the
name of ``tool:ideas`` on his order, approved or rejected in the inbox) or rejects one he never
sent (`reject`: a decision of his on the idea, no request). Either way a rejection is a row of
`decision` on the idea with his reason, and the ideator does not get to propose the same words
again: the words of a rejected idea are compared by `fingerprint`, an exact match after case,
accents, punctuation and articles are set aside, and nothing looser. The owner may write any
words again. An idea is never edited: other words are another idea.

The idea of the article is the one whose request was approved last (`approved`). A study may
name it (`study_problem`): it is signed only while that idea is approved in its article.

STATUS: tested with stand-in providers. A real model proposed ideas through this module in the walk of the
new-method track on 2026-12-23 (placeholder text only, typed by the owner); no real article's statements were read.
"""

from __future__ import annotations

import json
import re
import unicodedata

from . import approvals, charter, contracts, literature_gate, review_conclusions, synthesis
from .db import Database
from .hashing import sha256_bytes, sha256_json
from .provenance import Provenance
from .store import insert

ACTOR = "tool:ideas"            # writes the request the owner orders
ROLE = "agent:ideator"
CONTRACT = "idea_proposals"
GATE = 1
ACTION = "approve_idea"
SUBJECT = "idea"
PHASE = 2
MIN_WORDS = 3
NOT_ASKED = literature_gate.NOT_ASKED
_OTHER_WORDS = "Other words are another idea: `auditpapers article idea` records yours"

# A word of an idea, in the order tried: a comparison sign; the percent sign; a number with its
# decimals, and its sign when the sign starts a word; a whole number with such a sign; a run of
# letters and digits of any script.
_WORD = re.compile(r"[<>]=?|%|(?<!\w)[+-]?\d+(?:[.,]\d+)+|(?<!\w)[+-]\d+|[^\W_]+")
_ARTICLES = frozenset({"a", "an", "the"})
# Signs as printed that NFKD does not fold into the signs typed: the minus sign, and less or greater
# than or equal to. Without this table they are no word and a sentence would lose its sign.
_PRINTED_SIGNS = str.maketrans({"\u2212": "-", "\u2264": "<=", "\u2265": ">="})


class IdeaError(ValueError):
    """An idea cannot be recorded, sent to the gate, rejected or proposed as asked."""


def words(text: str) -> list[str]:
    """The words of a sentence as ideas are compared: in the order written, without case and accents.

    Articles are dropped and nothing else is: "no", "not", "and" and "or" are words, and so are
    ``<``, ``>``, ``%`` and the sign of a number. A decimal number is one word whether it is
    written with a point or a comma. The printed minus sign (U+2212) and the printed less or greater
    than or equal to (U+2264, U+2265) are read as ``-``, ``<=`` and ``>=``.
    """
    typed = text.translate(_PRINTED_SIGNS)
    folded = "".join(char for char in unicodedata.normalize("NFKD", typed) if not unicodedata.combining(char))
    found = [word.replace(",", ".") if word[-1].isdigit() else word for word in _WORD.findall(folded.casefold())]
    return [word for word in found if word not in _ARTICLES]


def fingerprint(contribution: str) -> str:
    """What "the same words" means for two ideas: the hash of the words of the contribution, in order."""
    return sha256_bytes(" ".join(words(contribution)).encode("utf-8"))


def _article(db: Database, project_id: str) -> dict:
    """The charter in force of an article whose track has ideation, or the refusal."""
    name = db.one("SELECT name FROM project WHERE id = ?", (project_id,))["name"]
    found = charter.in_force(db, project_id)
    if found is None:
        raise IdeaError(f"'{name}' is not an article: an idea is recorded in an article of a new method, "
                        "a project whose charter the owner signed")
    refused = charter.outside_track(db, name, PHASE)
    if refused:
        raise IdeaError(refused)
    return found


def _sentence_faults(contribution: str, refuted_if: str) -> list[str]:
    """What is wrong with the two sentences of an idea, whoever wrote them."""
    wrong = []
    if not contribution.strip():
        wrong.append("the contribution is empty")
    elif len(words(contribution)) < MIN_WORDS:
        wrong.append(f"too few words to tell it from another idea: the contribution has fewer than {MIN_WORDS} "
                     "words that count")
    if not refuted_if.strip():
        wrong.append("the result that would refute it is empty")
    if "\n" in contribution.strip() or "\n" in refuted_if.strip():
        wrong.append("one sentence each: the contribution and the result that would refute it hold no line break")
    return wrong


def _kind(db: Database, project_id: str, record_id: str) -> str:
    """``statement`` or ``paper`` for a record an idea of this article may rest on, or the refusal."""
    if db.one("SELECT 1 FROM claim WHERE id = ? AND project_id = ? AND experiment_id IS NULL AND stale = 0 "
              "AND actor = ? AND source LIKE ?", (record_id, project_id, synthesis.SYNTHESIZER, f"{synthesis.SOURCE_PREFIX}%")):
        return "statement"
    if db.one("SELECT 1 FROM paper WHERE id = ? AND project_id = ?", (record_id, project_id)):
        return "paper"
    raise IdeaError(f"{record_id} is no statement of the review and no paper of this article")


def _write(db: Database, project_id: str, prov: Provenance, contribution: str, refuted_if: str,
           bases: list[tuple[str, str, str]]) -> str:
    idea_id = insert(db, "idea", {"project_id": project_id, "contribution": contribution.strip(),
                                  "refuted_if": refuted_if.strip(), "fingerprint": fingerprint(contribution)}, prov)
    for kind, record_id, why in bases:
        insert(db, "idea_basis", {"project_id": project_id, "idea_id": idea_id, "kind": kind,
                                  "record_id": record_id, "why": why.strip()}, prov)
    return idea_id


def record(db: Database, project_id: str, prov: Provenance, *, contribution: str, refuted_if: str,
           rests_on=()) -> str:
    """Record an idea of the owner, in his name, with what it rests on. Returns its id.

    ``rests_on`` is a sequence of ``(record id, why)``: a statement of the review or a paper of
    the article. It may be empty: an idea may rest on nothing.
    """
    prov.validate()
    if not prov.actor.startswith("human:"):
        raise IdeaError("the owner records his idea: an agent's idea is a proposal of the ideator "
                        "(`article ideate`), and a tool writes none")
    with db.tx():
        _article(db, project_id)
        wrong = _sentence_faults(contribution, refuted_if)
        if wrong:
            raise IdeaError("; ".join(wrong))
        bases, named = [], set()
        for record_id, why in rests_on:
            if not why.strip():
                raise IdeaError(f"say in one line why the idea rests on {record_id}")
            if record_id in named:
                raise IdeaError(f"{record_id} is named twice")
            named.add(record_id)
            bases.append((_kind(db, project_id, record_id), record_id, why))
        return _write(db, project_id, prov, contribution, refuted_if, bases)


def usable_statements(db: Database, project_id: str) -> tuple[list[dict], int]:
    """The statements the ideator may be shown, and how many statements the reviews have in all.

    For every review of the article, the statements of its newest synthesis that have a citation
    and whose citations may all be used as gate 6 counts it: the four checks passed, the fourth by
    the owner, and the paper is on the inclusion list. A stale statement is left out. Each comes
    with ``papers``: ``{paper id: key}`` as the synthesizer was shown them.
    """
    kept, total = [], 0
    for review in literature_gate.reviews(db, project_id):
        for item in literature_gate.citations(db, project_id, review["id"]):
            total += 1
            stale = db.one("SELECT stale FROM claim WHERE id = ?", (item["claim_id"],))["stale"]
            if stale or not item["citations"] or not all(link["usable"] for link in item["citations"]):
                continue
            kept.append({"claim_id": item["claim_id"], "protocol_id": review["id"], "review": review["name"],
                         "text": item["text"],
                         "papers": {link["paper_id"]: link["paper"] for link in item["citations"]}})
    return kept, total


def shown(db: Database, project_id: str) -> dict:
    """What the ideator is given, and how its answer is read back.

    ``statements``: each with a short reference (S1, S2, ...), its words and the keys of the
    papers it cites, in a fixed order (review by name, then statement). ``refs`` gives the
    statement of each reference, ``keys`` the paper of each key. Refused when no statement can be
    shown, or when one key names two papers among what is shown.
    """
    _article(db, project_id)
    usable, total = usable_statements(db, project_id)
    if not usable:
        raise IdeaError(f"there is nothing to show the ideator: the reviews of this article hold {total} "
                        "statement(s) and none has all its citations usable (the four checks passed, the fourth "
                        "by the owner, and the paper on the inclusion list)")
    statements, refs, keys = [], {}, {}
    for number, item in enumerate(usable, 1):
        ref = f"S{number}"
        refs[ref] = item["claim_id"]
        for paper_id, key in item["papers"].items():
            if keys.setdefault(key, paper_id) != paper_id:
                raise IdeaError(f"the key {key} names two papers among the statements that would be shown "
                                f"({keys[key]} and {paper_id}): the ideator names a paper by its key, so nothing is asked")
        statements.append({"ref": ref, "text": item["text"], "papers": sorted(item["papers"].values())})
    return {"statements": statements, "refs": refs, "keys": keys,
            "reviews": len({item["protocol_id"] for item in usable}), "left_out": total - len(usable)}


def _rejected(db: Database, project_id: str) -> dict[str, str]:
    """``{fingerprint: idea id}`` of the ideas of the article the owner rejected, computed again from their words."""
    return {fingerprint(row["contribution"]): row["id"] for row in db.query(
        "SELECT i.id, i.contribution FROM idea i WHERE i.project_id = ? AND EXISTS (SELECT 1 FROM decision d "
        "WHERE d.project_id = i.project_id AND d.subject_type = ? AND d.subject_id = i.id AND d.verdict = 'rejected') "
        "ORDER BY i.id", (project_id, SUBJECT))}


def _named_papers(text: str, keys) -> str | None:
    """Why these words name a paper they may not name, or None."""
    other = [word for word in synthesis._KEY_SHAPED.findall(text) if word[0].isupper() and word not in keys]
    if other:
        return f"names a paper in its words by a key it was not given: {other[0]}"
    if synthesis._ET_AL.search(text):
        return "names a paper in its words as 'et al.'"
    return None


def record_proposals(db: Database, project_id: str, answer: dict, given: dict, *, run_ref: str) -> dict:
    """Record the ideas the ideator proposed, in the contract ``idea_proposals``.

    ``given`` is what `shown` returned for the call. A proposal is left out, with why, when it
    names a statement it was not shown or a paper by a key it was not given, names in its words a
    paper by a key it was not given or as "et al." (a key it was given may stand in its words,
    although the role is told to keep keys to ``closest_papers``), has too few words or a line break, has the words of an idea the owner rejected, or has
    words already recorded in this article or earlier in the same answer. The others are kept, in
    the ideator's name. Returns the ids of the ideas recorded and the proposals refused.
    """
    found = contracts.errors_for(CONTRACT, answer)
    if found:
        raise IdeaError("the answer is not a set of idea proposals: " + "; ".join(found))
    prov = Provenance(ROLE, f"ideation of {project_id}", run_ref=run_ref)
    with db.tx():
        _article(db, project_id)
        rejected = _rejected(db, project_id)
        had = {fingerprint(row["contribution"]): row["id"] for row in db.query(
            "SELECT id, contribution FROM idea WHERE project_id = ? ORDER BY id DESC", (project_id,))}
        kept, refused = [], []
        for number, item in enumerate(answer["ideas"], 1):
            closest = item.get("closest_papers") or []
            texts = [item["contribution"], item["refuted_if"], *(basis["why"] for basis in item["rests_on"]),
                     *(paper["why"] for paper in closest)]
            mark = fingerprint(item["contribution"])
            wrong = [f"names the statement {basis['ref']}, which it was not shown"
                     for basis in item["rests_on"] if basis["ref"] not in given["refs"]]
            wrong += [f"names the paper {paper['key']} by a key it was not given"
                      for paper in closest if paper["key"] not in given["keys"]]
            wrong += [said for said in (_named_papers(text, given["keys"]) for text in texts) if said]
            wrong += _sentence_faults(item["contribution"], item["refuted_if"])
            if len({basis["ref"] for basis in item["rests_on"]}) < len(item["rests_on"]) or \
                    len({paper["key"] for paper in closest}) < len(closest):
                wrong.append("names the same statement or the same paper twice")
            if mark in rejected:
                wrong.append(f"its words are those of an idea that was rejected ({rejected[mark]})")
            elif mark in had:
                wrong.append(f"the same words are already recorded ({had[mark]})")
            if wrong:
                refused.append({"number": number, "contribution": item["contribution"], "why": wrong[0]})
                continue
            bases = [("statement", given["refs"][basis["ref"]], basis["why"]) for basis in item["rests_on"]]
            bases += [("paper", given["keys"][paper["key"]], paper["why"]) for paper in closest]
            had[mark] = _write(db, project_id, prov, item["contribution"], item["refuted_if"], bases)
            kept.append(had[mark])
    return {"ideas": kept, "refused": refused}


def _idea(db: Database, idea_id: str) -> dict:
    """The row of an idea, or a refusal when none is recorded."""
    row = db.one("SELECT * FROM idea WHERE id = ?", (idea_id,))
    if row is None:
        raise IdeaError(f"no idea {idea_id} is recorded")
    return row


def _bases(db: Database, idea_id: str) -> list[dict]:
    """What an idea rests on, in the order written: statements and papers, each with why."""
    return db.query("SELECT id, kind, record_id, why FROM idea_basis WHERE idea_id = ? ORDER BY id", (idea_id,))


def bundle(db: Database, project_id: str, idea_id: str) -> dict:
    """The three hashes a request on an idea keeps: its two sentences, what it rests on and why, and
    the records named (the words of each statement; the title, authors and year of each paper).

    Under the three keys every request carries (``approvals.request``): the sentences as ``code``,
    the bases as ``data``, the records named as ``config``."""
    row = db.one("SELECT contribution, refuted_if FROM idea WHERE id = ? AND project_id = ?", (idea_id, project_id))
    if row is None:
        raise IdeaError(f"no idea {idea_id} is recorded in this article")
    bases = _bases(db, idea_id)
    named = []
    for basis in bases:
        if basis["kind"] == "statement":
            named.append([basis["record_id"], db.one("SELECT text FROM claim WHERE id = ?", (basis["record_id"],))["text"]])
        else:
            paper = db.one("SELECT title, authors_json, year FROM paper WHERE id = ?", (basis["record_id"],))
            named.append([basis["record_id"], paper["title"], json.loads(paper["authors_json"]), paper["year"]])
    return {"code": sha256_json([row["contribution"], row["refuted_if"]]),
            "data": sha256_json([[basis["kind"], basis["record_id"], basis["why"]] for basis in bases]),
            "config": sha256_json(named)}


def _requests(db: Database, idea_id: str) -> list[dict]:
    """The requests of gate 1 on an idea, newest first. `select` writes at most one."""
    return db.query("SELECT * FROM approval WHERE gate = ? AND subject_type = ? AND subject_id = ? "
                    "ORDER BY created_at DESC, id DESC", (GATE, SUBJECT, idea_id))


def _plain_rejection(db: Database, idea_id: str) -> dict | None:
    """The owner's rejection of an idea he never sent to the gate, or None."""
    return db.one("SELECT id, rationale, created_at FROM decision WHERE subject_type = ? AND subject_id = ? "
                  "AND verdict = 'rejected' AND approval_id IS NULL ORDER BY id LIMIT 1", (SUBJECT, idea_id))


def _decided(db: Database, idea_id: str) -> str | None:
    """Why nothing more is asked or decided on this idea, or None while the owner may still reject it;
    ``select`` also refuses an idea whose request was cancelled."""
    plain = _plain_rejection(db, idea_id)
    if plain:
        return f"this idea was rejected ({plain['rationale']}). {_OTHER_WORDS}"
    requests = _requests(db, idea_id)
    if not requests:
        return None
    newest = requests[0]
    if newest["state"] == "waiting":
        return (f"this idea waits at gate 1: {newest['id']}. It is decided in the inbox "
                f"(`auditpapers inbox approve {newest['id']}`, or `inbox reject`)")
    if newest["state"] == "approved":
        return f"this idea was approved: {newest['id']}"
    if newest["state"] == "rejected":
        return f"this idea was rejected: {newest['id']} ({newest['state_reason']}). {_OTHER_WORDS}"
    return None


def select(db: Database, idea_id: str, prov: Provenance) -> str:
    """The owner sends an idea to gate 1. Returns the approval id.

    An idea is asked once: one that waits, was approved, was rejected or had a request of any
    state is refused. The request is written in the name of ``tool:ideas``, on his order, under
    the charter in force, so that he is the one who decides it.
    """
    prov.validate()
    if not prov.actor.startswith("human:"):
        raise IdeaError("the owner sends an idea to gate 1: a request is not made by an agent or a tool")
    with db.tx():
        row = _idea(db, idea_id)
        found = _article(db, row["project_id"])
        refused = _decided(db, idea_id)
        if refused:
            raise IdeaError(refused)
        asked = _requests(db, idea_id)
        if asked:
            raise IdeaError(f"this idea was asked once and its request was cancelled ({asked[0]['id']}): "
                            f"an idea is asked once. {_OTHER_WORDS}")
        requester = Provenance(ACTOR, f"idea:{idea_id} asked by {prov.actor}", run_ref=prov.run_ref or idea_id)
        return approvals.request(
            db, project_id=row["project_id"], gate=GATE, action=ACTION, subject_type=SUBJECT, subject_id=idea_id,
            bundle=bundle(db, row["project_id"], idea_id), max_budget_usd=0.0, protocol_sha256=found["sha256"],
            prov=requester)


def reject(db: Database, idea_id: str, prov: Provenance, *, reason: str) -> str:
    """The owner rejects an idea he did not send to gate 1: a decision of his on it. Returns its id.

    No request is written. An idea that waits at the gate is decided in the inbox; one that was
    approved or already rejected is refused.
    """
    prov.validate()
    if not prov.actor.startswith("human:"):
        raise IdeaError("the owner rejects an idea: a decision is not made by an agent or a tool")
    if not (reason or "").strip():
        raise IdeaError("say why: a rejected idea keeps the owner's reason")
    with db.tx():
        row = _idea(db, idea_id)
        refused = _decided(db, idea_id)
        if refused:
            raise IdeaError(refused)
        return insert(db, "decision", {
            "project_id": row["project_id"], "subject_type": SUBJECT, "subject_id": idea_id,
            "subject_sha256": approvals.bundle_sha256(bundle(db, row["project_id"], idea_id)),
            "verdict": "rejected", "rationale": reason.strip()}, prov)


def _basis_shown(db: Database, basis: dict) -> dict:
    """A basis with the record it names as it stands now: the words of a statement, or the title and year of a paper."""
    found = {"kind": basis["kind"], "record_id": basis["record_id"], "why": basis["why"]}
    if basis["kind"] == "statement":
        found["text"] = db.one("SELECT text FROM claim WHERE id = ?", (basis["record_id"],))["text"]
    else:
        paper = db.one("SELECT title, year FROM paper WHERE id = ?", (basis["record_id"],))
        found |= {"title": paper["title"], "year": paper["year"]}
    return found


def _as_it_stands(db: Database, row: dict) -> dict:
    """An idea with its bases as they read now and its state: the state of its newest request at
    gate 1, or not asked; a rejection the owner made without a request overrides it. The reason is
    the owner's: the one of the rejected request, or of that plain rejection."""
    requests = _requests(db, row["id"])
    plain = _plain_rejection(db, row["id"])
    state, approval_id, reason = NOT_ASKED, None, None
    if requests:
        state, approval_id = requests[0]["state"], requests[0]["id"]
        reason = requests[0]["state_reason"] if state == "rejected" else None
    if plain:
        state, reason = "rejected", plain["rationale"]
    return {"id": row["id"], "by": row["actor"], "created_at": row["created_at"],
            "contribution": row["contribution"], "refuted_if": row["refuted_if"],
            "bases": [_basis_shown(db, basis) for basis in _bases(db, row["id"])],
            "state": state, "approval_id": approval_id, "reason": reason}


def ideas(db: Database, project_id: str) -> list[dict]:
    """Every idea of the article in the order written: who wrote it, what it rests on (each record
    as it stands now), its state (``not asked``, or the state of its request, or ``rejected``), the
    request and the owner's reason for a rejection."""
    return [_as_it_stands(db, row) for row in db.query("SELECT * FROM idea WHERE project_id = ? ORDER BY id", (project_id,))]


def approved(db: Database, project_id: str) -> dict | None:
    """The idea of the article: the one whose request at gate 1 was approved last, or None.

    ``others`` are the other ideas whose request stands approved. "Last" is read from the row of the
    approving decision: decision ids sort in the order they were written (ids.new_id), also within
    one millisecond, where the time of a decision cannot tell two of them apart.
    """
    rows = db.query(
        "SELECT a.id, a.subject_id FROM approval a WHERE a.project_id = ? AND a.gate = ? AND a.subject_type = ? "
        "AND a.state = 'approved' ORDER BY (SELECT MAX(d.id) FROM decision d WHERE d.approval_id = a.id "
        "AND d.verdict = 'approved') DESC, a.id DESC", (project_id, GATE, SUBJECT))
    if not rows:
        return None
    return {"id": rows[0]["subject_id"], "approval_id": rows[0]["id"], "others": [row["subject_id"] for row in rows[1:]]}


def state(db: Database, project_id: str) -> dict:
    """What phase 2 is read from: the idea of the article, how many ideas are recorded, the requests
    that wait, and how many ideas were rejected or never asked."""
    found = ideas(db, project_id)
    return {"approved": approved(db, project_id), "count": len(found),
            "waiting": [item["approval_id"] for item in found if item["state"] == "waiting"],
            "rejected": sum(item["state"] == "rejected" for item in found),
            "not_asked": sum(item["state"] == NOT_ASKED for item in found)}


def study_problem(db: Database, body: dict) -> str | None:
    """Why a study that names an idea cannot be signed, or None (also when it names none).

    The idea is one of the article the study names, and its request at gate 1 stands approved.
    """
    idea_id = body.get("idea")
    if not idea_id:
        return None
    if not body.get("article"):
        return (f"the study names the idea {idea_id} and no article: an idea is of an article, so the study names "
                "it with `article:`")
    project = db.one("SELECT id FROM project WHERE name = ?", (body["article"],))
    row = db.one("SELECT * FROM idea WHERE id = ? AND project_id = ?", (idea_id, project["id"] if project else ""))
    if row is None:
        return f"{idea_id} is not an idea of the article '{body['article']}'"
    found = _as_it_stands(db, row)
    if found["state"] != "approved":
        # a request at gate 1 is never moved to executing (approvals.mark_executing takes gate 3 only),
        # so these are its states besides approved
        said = {NOT_ASKED: "was not sent to gate 1 (`auditpapers article select-idea`)",
                "waiting": f"waits at gate 1 ({found['approval_id']})", "rejected": "was rejected",
                "cancelled": f"had its approval cancelled ({found['approval_id']})"}[found["state"]]
        return (f"the idea {idea_id} {said}: a study names an idea the owner approved at gate 1 in the "
                f"article '{body['article']}'")
    return None


def shown_at_gate(db: Database, row: dict) -> dict:
    """What `inbox show` prints for a request on an idea: the idea as `ideas` lists it, and for
    each statement it rests on how many of its citations may be used today."""
    found = _as_it_stands(db, _idea(db, row["subject_id"]))
    for basis in found["bases"]:
        if basis["kind"] != "statement":
            continue
        review = review_conclusions.review_of(db, row["project_id"], basis["record_id"])
        links = literature_gate.links_of(db, row["project_id"], review, basis["record_id"])
        basis["citations"], basis["usable"] = len(links), sum(link["usable"] for link in links)
    return found
