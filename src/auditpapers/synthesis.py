"""Statements about what the included papers report, and a second reading of each citation.

Two roles, each a call with no tools:

**The synthesizer** is given the review question and passages of the included papers:
only passages a recorded extraction already points to, grouped under a short key per
paper. It writes one-sentence statements about what named papers report, each with the
passages and the words behind it. Code then checks every statement:

- every reference is a passage it was shown, and the quote is in that passage character
  for character (``literature.cite`` refuses anything else);
- every paper the statement names is quoted, from exactly one passage, and the statement
  names no paper it was not shown. One passage per paper keeps a statement small enough
  for that passage alone to carry it (first real runs, 2026-12-07: asked in words only,
  the synthesizer still spread a statement over two passages of one paper, and the second
  reader then failed each for showing only half);
- every number in the statement is written in one of its quotes: the model does no
  arithmetic here either;
- a passage that carries instruction-like text is not quoted from.

A statement that fails any of these is not recorded. The synthesizer is asked once more
about the ones that failed, told which check failed, and what it then writes is checked
the same way. One that passes becomes a claim
(a proposal) with its citation links, and the first three checks of each citation are
recorded by code: the reference exists, the version is the one read, the passage was
located. The fourth, whether the passage supports the statement, is not code's to make.

**The challenger** is the second reader of that fourth check. It is given one statement,
one passage, whole, with the quoted words, and the key of the paper the passage comes
from; not the relation the synthesizer claimed. It judges what the statement attributes
to that paper and nothing else (first real run, 2026-12-07: without the key it failed a
passage for not showing what the statement said about another paper). Its verdict is
recorded as a model's judgment: a proposal. Only the owner's judgment makes a citation
usable (``literature.citation_status``).

**Strength** is counted, never judged: how many papers a statement is tied to on each
side, and how many of those ties the owner has confirmed.
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

from . import literature, roles, store
from .data.fetch import store_bronze
from .db import Database
from .hashing import canonical_json
from .provenance import Provenance
from .providers.base import QuotaExceeded, RunContext, StructuredProvider
from .security.prompts import scan_injection

SYNTHESIZER = "agent:synthesizer"
CHALLENGER = "agent:challenger"
CHECKER = "tool:synthesis-check"
JUDGE = "tool:challenge"
MAX_ROUNDS = 2
_AGAIN = ("These statements of your first answer failed a check and were not recorded. Write them "
          "again so that they pass, or leave one out if the evidence does not carry it. Do not "
          "repeat the statements that are not listed here.")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")
_NAME = re.compile(r"[^\W\d_]+")


def _version(role: str) -> str:
    return roles.load(role).sha256[:12]


def cite_keys(papers: list[dict]) -> dict[str, str]:
    """``{paper id: key}``: first author's family name and the year, made unique by a letter.

    The key is how a statement names a paper. It is made by code from the registry record,
    in a stable order, so the same paper gets the same key in every call.
    """
    keys: dict[str, str] = {}
    used: dict[str, int] = {}
    for paper in sorted(papers, key=lambda row: row["id"]):
        authors = json.loads(paper["authors_json"] or "[]")
        words = _NAME.findall(authors[0]) if authors else []
        base = (words[-1] if words else "Paper") + str(paper["year"] or "")
        count = used.get(base, 0)
        used[base] = count + 1
        keys[paper["id"]] = base if count == 0 else f"{base}{chr(ord('a') + count)}"
    return keys


def _included(db: Database, project_id: str, protocol_id: str) -> list[dict]:
    wanted = [row["paper_id"] for row in literature.screening_status(
        db, project_id=project_id, protocol_id=protocol_id, stage="title_abstract")
        if row["verdict"] == "include"]
    return [db.one("SELECT id, authors_json, year, title FROM paper WHERE id = ? AND project_id = ?",
                   (paper_id, project_id)) for paper_id in wanted]


def evidence(db: Database, project_id: str, protocol_id: str) -> tuple[str, dict]:
    """The evidence text for the synthesizer, and ``{reference: passage row}``.

    The passages are those a reported extraction of an included paper points to: words
    already located in the paper, not the whole text.
    """
    papers = _included(db, project_id, protocol_id)
    keys = cite_keys(papers)
    shown: dict[str, dict] = {}
    blocks = []
    for paper in papers:
        rows = db.query(
            "SELECT DISTINCT ps.id, ps.ordinal, ps.page, ps.text FROM extraction e "
            "JOIN passage ps ON ps.id = e.passage_id WHERE e.project_id = ? AND e.protocol_id = ? "
            "AND e.paper_id = ? AND e.reported = 1 ORDER BY ps.ordinal",
            (project_id, protocol_id, paper["id"]))
        if not rows:
            continue
        key = keys[paper["id"]]
        lines = [f"PAPER {key}"]
        for row in rows:
            ref = f"{key}:{row['ordinal']}"
            shown[ref] = {**row, "paper_id": paper["id"], "key": key,
                          "flagged": bool(scan_injection(row["text"]))}
            lines.append(f"[{ref}] {row['text']}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks), shown


def check_statement(statement: dict, shown: dict) -> str | None:
    """Why a statement cannot be recorded, or ``None``."""
    text = statement["text"]
    keys = {row["key"] for row in shown.values()}
    quoted_keys, quotes = set(), []
    for item in statement["evidence"]:
        passage = shown.get(item["ref"])
        if passage is None:
            return f"{item['ref']} is not a passage of the evidence"
        if passage["flagged"]:
            return f"{item['ref']} carries instruction-like text and is not quoted from"
        try:
            quote, _ = literature.locate_quote(item["quote"], passage["text"])
        except literature.QuoteNotFound:
            return f"the quote is not in {item['ref']} character for character"
        except literature.LiteratureError as error:
            return str(error)
        if passage["key"] in quoted_keys:
            return (f"two passages of {passage['key']} are cited: one statement cites one passage per "
                    f"paper; write two statements")
        quoted_keys.add(passage["key"])
        quotes.append(quote)
    if not any(item["relation"] == "supports" for item in statement["evidence"]):
        return ("no passage is cited in support: 'contradicts' is for a passage that says the opposite "
                "of the statement; a statement that two papers differ is supported by each paper's passage")
    named = {key for key in keys if re.search(r"(?<![\w])" + re.escape(key) + r"(?![\w])", text)}
    if not named:
        return "the statement names no paper of the evidence by its key"
    unquoted = sorted(named - quoted_keys)
    if unquoted:
        return f"the statement names {', '.join(unquoted)} and quotes nothing from it"
    bare = text
    for key in keys:
        bare = bare.replace(key, " ")
    for literal in _NUMBER.findall(bare):
        value = float(literal) if "." in literal else int(literal)
        if not any(literature._number_in(value, quote) for quote in quotes):
            return f"the number {literal} is not written in any quote of the statement"
    return None


def synthesize(
    db: Database, project_id: str, protocol_id: str, *, providers: list[StructuredProvider],
    run_ref: str, home: str | Path | None = None,
) -> dict:
    """Ask the synthesizer for statements, check each, record what passes with its citations."""
    _, body = literature._review_protocol(db, project_id, protocol_id)
    text, shown = evidence(db, project_id, protocol_id)
    if not shown:
        raise literature.LiteratureError(
            "no evidence yet: a statement is built from passages a recorded extraction points to")
    contract = roles.load("synthesizer")
    question = (f"Review question: {' '.join(body['question'].split())}\n"
                f"Kind of review: {body.get('review_kind') or 'not stated'}")
    inputs = {"question": question, "evidence": text}
    recorded, refused, calls, source = [], [], [], None
    for round_no in range(1, MAX_ROUNDS + 1):
        ctx = RunContext(db=db, run_id=run_ref, project_id=project_id, agent=SYNTHESIZER)
        generation, _ = roles.run_structured(ctx, providers, contract, inputs, attempt_no=round_no,
                                             cycle=f"synthesis:{protocol_id}")
        calls.append(generation.call_id)
        source = f"synthesis:{protocol_id}:{generation.provider}/{generation.model}@{contract.sha256[:12]}"
        failed = []
        for statement in generation.data["statements"]:
            why = check_statement(statement, shown)
            if why:
                failed.append({"round": round_no, "text": statement["text"], "why": why})
                continue
            if any(row["text"] == statement["text"].strip() for row in recorded):
                continue                                  # the same sentence twice is one statement
            with db.tx():
                claim_id = store.insert(db, "claim", {"project_id": project_id, "experiment_id": None,
                                                      "text": statement["text"].strip()},
                                        Provenance(SYNTHESIZER, source, run_ref=run_ref))
                links = [literature.cite(
                    db, project_id=project_id, claim_id=claim_id, passage_id=shown[item["ref"]]["id"],
                    quote=item["quote"], relation=item["relation"],
                    prov=Provenance(CHECKER, f"claim:{claim_id}", run_ref=run_ref))
                    for item in statement["evidence"]]
            recorded.append({"claim_id": claim_id, "text": statement["text"].strip(), "citations": links,
                             "round": round_no})
        refused += failed
        if not failed:
            break
        inputs = dict(inputs, earlier_defects="\n".join(
            [_AGAIN, *(f"  - {row['text']}\n    failed: {row['why']}" for row in failed)]))
    still = [row for row in refused if row["round"] == len(calls)] if len(calls) == MAX_ROUNDS else []
    report = {"protocol_id": protocol_id, "synthesizer": source, "calls": calls, "rounds": len(calls),
              "refused_at_the_end": still,
              "passages_shown": len(shown), "papers_shown": len({row["key"] for row in shown.values()}),
              "recorded": recorded, "refused": refused}
    if home is not None:
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / "synthesis.json"
            staged.write_bytes(canonical_json(report).encode("utf-8"))
            stored, digest = store_bronze(home, staged)
        store.insert(db, "artifact", {
            "project_id": project_id, "run_id": None, "kind": "report",
            "uri": stored.relative_to(Path(home)).as_posix(), "sha256": digest, "format": "json",
            "bytes": stored.stat().st_size,
        }, Provenance(CHECKER, f"synthesis:{protocol_id}", run_ref=run_ref))
        report["report_uri"] = stored.relative_to(Path(home)).as_posix()
    return report


# --- the second reading ----------------------------------------------------

def statements(db: Database, project_id: str, protocol_id: str, *, every_run: bool = False) -> list[dict]:
    """The statements of the latest synthesis of a review, oldest first.

    Asking the synthesizer again writes new statements; the earlier ones stay in the record
    and are left out here unless ``every_run`` is set.
    """
    rows = db.query("SELECT id, text, source, run_ref, created_at FROM claim WHERE project_id = ? "
                    "AND actor = ? AND source LIKE ? ORDER BY id",
                    (project_id, SYNTHESIZER, f"synthesis:{protocol_id}:%"))
    if every_run or not rows:
        return rows
    return [row for row in rows if row["run_ref"] == rows[-1]["run_ref"]]


def fourth_check(db: Database, claim_passage_id: str) -> dict | None:
    """The latest judgment of whether a passage supports its statement, and whose it is."""
    row = db.one("SELECT outcome, method, details_json FROM citation_check WHERE claim_passage_id = ? "
                 "AND level = 4 ORDER BY id DESC", (claim_passage_id,))
    if not row:
        return None
    return {"by": "owner" if row["method"] == "human-judgment" else "second reader",
            "outcome": row["outcome"], "verdict": json.loads(row["details_json"]).get("verdict")}


def _judged(db: Database, link_id: str, challenger: str) -> bool:
    return any(json.loads(row["details_json"]).get("challenger") == challenger for row in db.query(
        "SELECT details_json FROM citation_check WHERE claim_passage_id = ? AND method = 'model-judgment'",
        (link_id,)))


def challenge(
    db: Database, project_id: str, protocol_id: str, *, providers: list[StructuredProvider],
    run_ref: str, limit: int | None = None,
) -> list[dict]:
    """A second reader's judgment for each citation it has not judged. A usage limit ends the run.

    The judgment is recorded as the fourth check with the method ``model-judgment``: when it
    passes it shows as "proposed", never as verified.
    """
    contract = roles.load("challenger")
    challenger = f"challenger:{providers[0].name}/{providers[0].model}@{contract.sha256[:12]}"
    keys = cite_keys(_included(db, project_id, protocol_id))
    out = []
    for claim in statements(db, project_id, protocol_id):
        for link in db.query("SELECT cp.id, cp.relation, cp.quote, ps.text, d.paper_id FROM claim_passage cp "
                             "JOIN passage ps ON ps.id = cp.passage_id JOIN document d ON d.id = ps.document_id "
                             "WHERE cp.claim_id = ? ORDER BY cp.id", (claim["id"],)):
            if _judged(db, link["id"], challenger):
                continue
            if limit is not None and len(out) >= limit:
                return out
            ctx = RunContext(db=db, run_id=run_ref, project_id=project_id, agent=CHALLENGER)
            passage = f"Passage:\n{link['text']}\n\nWords quoted from it:\n{link['quote']}"
            key = keys.get(link["paper_id"], "by no key")
            which = f"The passage comes from the paper the statement calls {key}."
            try:
                generation, hits = roles.run_structured(ctx, providers, contract, {
                    "statement": claim["text"], "passage": passage, "paper": which})
            except QuotaExceeded as error:
                out.append({"claim_passage_id": link["id"], "stopped": True,
                            "error": f"usage limit reached, stopped here: {error}"[:300]})
                return out
            except (RuntimeError, ValueError) as error:
                out.append({"claim_passage_id": link["id"], "error": f"{type(error).__name__}: {error}"[:300]})
                continue
            verdict = generation.data["verdict"]
            passed = verdict == link["relation"]
            literature.check(
                db, project_id=project_id, claim_passage_id=link["id"], level=4,
                outcome="pass" if passed else "fail", method="model-judgment",
                prov=Provenance(JUDGE, f"task:{generation.call_id}", run_ref=run_ref),
                details={"challenger": challenger, "verdict": verdict, "claimed": link["relation"],
                         "reason": generation.data["reason"].strip()[:600],
                         "instruction_like": sorted({hit["pattern"] for hit in hits})})
            out.append({"claim_passage_id": link["id"], "claim_id": claim["id"], "verdict": verdict,
                        "claimed": link["relation"], "agrees": passed,
                        "reason": generation.data["reason"].strip()})
    return out


def judge(db: Database, project_id: str, claim_passage_id: str, *, supports: bool, prov: Provenance,
          note: str | None = None, review_seconds: float | None = None) -> str:
    """The owner's own judgment of one citation: the fourth check, the one that counts."""
    if prov.kind != "human":
        raise literature.LiteratureError("whether a passage supports a statement is judged by a human")
    details = {key: value for key, value in (("note", note), ("review_seconds", review_seconds))
               if value is not None}
    return literature.check(db, project_id=project_id, claim_passage_id=claim_passage_id, level=4,
                            outcome="pass" if supports else "fail", method="human-judgment", prov=prov,
                            details=details)


def next_for_owner(db: Database, project_id: str, protocol_id: str) -> dict | None:
    """The next citation the owner has not judged, without the second reader's verdict.

    Shown: the statement, the key of the paper, the words quoted, the whole sentence they sit
    in, what the quote leaves out of it, and the whole passage.
    """
    keys = cite_keys(_included(db, project_id, protocol_id))
    left = []
    for claim in statements(db, project_id, protocol_id):
        for link in literature.citation_status(db, project_id=project_id, claim_id=claim["id"]):
            found = fourth_check(db, link["claim_passage_id"])
            if not found or found["by"] != "owner":
                left.append((claim, link))
    if not left:
        return None
    claim, link = left[0]
    row = db.one("SELECT cp.quote, ps.text, ps.page FROM claim_passage cp JOIN passage ps "
                 "ON ps.id = cp.passage_id WHERE cp.id = ?", (link["claim_passage_id"],))
    return {"claim_passage_id": link["claim_passage_id"], "claim_id": claim["id"], "left": len(left),
            "statement": claim["text"], "paper": keys.get(link["paper_id"], link["paper_id"]),
            "relation": link["relation"], "quote": row["quote"], "page": row["page"],
            "sentence": link["context"]["sentence"], "passage": row["text"],
            "left_out": link["context"]["negations"] + link["context"]["hedges"]}


def owner_minutes(db: Database, project_id: str, protocol_id: str) -> dict:
    """The owner's timed citation judgments: how many, and the minutes they took."""
    seconds = []
    for claim in statements(db, project_id, protocol_id, every_run=True):
        for row in db.query(
            "SELECT k.details_json FROM citation_check k JOIN claim_passage cp ON cp.id = k.claim_passage_id "
            "WHERE cp.claim_id = ? AND k.method = 'human-judgment'", (claim["id"],)):
            taken = json.loads(row["details_json"]).get("review_seconds")
            if taken is not None:
                seconds.append(float(taken))
    return {"decisions": len(seconds), "minutes": sum(seconds) / 60.0}


def strength(db: Database, project_id: str, claim_id: str) -> dict:
    """How much a statement rests on, by counting. No model and no judgment enters this.

    ``label``: ``contested`` when papers are cited on both sides, ``several sources`` for two
    or more supporting papers, ``single source`` for one, ``unsupported`` for none.
    ``usable`` counts the citations whose four checks passed, the fourth by the owner.
    """
    status = literature.citation_status(db, project_id=project_id, claim_id=claim_id)
    supporting = {row["paper_id"] for row in status if row["relation"] == "supports"}
    contradicting = {row["paper_id"] for row in status if row["relation"] == "contradicts"}
    label = ("contested" if supporting and contradicting else "several sources" if len(supporting) > 1
             else "single source" if supporting else "unsupported")
    judged = [fourth_check(db, row["claim_passage_id"]) for row in status]
    return {"label": label, "papers_supporting": len(supporting), "papers_contradicting": len(contradicting),
            "citations": len(status), "usable": sum(1 for row in status if row["verified"]),
            "refused_by_owner": sum(1 for found in judged
                                    if found and found["by"] == "owner" and found["outcome"] == "fail"),
            "second_reader_disagrees": sum(1 for found in judged
                                           if found and found["by"] != "owner" and found["outcome"] == "fail"),
            "waiting_for_owner": sum(1 for found in judged if not found or found["by"] != "owner")}
