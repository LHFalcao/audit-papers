"""Extraction by a model: what one paper reports for each field of the protocol.

(``extraction.py`` turns a PDF into passages. This module asks a model to read them.)

An extractor is asked about one paper in a call with no tools. It is given the fields of
the signed protocol and the passages of the paper, numbered, and nothing else. For each
field it answers "not reported", or a value with the number of a passage and the words it
copied from it. What code does with each answer:

- the passage must be one of this paper's, the quote must be in it character for
  character (``literature.locate_quote``: no ellipsis, no paraphrase), a number must be
  written in the quote, every item of a list must be written in the quote, and the value
  must have the field's type;
- an answer that passes is written as the extractor's row, a proposal; ``not reported`` is
  written as such;
- an answer that fails is **not written**. The extractor is asked once more about the
  fields that failed, told which check failed and nothing about what the answer should be;
  what fails again stays out and is listed as a defect in the report of the extraction;
- a field for which the extractor first gave a value and then, asked again, says "not
  reported" is left unresolved: one of its two answers is wrong and code cannot tell which
  (seen on 2026-12-07: a count written in words failed the number check, and the second
  answer was "not reported" for a paper that states it);
- a quote from a passage that carries instruction-like text is refused.

The check can only be passed by words that are in the paper, so asking again cannot move
its target: a second attempt can find the right words or give up, not make a quote true.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from . import literature, roles, store
from .data.fetch import store_bronze
from .db import Database
from .hashing import canonical_json
from .provenance import Provenance
from .providers.base import QuotaExceeded, RunContext, StructuredProvider
from .security.prompts import scan_injection

ROLE = "agent:extractor"
MAX_ROUNDS = 2
CHECKS = 2          # raised when the checks change, so that earlier answers are asked again
MIN_QUOTE = 15
_SOURCE = "extractor:"
_TYPES = {"string": str, "number": (int, float), "boolean": bool, "list": list}


def _source(provider: str, model: str) -> str:
    return f"{_SOURCE}{provider}/{model}@{roles.load('extractor').sha256[:12]}c{CHECKS}"


def label(provider: StructuredProvider) -> str:
    """The source an answer of this provider is written with, under the current contract."""
    return _source(provider.name, provider.model)


def family(source: str) -> str:
    return source.split("@", 1)[0]


def fields_text(body: dict) -> str:
    """The protocol's extraction fields as the extractor reads them."""
    lines = ["Fields to fill, one answer each:"]
    lines += [f"  {item['name']} ({item['type']}): {item['description']}" for item in body["extraction_fields"]]
    return "\n".join(lines)


def passages_text(passages: list[dict]) -> str:
    """The passages of a paper, each under its number and page."""
    return "\n\n".join(
        f"[{row['ordinal']}] (page {row['page'] if row['page'] is not None else '?'}) {row['text']}"
        for row in passages)


def _document(db: Database, project_id: str, paper_id: str) -> tuple[dict, list[dict]]:
    """The newest document of a paper and its passages."""
    document = db.one("SELECT * FROM document WHERE project_id = ? AND paper_id = ? "
                      "ORDER BY created_at DESC, id DESC", (project_id, paper_id))
    if not document:
        raise literature.LiteratureError("no text is stored for this paper: read its PDF first")
    passages = db.query("SELECT id, ordinal, page, text FROM passage WHERE document_id = ? ORDER BY ordinal",
                        (document["id"],))
    return document, passages


def check(answer: dict, kinds: dict, by_ordinal: dict, flagged: set) -> tuple[dict | None, str | None]:
    """One answer against the paper: ``(what to record, None)`` or ``(None, why it fails)``.

    What to record is ``{"field", "reported", "value", "passage_id", "quote"}``.
    """
    name = answer["field"]
    if name not in kinds:
        return None, "this is not a field of the protocol"
    if not answer["reported"]:
        if answer.get("value") is not None or answer.get("passage") is not None or answer.get("quote"):
            return None, "an answer marked not reported carries a value, a passage or a quote"
        return {"field": name, "reported": False, "value": None, "passage_id": None, "quote": None}, None
    value, kind = answer.get("value"), kinds[name]
    if value is None or not isinstance(value, _TYPES[kind]) or (kind == "number" and isinstance(value, bool)):
        return None, f"the value is not a {kind}"
    passage = by_ordinal.get(answer.get("passage"))
    if passage is None:
        return None, f"there is no passage {answer.get('passage')} in this paper"
    if passage["ordinal"] in flagged:
        return None, f"passage {passage['ordinal']} carries instruction-like text and is not quoted from"
    try:
        quote, _ = literature.locate_quote(answer.get("quote") or "", passage["text"], min_chars=MIN_QUOTE)
    except literature.QuoteNotFound:
        return None, f"the quote is not in passage {passage['ordinal']} character for character"
    except literature.LiteratureError as error:
        return None, str(error)
    if kind == "number" and not literature._number_in(value, quote):
        return None, "the number is not written in the quote"
    if kind == "list":
        if not value or not all(isinstance(item, str) and item.strip() for item in value):
            return None, "a list holds at least one item and only text"
        folded = quote.casefold()
        missing = [item for item in value if literature.matching_form(item).casefold() not in folded]
        if missing:
            return None, f"not written in the quote: {', '.join(missing)[:200]}"
    return {"field": name, "reported": True, "value": value, "passage_id": passage["id"], "quote": quote}, None


def extract_paper(
    db: Database, project_id: str, protocol_id: str, paper_id: str, *,
    providers: list[StructuredProvider], run_ref: str, home: str | Path | None = None,
) -> dict:
    """Ask an extractor about one paper, check every answer and record what passes."""
    _, body = literature._review_protocol(db, project_id, protocol_id)
    literature._require(db, "paper", paper_id, project_id)
    document, passages = _document(db, project_id, paper_id)
    kinds = {item["name"]: item["type"] for item in body["extraction_fields"]}
    by_ordinal = {row["ordinal"]: row for row in passages}
    flagged = {row["ordinal"] for row in passages if scan_injection(row["text"])}
    contract = roles.load("extractor")
    inputs = {"fields": fields_text(body), "passages": passages_text(passages)}
    accepted: dict[str, dict] = {}
    defects: list[dict] = []
    calls, source, waiting_fields = [], None, list(kinds)
    claimed: set[str] = set()                     # fields the extractor gave a value for
    for round_no in range(1, MAX_ROUNDS + 1):
        ctx = RunContext(db=db, run_id=run_ref, project_id=project_id, agent=ROLE)
        generation, _ = roles.run_structured(ctx, providers, contract, inputs, attempt_no=round_no,
                                             cycle=f"extract:{paper_id}")
        calls.append(generation.call_id)
        source = _source(generation.provider, generation.model)
        failed: dict[str, str] = {}
        seen: set[str] = set()
        for answer in generation.data["fields"]:
            name = answer["field"]
            if name in seen or name in accepted or (name in kinds and name not in waiting_fields):
                continue                              # the first answer for a field is the one checked
            seen.add(name)
            row, why = check(answer, kinds, by_ordinal, flagged)
            if row is not None and not row["reported"] and name in claimed:
                row, why = None, "a value was given first and then 'not reported': left for the owner"
            if answer["reported"] and name in kinds:
                claimed.add(name)
            if row is not None:
                accepted[name] = row
            else:
                failed[name] = why
                defects.append({"round": round_no, "field": name, "why": why, "answer": answer})
        for name in waiting_fields:
            if name not in seen:
                failed[name] = "no answer was given for this field"
                defects.append({"round": round_no, "field": name, "why": failed[name], "answer": None})
        waiting_fields = [name for name in kinds if name not in accepted]
        if not waiting_fields:
            break
        inputs = dict(inputs, earlier_defects="\n".join(
            ["Answer only these fields again. Your first answer for each failed the check named:"]
            + [f"  {name}: {failed.get(name, 'no usable answer')}" for name in waiting_fields]
            + ["Look for words in the passages that pass the check. Copy them exactly."]))
    prov = Provenance(ROLE, source, run_ref=run_ref)
    recorded = []
    with db.tx():
        for name in kinds:
            row = accepted.get(name)
            if row is None:
                continue
            extraction_id = literature.extract(
                db, project_id=project_id, protocol_id=protocol_id, paper_id=paper_id, field=name,
                prov=prov, value=row["value"], passage_id=row["passage_id"], quote=row["quote"])
            recorded.append({"extraction_id": extraction_id, **row})
    report = {"paper_id": paper_id, "document_id": document["id"], "extractor": source,
              "rounds": len(calls), "calls": calls, "fields": len(kinds),
              "reported": sum(1 for row in recorded if row["reported"]),
              "not_reported": sum(1 for row in recorded if not row["reported"]),
              "unresolved": waiting_fields, "defects": defects,
              "passages_with_instruction_like_text": sorted(flagged)}
    if home is not None:
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / f"{paper_id}.extraction.json"
            staged.write_bytes(canonical_json(report).encode("utf-8"))
            stored, digest = store_bronze(home, staged)
        store.insert(db, "artifact", {
            "project_id": project_id, "run_id": None, "kind": "report",
            "uri": stored.relative_to(Path(home)).as_posix(), "sha256": digest, "format": "json",
            "bytes": stored.stat().st_size,
        }, Provenance("tool:extraction-check", f"extraction:{paper_id}@{source}", run_ref=run_ref))
        report["report_uri"] = stored.relative_to(Path(home)).as_posix()
    report["recorded"] = recorded
    return report


def waiting(db: Database, project_id: str, protocol_id: str, extractor: str) -> list[str]:
    """Papers the owner included, with a text stored, that this extractor has not answered about.

    ``extractor`` carries the contract's version: after a rewording, every paper waits again.
    """
    included = [row["paper_id"] for row in literature.screening_status(
        db, project_id=project_id, protocol_id=protocol_id, stage="title_abstract")
        if row["verdict"] == "include"]
    done = {row["paper_id"] for row in db.query(
        "SELECT DISTINCT paper_id FROM extraction WHERE project_id = ? AND protocol_id = ? "
        "AND actor = ? AND source = ?", (project_id, protocol_id, ROLE, extractor))}
    return [paper_id for paper_id in included if paper_id not in done and db.one(
        "SELECT 1 AS found FROM document WHERE project_id = ? AND paper_id = ?", (project_id, paper_id))]


def extract_waiting(
    db: Database, project_id: str, protocol_id: str, *, providers: list[StructuredProvider],
    run_ref: str, home: str | Path | None = None, limit: int | None = None,
) -> list[dict]:
    """One extraction for each waiting paper. A usage limit ends the run at once."""
    out = []
    for paper_id in waiting(db, project_id, protocol_id, label(providers[0]))[:limit]:
        try:
            out.append(extract_paper(db, project_id, protocol_id, paper_id, providers=providers,
                                     run_ref=run_ref, home=home))
        except QuotaExceeded as error:
            out.append({"paper_id": paper_id, "error": f"usage limit reached, stopped here: {error}"[:300],
                        "stopped": True})
            break
        except (literature.LiteratureError, RuntimeError, ValueError) as error:
            out.append({"paper_id": paper_id, "error": f"{type(error).__name__}: {error}"[:300]})
    return out


def answers(db: Database, project_id: str, protocol_id: str, paper_id: str) -> list[dict]:
    """Every answer recorded for a paper, newest last: field, value, words, page, by whom."""
    return db.query(
        "SELECT e.id, e.field, e.reported, e.value_json, e.quote, e.actor, e.source, e.created_at, "
        "ps.ordinal AS passage, ps.page FROM extraction e LEFT JOIN passage ps ON ps.id = e.passage_id "
        "WHERE e.project_id = ? AND e.protocol_id = ? AND e.paper_id = ? ORDER BY e.id",
        (project_id, protocol_id, paper_id))
