"""Extraction by a model: what one paper reports for each field of the protocol.

(``extraction.py`` turns a PDF into passages. This module asks a model to read them.)

An extractor is asked about one paper in a call with no tools. It is given the fields of
the signed protocol and the passages of the paper, numbered, and nothing else. For each
field it answers "not reported", or a value with the number of a passage and the words it
copied from it. What code does with each answer:

- the passage must be one of this paper's, the quote must be in it character for
  character and as whole words and numbers (``literature.locate_quote``: no ellipsis, no
  paraphrase, no word or number cut short), a number must be written in the quote as a
  number with its sign (not as digits of a name nor as a zero-padded part of a date or a
  time; "0.00005", "5e-5" and "1,000" are numbers, "0,375" and "07" are not),
  every item of a list must be written in the quote as whole words, and the value must have
  the field's type;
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

The owner confirms, corrects or fills a field (``confirm``, ``owner_answer``) under the checks
of the words (in the passage, whole, a number written, every item of a list written whole; not
the minimum length nor the refusal of a flagged passage, which he reads himself); his latest answer for a field stands over every extractor's, in the synthesis's
evidence too (``literature.extraction_status``). Tested through the library and the command
`auditpapers literature field`.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from . import callguard, ledger, literature, roles, store
from .data.fetch import store_bronze
from .db import Database
from .hashing import canonical_json
from .provenance import Provenance
from .providers.base import ProviderError, QuotaExceeded, RunContext, StructuredProvider
from .security.prompts import scan_injection

ROLE = "agent:extractor"
MAX_ROUNDS = 2
# Raised when the checks change, so that earlier answers are asked again. 3: a quote and every
# item of a list are whole words and numbers of the passage, and a number is not read from the
# digits of a name nor without its minus sign; it is compared with the quote's numbers by value,
# so 0.00005 (5e-05 once parsed), "5e-5" and "3.0" for 3 are found, while a zero-padded part
# ("07" of a date), a decimal comma ("0,375") and "one of" prove no number; a quote does not
# start or end inside an exponent ("2.5E+3") or a fraction ("1/2").
CHECKS = 3
MIN_QUOTE = 15
_SOURCE = "extractor:"
_NOT_IN_QUOTE = "not written in the quote"
_TYPES = {"string": str, "number": (int, float), "boolean": bool, "list": list}


def _source(provider: str, model: str) -> str:
    """Who answered: the provider, the model, the version of the extractor's contract and of the
    checks its answers passed (``c<CHECKS>``)."""
    return f"{_SOURCE}{provider}/{model}@{roles.load('extractor').sha256[:12]}c{CHECKS}"


def label(provider: StructuredProvider) -> str:
    """The source an answer of this provider is written with, under the current contract."""
    return _source(provider.name, provider.model)


def family(source: str) -> str:
    """The extractor without the versions of contract and checks: ``extractor:<provider>/<model>``."""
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


def told(why: str) -> str:
    """What the extractor is told of a failed check: the check, never words the model wrote.

    The second attempt reads it as trusted context, outside the UNTRUSTED-DATA block. Every
    reason ``check`` gives is written by code except the items a list check missed and the
    passage number the model gave (an integer or null by the schema), which the model wrote:
    the report keeps them, the prompt names the check only.
    """
    if why.startswith(f"{_NOT_IN_QUOTE}:"):
        return f"an item of the list is {_NOT_IN_QUOTE} as whole words"
    return why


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
        missing = [item for item in value if not literature.written_whole(item, quote)]
        if missing:
            return None, f"{_NOT_IN_QUOTE}: {', '.join(missing)[:200]}"
    return {"field": name, "reported": True, "value": value, "passage_id": passage["id"], "quote": quote}, None


def extract_paper(
    db: Database, project_id: str, protocol_id: str, paper_id: str, *,
    providers: list[StructuredProvider], run_ref: str, home: str | Path | None = None,
) -> dict:
    """Ask an extractor about one paper, check every answer and record what passes.

    An error of the first call, or of a second call when the first passed nothing, leaves the
    function before anything is written: the paper still waits. When the second call fails (it
    cannot be given, the provider fails, a budget or call limit refuses it) after the first passed
    some answers, those answers are recorded and the report says why under ``stopped``. The paper
    then no longer waits for this extractor, and its other fields are left for the owner
    (`literature field`), so that the same first call is not paid again. The error is raised
    again after the report when it ends the run (``_ends_the_run``), so that ``extract_waiting``
    stops there.
    """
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
    stopped, kept = None, None                    # why a second call was not answered, and its error
    for round_no in range(1, MAX_ROUNDS + 1):
        ctx = RunContext(db=db, run_id=run_ref, project_id=project_id, agent=ROLE)
        try:
            generation, _ = roles.run_structured(ctx, providers, contract, inputs, attempt_no=round_no,
                                                 cycle=f"extract:{paper_id}")
        except (roles.ContractViolation, ProviderError, ledger.BudgetExceeded) as error:
            if not accepted:                      # the first call, or a first call that passed nothing
                raise
            stopped = (f"not asked again: {error}" if isinstance(error, roles.ContractViolation)
                       else f"the call of round {round_no} failed: {type(error).__name__}: {error}")[:300]
            defects += [{"round": round_no, "field": name, "why": stopped, "answer": None}
                        for name in waiting_fields]
            kept = error
            break
        calls.append(generation.call_id)
        source = _source(generation.provider, generation.model)
        failed: dict[str, str] = {}
        seen: set[str] = set()
        for answer in generation.data["fields"]:
            name = answer["field"]
            if name in seen or name in accepted:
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
            + [f"  {name}: {told(failed[name])}" for name in waiting_fields]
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
    report = {"paper_id": paper_id, "protocol_id": protocol_id, "document_id": document["id"], "extractor": source,
              "rounds": len(calls), "calls": calls, "fields": len(kinds),
              "reported": sum(1 for row in recorded if row["reported"]),
              "not_reported": sum(1 for row in recorded if not row["reported"]),
              "unresolved": waiting_fields, "defects": defects, "stopped": stopped,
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
        }, Provenance("tool:extraction-check", _report_source(paper_id, source, protocol_id, document["id"]), run_ref=run_ref))
        report["report_uri"] = stored.relative_to(Path(home)).as_posix()
    report["recorded"] = recorded
    if kept is not None and _ends_the_run(kept):
        raise kept
    return report


def _ends_the_run(error: Exception) -> bool:
    """Whether an error of a call ends a run over many papers: a usage limit, or a call limit that
    holds every call that would follow (``callguard``). Read by ``extract_paper`` and ``extract_waiting``."""
    return isinstance(error, QuotaExceeded) or (
        isinstance(error, callguard.CallLimitReached) and error.holds_the_run)


def waiting(db: Database, project_id: str, protocol_id: str, extractor: str) -> list[str]:
    """Papers on the owner's inclusion list (`literature.inclusion`: with two screening stages, those he
    included on the full text), with a text stored, that this extractor has not answered about.

    ``extractor`` carries the contract's version: after a rewording, every paper waits again.
    """
    included = literature.inclusion(db, project_id=project_id, protocol_id=protocol_id)["included"]
    done = {row["paper_id"] for row in db.query(
        "SELECT DISTINCT paper_id FROM extraction WHERE project_id = ? AND protocol_id = ? "
        "AND actor = ? AND source = ?", (project_id, protocol_id, ROLE, extractor))}
    # A paper this extractor was asked about and gave no usable answer for has a report and no
    # row: it does not wait either. Asked again, the same two calls on the same text would be
    # spent at every run; its fields are left for the owner (`literature field`). The report is
    # of one text: once a newer text of the paper is read, the paper waits again.
    for paper_id in included:
        newest = None if paper_id in done else db.one(
            "SELECT id FROM document WHERE project_id = ? AND paper_id = ? ORDER BY created_at DESC, id DESC",
            (project_id, paper_id))
        if newest and db.one(
                "SELECT 1 AS found FROM artifact WHERE project_id = ? AND kind = 'report' AND source = ?",
                (project_id, _report_source(paper_id, extractor, protocol_id, newest["id"]))):
            done.add(paper_id)
    return [paper_id for paper_id in included if paper_id not in done and db.one(
        "SELECT 1 AS found FROM document WHERE project_id = ? AND paper_id = ?", (project_id, paper_id))]


def _report_source(paper_id: str, extractor: str, protocol_id: str, document_id: str) -> str:
    """The source of the report of one extraction: the paper, who extracted, for which review, and
    which text of the paper was read."""
    return f"extraction:{paper_id}@{extractor}#{protocol_id}/{document_id}"


def extract_waiting(
    db: Database, project_id: str, protocol_id: str, *, providers: list[StructuredProvider],
    run_ref: str, home: str | Path | None = None, limit: int | None = None,
) -> list[dict]:
    """One extraction for each waiting paper. A usage limit ends the run at once.

    So does a call limit that holds the run or the day (``callguard``); the lock on one call
    that keeps failing holds that paper only.
    """
    out = []
    for paper_id in waiting(db, project_id, protocol_id, label(providers[0]))[:limit]:
        try:
            out.append(extract_paper(db, project_id, protocol_id, paper_id, providers=providers,
                                     run_ref=run_ref, home=home))
        except (QuotaExceeded, callguard.CallLimitReached) as error:
            if not _ends_the_run(error):
                out.append({"paper_id": paper_id, "error": f"{type(error).__name__}: {error}"[:300]})
                continue
            what = "usage limit reached" if isinstance(error, QuotaExceeded) else "a call limit was reached"
            out.append({"paper_id": paper_id, "error": f"{what}, stopped here: {error}"[:300], "stopped": True})
            break
        except (literature.LiteratureError, RuntimeError, ValueError) as error:
            out.append({"paper_id": paper_id, "error": f"{type(error).__name__}: {error}"[:300]})
    return out


def owner_answer(
    db: Database, project_id: str, protocol_id: str, paper_id: str, field: str, *, prov: Provenance,
    value: object = None, passage: int | None = None, quote: str | None = None,
) -> str:
    """The owner's own answer for one field: a value with the words it is read from, or not reported.

    It stands over every extractor's answer for that field (``literature.extraction_status``).
    ``passage`` is a number of the paper's newest text, as ``answers`` and the extractor give
    it. The checks of the words are the extractor's (``literature.extract``): the words are in
    that passage, whole, a number is written in them and every item of a list is written in them
    as whole words. The minimum quote length and the refusal of a passage with instruction-like
    text are the extractor's only: the owner reads the passage himself. Leave value, passage and quote out for "not reported". Returns the row id.
    """
    if prov.kind != "human":
        raise literature.LiteratureError("the owner's answer for a field is recorded by the owner")
    if value is None and passage is None and quote is None:
        return literature.extract(db, project_id=project_id, protocol_id=protocol_id, paper_id=paper_id,
                                  field=field, prov=prov)
    _, passages = _document(db, project_id, paper_id)
    found = next((row for row in passages if row["ordinal"] == passage), None)
    if found is None:
        raise literature.LiteratureError(f"there is no passage {passage} in the text of this paper")
    return literature.extract(db, project_id=project_id, protocol_id=protocol_id, paper_id=paper_id, field=field,
                              prov=prov, value=value, passage_id=found["id"], quote=quote)


def confirm(db: Database, project_id: str, protocol_id: str, extraction_id: str, *, prov: Provenance) -> str:
    """The owner takes an answer as his own: the same value, passage and words, checked again."""
    if prov.kind != "human":
        raise literature.LiteratureError("the owner's answer for a field is recorded by the owner")
    row = db.one("SELECT * FROM extraction WHERE id = ? AND project_id = ? AND protocol_id = ?",
                 (extraction_id, project_id, protocol_id))
    if row is None:
        raise literature.LiteratureError(f"no answer {extraction_id} in this review")
    if not row["reported"]:
        return literature.extract(db, project_id=project_id, protocol_id=protocol_id, paper_id=row["paper_id"],
                                  field=row["field"], prov=prov)
    return literature.extract(db, project_id=project_id, protocol_id=protocol_id, paper_id=row["paper_id"],
                              field=row["field"], prov=prov, value=json.loads(row["value_json"]),
                              passage_id=row["passage_id"], quote=row["quote"])


def answers(db: Database, project_id: str, protocol_id: str, paper_id: str) -> list[dict]:
    """Every answer recorded for a paper, newest last: field, value, words, page, by whom."""
    return db.query(
        "SELECT e.id, e.field, e.reported, e.value_json, e.quote, e.actor, e.source, e.created_at, "
        "ps.ordinal AS passage, ps.page FROM extraction e LEFT JOIN passage ps ON ps.id = e.passage_id "
        "WHERE e.project_id = ? AND e.protocol_id = ? AND e.paper_id = ? ORDER BY e.id",
        (project_id, protocol_id, paper_id))
