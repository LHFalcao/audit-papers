"""Statements about what the included papers report, and a second reading of each citation.

Two roles, each a call with no tools:

**The synthesizer** is given the review question and passages of the included papers:
only passages a recorded extraction already points to (the owner's answer for a field when
he gave one, else the extractors'), grouped under a short key per paper: the manuscript
writer's key, the first author's family name in ASCII letters and the year (``cite_keys``).
All of it goes in one call; evidence over the role's budget is refused before the call. It
writes one-sentence statements about what named papers report, each with the passages and
the words behind it. Code then checks every statement:

- every reference is a passage it was shown, and the quote is in that passage character
  for character, as whole words and numbers (``literature.cite`` refuses anything else);
- every paper the statement names is quoted, from exactly one passage, and the statement
  names no paper it was not shown: a word shaped like a key (a name and a year) must be a
  key it was given, and no paper is named as "et al." (a paper named in other words, "the
  study by Wang", is not caught by code: the owner reads the statement). One passage per
  paper keeps a statement small enough for that passage alone to carry it (first real runs,
  2026-12-07: asked in words only, the synthesizer still spread a statement over two
  passages of one paper, and the second reader then failed each for showing only half);
- every number in the statement is written in one of its quotes: the model does no
  arithmetic here either;
- a passage that carries instruction-like text is not quoted from.

A statement that fails any of these is not recorded. The synthesizer is asked once more
about the ones that failed, told which passages of the evidence each cited and which check
it failed (not its words, nor a reference it made up, which would come back as trusted
context), and what it then writes is checked the same way. One that passes becomes a claim
(a proposal) with its citation links, and the first three checks of each citation are
recorded by code: the reference exists, the version is the one read, the passage was
located. The fourth, whether the passage supports the statement, is not code's to make.
A statement keeps the keys it was written with: the second reader and the owner are shown
those, whatever the owner includes or excludes later and under the key rule of its day
(``keys_of``, ``KEY_RULE``).

**The challenger** is the second reader of that fourth check. It is given one statement,
one passage, whole, with the quoted words, and the key of the paper the passage comes
from; not the relation the synthesizer claimed. It judges what the statement attributes
to that paper and nothing else (first real run, 2026-12-07: without the key it failed a
passage for not showing what the statement said about another paper). Its verdict is
recorded as a model's judgment: a proposal. Only the owner's judgment makes a citation
usable (``literature.citation_status``). A reading passes level 4 only when its verdict equals
the relation claimed for the citation; ``supports_part``, ``does_not_support`` and ``unclear``
fail it, as does the opposite relation.

**Strength** is counted, never judged: how many works a statement is tied to on each
side (paper rows that read the same text or carry the same arXiv identifier are one work),
and how many of those ties the owner has confirmed. So is each second reader's
**agreement** with the owner on level 4 (``reader_agreement``), the count ADR-014 (11) starts
sampling on: at least 95% of 100 or more citations. Tested with stand-in readers; no real
reader has been measured.
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

from . import callguard, invalidation, ledger, literature, roles, store
from .data.fetch import store_bronze
from .db import Database
from .hashing import canonical_json
from .provenance import Provenance
from .providers.base import ProviderError, RunContext, StructuredProvider
from .security.prompts import scan_injection

SYNTHESIZER = "agent:synthesizer"
CHALLENGER = "agent:challenger"
CHECKER = "tool:synthesis-check"
JUDGE = "tool:challenge"
MAX_ROUNDS = 2
# The second attempt is told which statements failed by the passages they cited and the check
# each failed, never by their words: text a model wrote would come back outside the
# UNTRUSTED-DATA block (``earlier_defects`` is trusted context). Only references of the
# evidence are named (one the model made up is its word, however the schema shapes it), and
# every reason is written by code: its only model-written part is the digits of a number.
_AGAIN = ("Statements of your first answer failed a check and were not recorded. Each is listed "
          "by the passages it cited, with the check it failed. Write statements on these passages "
          "again so that they pass, or leave one out if the evidence does not carry it. Write no "
          "statement on other passages: the statements of your first answer that passed are recorded.")
# How a statement names a paper: ``literature.paper_key`` under a numbered rule, the same
# function the manuscript's writer names a paper with, and a letter when two papers share a
# key: none for the first paper of a key, then b to z (under rule 1 a 27th paper would get
# "{"; from rule 2 on the letters go on past z as ba, bb). The rule is
# written with each statement, at the end of its source (``...@<contract>k2``), and its keys
# are read back under it: a new rule never renames the paper an earlier statement names.
KEY_RULE = literature.KEY_RULE
_RULE_MARK = re.compile(r"@[0-9a-f]{12}k(\d+)$")
# The source of a statement says which review it is of, who wrote it and under which key rule:
# ``synthesis:<protocol>:<provider>/<model>@<contract>k<rule>``. It is written by ``source_of`` and
# read back by ``review_in`` and ``rule_in``; no other place knows its shape. (The report of a
# synthesis has another source, ``synthesis:<protocol>``, which these do not read.)
SOURCE_PREFIX = "synthesis:"


def source_of(protocol_id: str, provider: str, model: str, contract_sha: str) -> str:
    """The source of a statement the synthesizer writes now, under the key rule in force."""
    return f"{SOURCE_PREFIX}{protocol_id}:{provider}/{model}@{contract_sha[:12]}k{KEY_RULE}"


def review_in(source: str | None) -> str | None:
    """The review (its recorded protocol version) a statement's source names; None for any other source."""
    if not source or not source.startswith(SOURCE_PREFIX):
        return None
    return source.split(":")[1]


def rule_in(source: str | None) -> int:
    """The key rule a statement's source names at its end; the first rule when it names none."""
    found = _RULE_MARK.search(source or "")
    return int(found.group(1)) if found else 1


def _sources_of(protocol_id: str) -> str:
    """The LIKE pattern of the sources of the statements of one review."""
    return f"{SOURCE_PREFIX}{protocol_id}:%"
# A word that reads as the key of a paper: a name, a year and up to two letters (Wang2024,
# Zeng2023b). One the synthesizer was not given names a paper that is not in the evidence: a
# paper remembered, not shown (AGENTS.md rule 12). So does "Wu et al.". The words are not sent
# back to the model: the reason is written by code.
_KEY_SHAPED = re.compile(r"(?<!\w)[^\W\d_]+(?:19|20)\d{2}[^\W\d_]{0,2}(?!\w)")
_ET_AL = re.compile(r"\bet\.?\s+al\b", re.IGNORECASE)


def keys_not_given(text: str, keys) -> list[str]:
    """The words of `text` shaped like a paper's key that are not among `keys`, in the order they appear.

    A word counts when it starts with a capital letter, as every key does. `keys` is only asked
    whether it holds a word, so a set or a dict of keys both serve.
    """
    return [word for word in _KEY_SHAPED.findall(text) if word[0].isupper() and word not in keys]


def names_et_al(text: str) -> bool:
    """Whether `text` names a paper the way prose does, as "et al.", instead of by a key."""
    return _ET_AL.search(text) is not None


def _letter(count: int, rule: int) -> str:
    """The suffix of the paper that comes ``count``-th to one base: none, b to z, then ba, bb ..."""
    if count == 0:
        return ""
    if rule == 1 or count < 26:
        return chr(ord("a") + count)
    return chr(ord("a") + count // 26) + chr(ord("a") + count % 26)


def cite_keys(papers: list[dict], *, rule: int = KEY_RULE) -> dict[str, str]:
    """``{paper id: key}``: first author's family name and the year, made unique by a letter.

    The key is how a statement names a paper. It is made by code from the registry record,
    in the order of the papers' ids, so the same papers get the same keys in every call. Under
    the current rule the name is the manuscript writer's (the family name folded to ASCII
    letters, "Núñez-Müller" gives NunezMuller), so a key is one the answer's schema accepts,
    unless the family name runs past about 36 letters (a key and its letter must fit in 40
    characters; such a paper cannot be cited). The letters depend on which papers are given: when the owner
    includes or excludes a paper of the same name and year, a paper's key can change. A
    statement keeps the keys it was shown, under the rule it was written with (``keys_of``).
    """
    keys: dict[str, str] = {}
    used: dict[str, int] = {}
    for paper in sorted(papers, key=lambda row: row["id"]):
        base = literature.paper_key(paper, rule)
        count = used.get(base, 0)
        used[base] = count + 1
        keys[paper["id"]] = base + _letter(count, rule)
    return keys


def _included(db: Database, project_id: str, protocol_id: str, *, before: str | None = None,
              rule: int = KEY_RULE) -> list[dict]:
    """The papers on the owner's inclusion list (`literature.inclusion`: the last screening stage the
    protocol names); with ``before``, those on it when that row was written. Under the key rules
    1 and 2 the papers were those he had included by title and abstract: a statement written
    then is read back over that list, so its keys stay the ones it was shown."""
    if rule < 3:
        wanted = [row["paper_id"] for row in literature.screening_status(
            db, project_id=project_id, protocol_id=protocol_id, stage="title_abstract", before=before)
            if row["verdict"] == "include"]
    else:
        wanted = literature.inclusion(db, project_id=project_id, protocol_id=protocol_id, before=before)["included"]
    return [db.one("SELECT id, authors_json, year, title FROM paper WHERE id = ? AND project_id = ?",
                   (paper_id, project_id)) for paper_id in wanted]


def keys_of(db: Database, project_id: str, protocol_id: str, claim_id: str) -> dict[str, str]:
    """The keys the synthesizer was shown when it wrote this statement: ``{paper id: key}``.

    Read again from the screening decisions written before the statement (rows are never
    changed and ids sort in the order rows were written), so a paper included or excluded
    later does not rename the paper the statement's words name, and under the key rule named
    at the end of the statement's source (none: the first rule). ``synthesize`` records a
    statement only while the keys are still the ones it showed.
    """
    row = db.one("SELECT source FROM claim WHERE id = ? AND project_id = ?", (claim_id, project_id))
    rule = rule_in(row["source"] if row else None)
    return cite_keys(_included(db, project_id, protocol_id, before=claim_id, rule=rule), rule=rule)


def evidence(db: Database, project_id: str, protocol_id: str) -> tuple[str, dict]:
    """The evidence text for the synthesizer, and ``{reference: passage row}``.

    The passages are those a reported extraction of an included paper points to, among the
    answers that stand: the owner's for a field he answered, else the extractors'
    (``literature.extraction_status``). Words already located in the paper, not the whole text.
    """
    papers = _included(db, project_id, protocol_id)
    keys = cite_keys(papers)
    shown: dict[str, dict] = {}
    blocks = []
    for paper in papers:
        status = literature.extraction_status(db, project_id=project_id, protocol_id=protocol_id,
                                              paper_id=paper["id"])
        wanted = {row["passage_id"] for entry in status.values() for row in entry["standing"] if row["reported"]}
        rows = sorted((db.one("SELECT id, document_id, ordinal, page, text FROM passage WHERE id = ?", (passage_id,))
                       for passage_id in wanted), key=lambda row: (row["ordinal"], row["id"]))
        if not rows:
            continue
        documents = {row["document_id"] for row in rows}
        if len(documents) > 1:
            # A paper read twice has two texts, and a passage number means another passage in each:
            # the evidence is taken from the newest text an answer points to, so that a reference
            # names one passage. The answers that point to an older text are left out.
            newest = db.one(
                f"SELECT id FROM document WHERE id IN ({', '.join('?' * len(documents))}) "  # nosec B608
                "ORDER BY created_at DESC, id DESC LIMIT 1", tuple(sorted(documents)))["id"]
            rows = [row for row in rows if row["document_id"] == newest]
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
        if passage is None:              # the reference is the model's own word: not repeated here
            return "it cites a reference that is not a passage of the evidence"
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
    if keys_not_given(text, keys):
        return ("the statement names a paper by a key that is not in the evidence (a name and a year): "
                "name only papers of the evidence, by the keys given")
    if names_et_al(text):
        return "the statement names a paper as 'et al.': name a paper by its key, and only a paper of the evidence"
    named = {key for key in keys if re.search(r"(?<![\w])" + re.escape(key) + r"(?![\w])", text)}
    if not named:
        return "the statement names no paper of the evidence by its key"
    unquoted = sorted(named - quoted_keys)
    if unquoted:
        return f"the statement names {', '.join(unquoted)} and quotes nothing from it"
    bare = text
    for key in keys:
        bare = bare.replace(key, " ")
    for literal in literature.numbers_written(bare):
        value = literature.number_value(literal)
        if value is None:                # a date, a leading 0 or a comma that is not a thousands comma
            return (f"the number {literal} is written in a form that has no value (a date, a leading 0, or a "
                    f"comma that is not a thousands comma): write a number as a plain number, and no date")
        if literal.lstrip("-").isdigit():
            value = int(value)          # a whole number up to twenty may be written in the quote as a word
        if not any(literature._number_in(value, quote) for quote in quotes):
            return f"the number {literal} is not written in any quote of the statement"
    return None


def _cited(refs: list[str], shown: dict) -> str:
    """The references of a failed statement as the second attempt is told them: only shown ones."""
    return ", ".join(dict.fromkeys(ref if ref in shown else "a reference that is not in the evidence"
                                   for ref in refs))


def synthesize(
    db: Database, project_id: str, protocol_id: str, *, providers: list[StructuredProvider],
    run_ref: str, home: str | Path | None = None,
) -> dict:
    """Ask the synthesizer for statements, check each, record what passes with its citations.

    All the evidence goes in one call. Evidence over the synthesizer's budget is refused before
    any call (the synthesis is not split by groups of papers yet); a second attempt over it is
    not made, and the report says so under ``stopped``.

    The other ways a run ends early: an error of the first call is raised; an error of the second
    call ends the run with the statements of the first recorded and ``stopped`` in the report; a
    change of the included papers, which renames the keys the synthesizer was shown, raises if no
    statement was recorded yet and otherwise ends the run the same way.
    """
    _, body = literature._review_protocol(db, project_id, protocol_id)
    text, shown = evidence(db, project_id, protocol_id)
    if not shown:
        raise literature.LiteratureError(
            "no evidence yet: a statement is built from passages a recorded extraction points to")
    contract = roles.load("synthesizer")
    question = (f"Review question: {' '.join(body['question'].split())}\n"
                f"Kind of review: {body.get('review_kind') or 'not stated'}")
    inputs = {"question": question, "evidence": text}
    shown_keys = {row["paper_id"]: row["key"] for row in shown.values()}
    recorded, refused, calls, source, stopped = [], [], [], None, None
    for round_no in range(1, MAX_ROUNDS + 1):
        ctx = RunContext(db=db, run_id=run_ref, project_id=project_id, agent=SYNTHESIZER)
        try:
            generation, _ = roles.run_structured(ctx, providers, contract, inputs, attempt_no=round_no,
                                                 cycle=f"synthesis:{protocol_id}")
        except roles.ContractViolation as error:      # raised before the call: nothing was asked or spent
            if round_no == 1:
                raise literature.LiteratureError(
                    f"the synthesizer cannot be given this evidence in one call ({len(shown)} passages of "
                    f"{len(set(shown_keys.values()))} papers), and the synthesis is not split by groups of "
                    f"papers yet: {error}") from error
            stopped = f"not asked again: {error}"
            break
        except (ProviderError, ledger.BudgetExceeded) as error:
            if round_no == 1:
                raise
            # The statements of the earlier call are recorded: the report is written and the run
            # says it stopped, so that what stands as the newest synthesis is not left unexplained.
            stopped = f"the call of round {round_no} failed: {type(error).__name__}: {error}"[:300]
            break
        calls.append(generation.call_id)
        source = source_of(protocol_id, generation.provider, generation.model, contract.sha256)
        failed = []
        for statement in generation.data["statements"]:
            why = check_statement(statement, shown)
            if why:
                failed.append({"round": round_no, "text": statement["text"], "why": why,
                               "refs": [item["ref"] for item in statement["evidence"]]})
                continue
            if any(row["text"] == statement["text"].strip() for row in recorded):
                continue                                  # the same sentence twice is one statement
            with db.tx():
                # The keys are read again in the transaction of the insert, so that a statement is
                # recorded only while the keys are still the ones the synthesizer was shown.
                now = cite_keys(_included(db, project_id, protocol_id))
                changed = any(now.get(paper_id) != key for paper_id, key in shown_keys.items())
                if not changed:
                    claim_id = store.insert(db, "claim", {"project_id": project_id, "experiment_id": None,
                                                          "text": statement["text"].strip()},
                                            Provenance(SYNTHESIZER, source, run_ref=run_ref))
                    links = [literature.cite(
                        db, project_id=project_id, claim_id=claim_id, passage_id=shown[item["ref"]]["id"],
                        quote=item["quote"], relation=item["relation"],
                        prov=Provenance(CHECKER, f"claim:{claim_id}", run_ref=run_ref))
                        for item in statement["evidence"]]
            if changed:
                if not recorded:
                    raise literature.LiteratureError(
                        "the papers included in the review changed while the synthesizer was writing, "
                        "and with them the keys it was shown: run the synthesis again")
                # What was recorded stands as the newest synthesis: the report says the run stopped.
                stopped = ("the papers included in the review changed while the synthesizer was writing: "
                           "run the synthesis again")
                break
            recorded.append({"claim_id": claim_id, "text": statement["text"].strip(), "citations": links,
                             "round": round_no})
        refused += failed
        if stopped or not failed:
            break
        inputs = dict(inputs, earlier_defects="\n".join(
            [_AGAIN, *(f"  - a statement citing {_cited(row['refs'], shown)} failed: {row['why']}" for row in failed)]))
    still = [row for row in refused if row["round"] == len(calls)]   # failed in the last call made
    report = {"protocol_id": protocol_id, "synthesizer": source, "calls": calls, "rounds": len(calls),
              "refused_at_the_end": still, "stopped": stopped,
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


def statements(db: Database, project_id: str, protocol_id: str, *, every_run: bool = False) -> list[dict]:
    """The statements of the latest synthesis of a review, oldest first.

    Asking the synthesizer again writes new statements; the earlier ones stay in the record
    and are left out here unless ``every_run`` is set.
    """
    rows = db.query("SELECT id, text, source, run_ref, created_at FROM claim WHERE project_id = ? "
                    "AND actor = ? AND source LIKE ? ORDER BY id",
                    (project_id, SYNTHESIZER, _sources_of(protocol_id)))
    if every_run or not rows:
        return rows
    return [row for row in rows if row["run_ref"] == rows[-1]["run_ref"]]


# --- the second reading ----------------------------------------------------

def fourth_check(db: Database, claim_passage_id: str) -> dict | None:
    """The judgment that stands on whether a passage supports its statement, and whose it is.

    The owner's latest judgment when there is one, whatever a second reader said after it;
    otherwise the latest reading of a second reader (``literature.fourth_level``).
    """
    row = literature.fourth_level(db.query(
        "SELECT outcome, method, details_json FROM citation_check WHERE claim_passage_id = ? "
        "AND level = 4 ORDER BY id", (claim_passage_id,)))   # ids sort in the order rows were written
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
    run_ref: str, limit: int | None = None, stop_at_failure: bool = False,
) -> list[dict]:
    """A second reader's judgment for each citation it has not judged. A usage limit ends the run,
    and so does a call limit that holds the run or the day (``callguard``).

    ``stop_at_failure``: the first call that gives no judgment ends the run, whatever the error
    (a provider whose usage limit has words this code does not know; see ``screening.screen_waiting``).

    The judgment is recorded as the fourth check with the method ``model-judgment``: when it
    passes it shows as "proposed", never as verified.
    """
    contract = roles.load("challenger")
    challenger = f"challenger:{providers[0].name}/{providers[0].model}@{contract.sha256[:12]}"
    out = []
    for claim in statements(db, project_id, protocol_id):
        keys = keys_of(db, project_id, protocol_id, claim["id"])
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
            except (RuntimeError, ValueError) as error:
                stop, said = callguard.after_failure(error, gave_no="judgment", stop_at_failure=stop_at_failure)
                out.append({"claim_passage_id": link["id"], "error": said} | ({"stopped": True} if stop else {}))
                if stop:
                    return out
                continue
            verdict = generation.data["verdict"]
            # Only the claimed relation passes level 4: supports_part, does_not_support and unclear
            # fail it, as does the opposite relation. It stays a proposal; the owner's judgment counts.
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


# --- the owner's judgment and what he has left -----------------------------

def judge(db: Database, project_id: str, claim_passage_id: str, *, supports: bool, prov: Provenance,
          note: str | None = None, review_seconds: float | None = None,
          marked: list[tuple[str, str]] | None = None) -> str:
    """The owner's own judgment of one citation: the fourth check, the one that counts.

    When he refuses a citation, what a manuscript wrote on it no longer holds: the statements
    that cite it go stale, with the builds made from them, and the approvals of those builds are
    cancelled (``refusal_reach`` says which, before anything is written). That is all it reaches:
    narrower than a corrected metric, which reaches every dependent. A bundle or a diff exported
    from such a build is not marked; the build it names is. Stale is for good: a later judgment
    that the citation does support brings nothing back, the statement is written again.
    The grade of the statement the citation belongs to falls in the same act when it holds one
    (``review_conclusions.regrade``): what a manuscript wrote on that grade goes stale too, and
    the grade rises again only when he runs `literature conclude`.
    ``marked``, a list of the caller, receives ``(kind, id)`` of what this call marked stale.
    """
    if prov.kind != "human":
        raise literature.LiteratureError("whether a passage supports a statement is judged by a human")
    details = {key: value for key, value in (("note", note), ("review_seconds", review_seconds))
               if value is not None}
    with db.tx():
        row_id = literature.check(db, project_id=project_id, claim_passage_id=claim_passage_id, level=4,
                                  outcome="pass" if supports else "fail", method="human-judgment", prov=prov,
                                  details=details)
        if not supports:
            went = invalidation.propagate(
                db, project_id, "claim_passage", claim_passage_id,
                f"the owner judged that the citation {claim_passage_id} does not support its statement", prov,
                only=invalidation.MANUSCRIPT_TEXT)  # a refused citation reaches the text written on it
            from . import review_conclusions  # review_conclusions imports this module
            link = db.one("SELECT claim_id FROM claim_passage WHERE id = ?", (claim_passage_id,))
            went += review_conclusions.regrade(db, project_id, link["claim_id"], prov,
                                               cause=f"after the owner refused the citation {claim_passage_id}")
            if marked is not None:
                marked.extend(went)
    return row_id


def refusal_reach(db: Database, project_id: str, claim_passage_id: str) -> list[tuple[str, str]]:
    """What goes stale if the owner refuses this citation now: ``(kind, id)`` of the statements of
    a manuscript that cite it, of those bound to its statement when that statement holds a grade
    (the grade falls), and of the builds made from either; those not stale already. Reads only."""
    from . import review_conclusions  # review_conclusions imports this module
    found = invalidation.reach(db, project_id, "claim_passage", claim_passage_id, only=invalidation.MANUSCRIPT_TEXT)
    return found + [key for key in review_conclusions.refusal_reach(db, project_id, claim_passage_id)
                    if key not in found]


def next_for_owner(db: Database, project_id: str, protocol_id: str) -> dict | None:
    """The next citation the owner has not judged, without the second reader's verdict.

    Shown: the statement, the key of the paper (the one the statement was written with), the
    words quoted, the whole sentence they sit in, what the quote leaves out of it, and the
    whole passage.
    """
    left = []
    for claim in statements(db, project_id, protocol_id):
        for link in literature.citation_status(db, project_id=project_id, claim_id=claim["id"]):
            found = fourth_check(db, link["claim_passage_id"])
            if not found or found["by"] != "owner":
                left.append((claim, link))
    if not left:
        return None
    claim, link = left[0]
    keys = keys_of(db, project_id, protocol_id, claim["id"])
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


def sampling_may_start(same: int, decided: int) -> bool:
    """ADR-014 (11): a reader that agrees with the owner on at least 95% of 100 or more citations."""
    return decided >= 100 and same * 100 >= 95 * decided


def reader_agreement(db: Database, project_id: str, protocol_id: str) -> dict[str, dict]:
    """How far each second reader agrees with the owner on level 4: ``{reader label: counts}``.

    A reader is its label (provider, model and contract version), so a reworded contract is
    another reader. Over the citations of every run of this review: ``read`` the citations it
    judged, ``decided`` those the owner has judged too, ``same`` those where its verdict and
    the owner's standing judgment (his latest) agree. ``let_through`` lists the citations it
    passed and the owner refused, the error that matters once the owner samples;
    ``held_back`` the reverse. ``timed`` counts the owner's judgments among ``decided`` that
    were made on the blind path (``literature next``, then ``judge``), ``timed_same`` those of
    them where the two agree; the others may have been made after reading the reader's
    verdict. ``sampling_may_start`` counts every decided citation: whether only the blind ones
    should count is the owner's to decide. Read only: nothing is recorded and nothing is
    judged here.
    """
    found: dict[str, dict] = {}
    for claim in statements(db, project_id, protocol_id, every_run=True):
        for link in db.query("SELECT id FROM claim_passage WHERE claim_id = ? ORDER BY id", (claim["id"],)):
            rows = db.query("SELECT outcome, method, details_json FROM citation_check WHERE claim_passage_id = ? "
                            "AND level = 4 ORDER BY id", (link["id"],))   # ids sort in the order rows were written
            owner = [row for row in rows if row["method"] == "human-judgment"]
            latest: dict[str, str] = {}
            for row in rows:
                if row["method"] == "model-judgment":
                    latest[json.loads(row["details_json"]).get("challenger") or "unlabelled"] = row["outcome"]
            for label, outcome in latest.items():
                counts = found.setdefault(label, {"read": 0, "decided": 0, "same": 0, "timed": 0, "timed_same": 0,
                                                  "let_through": [], "held_back": []})
                counts["read"] += 1
                if not owner:
                    continue
                same = outcome == owner[-1]["outcome"]
                timed = json.loads(owner[-1]["details_json"]).get("review_seconds") is not None
                counts["decided"] += 1
                counts["same"] += int(same)
                counts["timed"] += int(timed)
                counts["timed_same"] += int(same and timed)
                if not same:
                    counts["let_through" if outcome == "pass" else "held_back"].append(link["id"])
    for counts in found.values():
        counts["sampling_may_start"] = sampling_may_start(counts["same"], counts["decided"])
    return found


# --- how strong a statement is ---------------------------------------------

def work_marks(db: Database, paper_id: str, document_ids: list[str] | None = None) -> set[str]:
    """What makes two paper rows one work (the rule of ``_works``): the arXiv identifier
    without its version, on the paper's record or as the version of a document read, and the
    hash of a document's text. ``document_ids`` limits the documents read (``_works`` reads
    the document of each cited passage); without it, every document of the paper is read.
    """
    paper = db.one("SELECT arxiv_id FROM paper WHERE id = ?", (paper_id,))
    values = [paper["arxiv_id"]] if paper and paper["arxiv_id"] else []
    marks: set[str] = set()
    for document in db.query("SELECT id, version, text_sha256 FROM document WHERE paper_id = ? ORDER BY id",
                             (paper_id,)):
        if document_ids is not None and document["id"] not in document_ids:
            continue
        marks.add(f"text:{document['text_sha256']}")
        if (document["version"] or "").startswith("arxiv:"):
            values.append(document["version"][len("arxiv:"):])
    for value in values:
        try:
            marks.add(f"arxiv:{literature.normalize_arxiv_id(value)[0]}")
        except literature.LiteratureError:
            continue
    return marks


def same_work(db: Database, paper_a: str, paper_b: str) -> bool:
    """Whether two paper rows share a mark of ``work_marks``, over every document of each.

    The command line reads it (`literature add` and `literature resolve` say when a paper of
    the same title is the same work), so that its note and the strength count keep one rule.
    """
    return bool(work_marks(db, paper_a) & work_marks(db, paper_b))


def _works(db: Database, status: list[dict]) -> dict[str, str]:
    """``{paper id: the paper standing for its work}`` for the papers a statement cites.

    Two paper rows are one work when the cited passages come from the same text, or when they
    carry the same arXiv identifier (on the paper's record or as the version of the document
    read): ``work_marks`` of the cited passage's document. A preprint found by a search under
    its journal DOI and added again under its arXiv id keys as two papers
    (``literature.dedup_key``) but is one source. Rows that share nothing else stay apart: a
    published version and its preprint without a common identifier still count twice.
    """
    parent: dict[str, str] = {}

    def root(paper_id: str) -> str:
        while parent[paper_id] != paper_id:
            paper_id = parent[paper_id]
        return paper_id

    seen: dict[str, str] = {}                     # an identifier -> the first paper that carried it
    for row in status:
        paper_id = row["paper_id"]
        parent.setdefault(paper_id, paper_id)
        found = db.one("SELECT d.id, d.paper_id FROM passage ps JOIN document d ON d.id = ps.document_id "
                       "WHERE ps.id = ?", (row["passage_id"],))
        for mark in sorted(work_marks(db, found["paper_id"], [found["id"]])):
            if mark in seen:
                first, other = sorted((root(seen[mark]), root(paper_id)))
                parent[other] = first
            else:
                seen[mark] = paper_id
    return {paper_id: root(paper_id) for paper_id in parent}


def strength(db: Database, project_id: str, claim_id: str) -> dict:
    """How much a statement rests on, by counting. No model and no judgment enters this.

    ``label``: ``contested`` when works are cited on both sides, ``several sources`` for two
    or more supporting works, ``single source`` for one, ``unsupported`` for none.
    ``papers_supporting`` and ``papers_contradicting`` count works, not paper rows: one
    preprint registered twice is one source (``_works``). ``verified`` counts the citations
    whose four checks passed, the fourth by the owner; the gates add ``usable``, which is
    that and the paper being on the inclusion list.
    """
    status = literature.citation_status(db, project_id=project_id, claim_id=claim_id)
    works = _works(db, status)
    supporting = {works[row["paper_id"]] for row in status if row["relation"] == "supports"}
    contradicting = {works[row["paper_id"]] for row in status if row["relation"] == "contradicts"}
    label = ("contested" if supporting and contradicting else "several sources" if len(supporting) > 1
             else "single source" if supporting else "unsupported")
    judged = [fourth_check(db, row["claim_passage_id"]) for row in status]
    return {"label": label, "papers_supporting": len(supporting), "papers_contradicting": len(contradicting),
            "citations": len(status), "verified": sum(1 for row in status if row["verified"]),
            "refused_by_owner": sum(1 for found in judged
                                    if found and found["by"] == "owner" and found["outcome"] == "fail"),
            "second_reader_disagrees": sum(1 for found in judged
                                           if found and found["by"] != "owner" and found["outcome"] == "fail"),
            "waiting_for_owner": sum(1 for found in judged if not found or found["by"] != "owner")}
