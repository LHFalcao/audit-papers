"""Literature layer: sources, screening, extraction and citations.

The rule enforced here is the counterpart of "the model does no arithmetic":
**the model does not cite from memory**.

- A paper exists in the database only because a registry returned it or a human
  typed it in. An agent cannot create one.
- A search is recorded with its query, its date and the hash of what came back,
  and only if a signed review protocol planned it.
- A screening decision or an extracted value written by an agent is a proposal.
- A value read from a paper, and a claim about a paper, carry the passage and
  the exact words. The words are compared with the stored text character for
  character, here and again by a database trigger.
- A citation may be used only after four checks: the reference exists, it is
  the right version, the passage was located, the passage supports the claim.
  The last one counts only when a human made it.

This module holds the data model's write path and the deterministic checks.
It does not download or read PDFs and it never calls a model. Searching is done
by a registry client (``auditpapers.registries``) handed to ``run_search``.
"""

from __future__ import annotations

import json
import re
import tempfile
import unicodedata
from pathlib import Path

from . import store
from .contracts import validate
from .data.fetch import store_bronze
from .db import Database
from .hashing import canonical_json, sha256_bytes, sha256_json
from .ids import utcnow
from .protocol import Protocol
from .provenance import Provenance, check_read

REGISTRIES = ("crossref", "openalex", "arxiv", "semantic_scholar")
STAGES = ("title_abstract", "full_text")
MIN_QUOTE_CHARS = 20
CHECKER = "tool:citations"

LEVELS = {
    1: "the reference exists",
    2: "it is the right version",
    3: "the passage was located",
    4: "the passage supports the claim",
}
METHODS = {
    "registry-record": 1,
    "version-match": 2,
    "exact-substring": 3,
    "human-judgment": 4,
    "model-judgment": 4,
}


class LiteratureError(ValueError):
    """The write breaks a rule of the literature layer."""


class QuoteNotFound(LiteratureError):
    """The quoted words are not in the stored passage."""


# --- identifiers -----------------------------------------------------------

_DOI = re.compile(r"^10\.\d{4,9}/\S+$")
_DOI_PREFIXES = ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:")
_ARXIV_NEW = re.compile(r"^(\d{2})(\d{2})\.(\d{4,5})(?:v(\d+))?$")
_ARXIV_OLD = re.compile(r"^([a-z-]+(?:\.[a-z]{2})?/\d{7})(?:v(\d+))?$")
_ARXIV_PREFIXES = ("https://arxiv.org/abs/", "http://arxiv.org/abs/", "https://arxiv.org/pdf/",
                   "http://arxiv.org/pdf/", "arxiv:")
_ARXIV_DOI = "10.48550/arxiv."


def normalize_doi(value: str) -> str:
    """Bare lower-case DOI. DOIs are case-insensitive, so one spelling is kept."""
    text = value.strip()
    for prefix in _DOI_PREFIXES:
        if text.lower().startswith(prefix):
            text = text[len(prefix):].strip()
            break
    text = text.lower()
    if not _DOI.match(text):
        raise LiteratureError(f"not a DOI: {value!r}")
    return text


def normalize_arxiv_id(value: str) -> tuple[str, int | None]:
    """``(identifier without version, version or None)`` for new and old style arXiv ids."""
    text = value.strip()
    for prefix in _ARXIV_PREFIXES:
        if text.lower().startswith(prefix):
            text = text[len(prefix):].strip()
            break
    if text.lower().endswith(".pdf"):
        text = text[:-4]
    text = text.lower()
    new = _ARXIV_NEW.match(text)
    if new:
        if not 1 <= int(new.group(2)) <= 12:
            raise LiteratureError(f"not an arXiv identifier: {value!r}")
        return f"{new.group(1)}{new.group(2)}.{new.group(3)}", int(new.group(4)) if new.group(4) else None
    old = _ARXIV_OLD.match(text)
    if old:
        return old.group(1), int(old.group(2)) if old.group(2) else None
    raise LiteratureError(f"not an arXiv identifier: {value!r}")


def title_key(title: str) -> str:
    """Letters and digits of a title, lower-case: stable under punctuation and spacing."""
    folded = unicodedata.normalize("NFKD", title).casefold()
    return "".join(ch for ch in folded if ch.isalnum())


def dedup_key(record: dict) -> str:
    """One key per work: the DOI, else the arXiv identifier, else the registry id, else the title.

    The DOI that arXiv itself mints (``10.48550/arXiv.<id>``) names the preprint, so it keys
    as the arXiv identifier: a registry that reports only that DOI and one that reports only
    the arXiv id then agree.
    """
    if record.get("doi"):
        doi = normalize_doi(record["doi"])
        if not doi.startswith(_ARXIV_DOI):
            return "doi:" + doi
        if not record.get("arxiv_id"):
            return "arxiv:" + normalize_arxiv_id(doi[len(_ARXIV_DOI):])[0]
    if record.get("arxiv_id"):
        return "arxiv:" + normalize_arxiv_id(record["arxiv_id"])[0]
    if record.get("openalex_id"):
        return "openalex:" + record["openalex_id"]
    first_author = title_key(record["authors"][0]) if record.get("authors") else ""
    basis = [title_key(record["title"]), record.get("year"), first_author]
    return "title:" + sha256_json(basis)[:32]


# --- text ------------------------------------------------------------------

# Typographic variants that carry no meaning. Applied to the stored passage and to every quote,
# so a quote copied from a PDF viewer and the same words from a text extractor compare equal.
_PLAIN = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u00ad": None,
})
_PARAGRAPH = re.compile(r"(?:[^\n]|\n(?![ \t\r]*\n))+")


def matching_form(text: str) -> str:
    """The form in which text is stored and compared.

    Unicode compatibility forms are folded (ligatures, full-width characters), quotation marks
    and dashes are made plain, soft hyphens are dropped and every run of white space becomes
    one space. Words, digits and their order are untouched.
    """
    return " ".join(unicodedata.normalize("NFKC", text).translate(_PLAIN).split())


def split_passages(text: str) -> list[dict]:
    """Paragraphs of an extracted text, in order, each in matching form.

    A form feed starts a new page (the convention of ``pdftotext``); a blank line starts a new
    paragraph. Offsets point into the text as given.
    """
    paged = "\f" in text
    passages: list[dict] = []
    offset = 0
    for page, block in enumerate(text.split("\f"), start=1):
        for match in _PARAGRAPH.finditer(block):
            body = matching_form(match.group(0))
            if body:
                passages.append({
                    "ordinal": len(passages),
                    "page": page if paged else None,
                    "char_start": offset + match.start(),
                    "char_end": offset + match.end(),
                    "text": body,
                })
        offset += len(block) + 1
    return passages


def locate_quote(quote: str, passage_text: str, *, min_chars: int = MIN_QUOTE_CHARS) -> tuple[str, int]:
    """``(quote in matching form, offset in the passage)``. Raises if the words are not there.

    No fuzzy matching, no ellipsis: a paraphrase, a merged sentence or a changed digit fails.
    """
    wanted = matching_form(quote)
    if len(wanted) < min_chars:
        raise LiteratureError(f"a quote needs at least {min_chars} characters")
    offset = passage_text.find(wanted)
    if offset < 0:
        raise QuoteNotFound("the quoted words are not in the passage")
    return wanted, offset


# Words that can turn or narrow what a sentence says. If one of them sits in the part of the
# sentence a quote leaves out, the quote may not mean what the sentence means.
_NEGATION = re.compile(
    r"\b(?:not|no|never|none|neither|nor|without|cannot|fails?|failed|lacks?|lacked|\w+n't)\b",
    re.IGNORECASE)
_HEDGE = re.compile(
    r"\b(?:only|except|unless|however|but|although|though|whereas|despite|may|might|could|"
    r"sometimes|partially|partly|rarely|seldom|hardly|limited|preliminary)\b", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*\s+(?=[\"'(\[]*[A-Z])")
_ABBREVIATION = re.compile(r"(?:\b(?:e\.g|i\.e|et al|figs?|eqs?|sec|tab|vs|cf|resp|approx|no)|\b[A-Z])\.$")


def _sentence_bounds(text: str) -> list[int]:
    """Offsets at which a sentence starts, plus the end of the text."""
    bounds = [0]
    for match in _SENTENCE_END.finditer(text):
        stop = match.start() + 1                      # just after the full stop
        if not _ABBREVIATION.search(text[:stop]):
            bounds.append(match.end())
    bounds.append(len(text))
    return bounds


def quote_context(quote: str, passage_text: str) -> dict:
    """The sentence or sentences a quote sits in, and what the quote leaves out of them.

    An exact quote can still invert its source: "X outperforms the baseline" is found word for
    word inside "it is not the case that X outperforms the baseline". This does not refuse such
    a quote; it reports the negations and the hedging or exception words that sit in the same
    sentence outside the quoted part, so that whoever judges whether the passage supports the
    claim reads the whole sentence. Sentence splitting is by punctuation and is approximate.
    """
    wanted, offset = locate_quote(quote, passage_text, min_chars=1)
    end = offset + len(wanted)
    bounds = _sentence_bounds(passage_text)
    start = max(b for b in bounds if b <= offset)
    stop = min(b for b in bounds if b >= end)
    left_out = passage_text[start:offset] + " " + passage_text[end:stop]
    return {
        "sentence": passage_text[start:stop].strip(),
        "whole_sentence": not left_out.strip(" .,;:!?\"')(["),
        "negations": sorted({m.lower() for m in _NEGATION.findall(left_out)}),
        "hedges": sorted({m.lower() for m in _HEDGE.findall(left_out)}),
    }


_NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                 "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
                 "nineteen", "twenty")


def _number_in(value: float, quote: str) -> bool:
    """Is the number written in the quote, as a number and not as part of another one?

    A whole number up to twenty also counts when it is written as its English word ("five
    runs" for 5): papers write small counts that way. Seen on 2026-12-07: without this, a
    count stated in words was refused and the extractor then answered "not reported".
    """
    literal = repr(value)
    plain = re.sub(r"(?<=\d),(?=\d{3})", "", quote)
    if isinstance(value, int):
        if 0 <= value < len(_NUMBER_WORDS) and re.search(
                r"(?<![^\W\d_])" + _NUMBER_WORDS[value] + r"(?![^\W\d_])", quote, re.IGNORECASE):
            return True
        pattern = r"(?<![\d.])" + re.escape(literal) + r"(?!\d)(?!\.\d)"
    else:
        if "e" in literal or "n" in literal:  # exponent form, nan, inf: not comparable as written
            return False
        whole, fraction = literal.split(".")
        lead = "0?" if whole == "0" else re.escape(whole)
        pattern = r"(?<![\d.])" + lead + r"\." + re.escape(fraction) + r"0*(?!\d)"
        if fraction == "0":
            pattern = r"(?<![\d.])" + re.escape(whole) + r"(?:\.0+)?(?!\d)(?!\.\d)"
    return re.search(pattern, plain) is not None


# --- protocol --------------------------------------------------------------

def register_protocol(db: Database, project_id: str, protocol: Protocol, prov: Provenance) -> str:
    """Record a review protocol (``protocol.load(directory, "review_protocol")``)."""
    validate("review_protocol", protocol.body)
    existing = db.one("SELECT id FROM protocol WHERE project_id = ? AND sha256 = ?",
                      (project_id, protocol.sha256))
    if existing:
        return existing["id"]
    return store.insert(db, "protocol", {
        "project_id": project_id, "name": protocol.body["id"], "version": protocol.body["version"],
        "sha256": protocol.sha256, "signed": protocol.signed, "body_json": protocol.body,
    }, prov)


def _review_protocol(db: Database, project_id: str, protocol_id: str) -> tuple[dict, dict]:
    row = db.one("SELECT * FROM protocol WHERE id = ? AND project_id = ?", (protocol_id, project_id))
    if not row:
        raise LiteratureError(f"no protocol {protocol_id} in this project")
    body = json.loads(row["body_json"])
    if "inclusion_criteria" not in body:
        raise LiteratureError(f"protocol {protocol_id} is not a review protocol")
    return row, body


def _require(db: Database, table: str, row_id: str, project_id: str) -> dict:
    row = db.one(f"SELECT * FROM {table} WHERE id = ? AND project_id = ?", (row_id, project_id))  # nosec B608
    if not row:
        raise LiteratureError(f"no {table} {row_id} in this project")
    return row


# --- sources ---------------------------------------------------------------

def register_paper(db: Database, project_id: str, record: dict, prov: Provenance) -> str:
    """Store one bibliographic record. The same work registered twice returns the first row."""
    validate("bibliographic_record", record)
    if prov.kind == "agent":
        raise LiteratureError("a paper is registered from a registry response or by a human, never by an agent")
    if record["registry"] == "manual" and prov.kind != "human":
        raise LiteratureError("a record typed in by hand is registered by a human")
    key = dedup_key(record)
    existing = db.one("SELECT id FROM paper WHERE project_id = ? AND dedup_key = ?", (project_id, key))
    if existing:
        return existing["id"]
    arxiv_id = None
    if record.get("arxiv_id"):
        base, version = normalize_arxiv_id(record["arxiv_id"])
        arxiv_id = f"{base}v{version}" if version else base
    return store.insert(db, "paper", {
        "project_id": project_id, "dedup_key": key, "registry": record["registry"],
        "doi": normalize_doi(record["doi"]) if record.get("doi") else None,
        "arxiv_id": arxiv_id, "openalex_id": record.get("openalex_id"),
        "title": record["title"].strip(), "year": record.get("year"), "venue": record.get("venue"),
        "authors_json": list(record["authors"]), "abstract": record.get("abstract"),
        "license": record.get("license"), "open_access": record.get("open_access"),
        "record_json": record, "record_sha256": sha256_json(record),
    }, prov)


def planned_search(body: dict, registry: str, query: str) -> dict:
    """What the protocol fixes for one query: its scope, its filters and the publication window."""
    for search in body["searches"]:
        if search["registry"] == registry and search["query"] == query:
            return {"scope": search.get("scope", "all"), "filters": search.get("filters", {}),
                    "window": body["window"]}
    raise LiteratureError("this query is not in the signed protocol; amend the protocol first")


def run_search(
    db: Database, *, project_id: str, protocol: Protocol, registry: str, query: str, client,
    home: str | Path, prov: Provenance,
) -> dict:
    """Run one planned query through a registry client and record everything it returned.

    Nothing is sent before the protocol is checked. The raw response goes to the bronze layer
    under its hash, with the request URLs (which never carry a key), and the search row points
    at it. Returns what ``record_search`` returns plus the counts a report needs.
    """
    if not protocol.signed:
        raise LiteratureError("the review protocol must be signed before the first search")
    body = validate("review_protocol", protocol.body)
    planned = planned_search(body, registry, query)
    if client.name != registry:
        raise LiteratureError(f"the client queries '{client.name}', not '{registry}'")
    executed_at = utcnow()
    found = client.search(query, limit=body["limits"]["max_records_per_search"],
                          retrieved_at=executed_at, **planned)
    raw = canonical_json({"registry": registry, "query": query, "executed_at": executed_at,
                          "urls": found.urls, "pages": found.pages})
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / f"{registry}-search.json"
        staged.write_text(raw, encoding="utf-8")
        stored, digest = store_bronze(home, staged)
    out = record_search(
        db, project_id=project_id, protocol=protocol, registry=registry, query=query,
        records=found.records, prov=prov, executed_at=executed_at,
        response_uri=stored.relative_to(Path(home)).as_posix(), response_sha256=digest,
        n_returned=found.n_returned, n_matched=found.n_matched,
    )
    out.update(n_returned=found.n_returned, n_matched=found.n_matched, skipped=found.skipped,
               cost_usd=found.cost_usd, note=found.note)
    return out


def record_search(
    db: Database, *, project_id: str, protocol: Protocol, registry: str, query: str,
    records: list[dict], prov: Provenance, executed_at: str | None = None,
    response_uri: str | None = None, response_sha256: str | None = None,
    n_returned: int | None = None, n_matched: int | None = None,
) -> dict:
    """Record one search and what it returned. Returns the run id and the papers, in rank order.

    ``n_returned`` counts the works the registry sent, including any that could not be turned
    into a record; ``n_matched`` is how many it said match. ``response_sha256`` is the hash of
    the stored raw response; without one, the hash of the records is kept.

    ``protocol`` is the review protocol as it is on disk now. It must be signed and must list
    this query for this registry: a search nobody planned is a deviation, and a deviation is a
    new protocol version, not a silent extra.
    """
    if not protocol.signed:
        raise LiteratureError("the review protocol must be signed before the first search")
    body = validate("review_protocol", protocol.body)
    planned = planned_search(body, registry, query)
    limit = body["limits"]["max_records_per_search"]
    if len(records) > limit:
        raise LiteratureError(f"{len(records)} records exceed the protocol limit of {limit} per search")
    for record in records:
        if record.get("registry") != registry:
            raise LiteratureError("a record in the response names another registry")
    paper_ids: list[str] = []
    with db.tx():
        protocol_id = register_protocol(db, project_id, protocol, prov)
        run_id = store.insert(db, "search_run", {
            "project_id": project_id, "protocol_id": protocol_id, "protocol_signed": True,
            "registry": registry,
            "query": query, "filters_json": canonical_json(planned),
            "executed_at": executed_at or utcnow(),
            "n_hits": len(records) if n_returned is None else n_returned, "n_matched": n_matched,
            "response_sha256": response_sha256 or sha256_json(records), "response_uri": response_uri,
        }, prov)
        for record in records:
            paper_id = register_paper(db, project_id, record, prov)
            if paper_id in paper_ids:
                continue
            paper_ids.append(paper_id)
            store.insert(db, "search_hit", {
                "project_id": project_id, "search_run_id": run_id, "paper_id": paper_id,
                "hit_rank": len(paper_ids),
            }, prov)
    return {"search_run_id": run_id, "protocol_id": protocol_id, "paper_ids": paper_ids}


_FILE_VERSION = re.compile(r"^file:[0-9a-f]{64}$")


def version_ref(version: str) -> tuple[str, str]:
    """Parse the identifier of the version that was read: ``(kind, value)``.

    ``arxiv:<id>v<N>`` (the version number is required), ``doi:<doi>`` for the version of
    record, or ``file:<sha256>`` for a file whose version nobody could establish.
    """
    kind, _, value = version.partition(":")
    if kind == "arxiv":
        base, number = normalize_arxiv_id(value)
        if number is None:
            raise LiteratureError("an arXiv document names its version, as in arxiv:2205.13504v3")
        return "arxiv", f"{base}v{number}"
    if kind == "doi":
        return "doi", normalize_doi(value)
    if _FILE_VERSION.match(version):
        return "file", value
    raise LiteratureError("a document version is arxiv:<id>v<N>, doi:<doi> or file:<sha256>")


def _version_belongs(kind: str, value: str, paper: dict) -> bool:
    if kind == "doi":
        return paper["doi"] == value
    if kind == "arxiv":
        return bool(paper["arxiv_id"]) and normalize_arxiv_id(paper["arxiv_id"])[0] == normalize_arxiv_id(value)[0]
    return True


def add_document(
    db: Database, *, project_id: str, paper_id: str, text: str, version: str, extractor: str,
    access: str, prov: Provenance, license_id: str | None = None, artifact_id: str | None = None,
    text_uri: str | None = None,
) -> dict:
    """Store the text of a paper as it was read, split into passages. Returns the ids.

    ``version`` says which version the text is (see ``version_ref``). An identifier that does
    not belong to the paper is refused: the text of one work is never filed under another.
    """
    paper = _require(db, "paper", paper_id, project_id)
    kind, value = version_ref(version)
    if not _version_belongs(kind, value, paper):
        raise LiteratureError(f"{kind}:{value} is not an identifier of this paper")
    version = f"{kind}:{value}"
    passages = split_passages(text)
    if not passages:
        raise LiteratureError("the document has no text")
    digest = sha256_bytes(text.encode("utf-8"))
    existing = db.one(
        "SELECT id FROM document WHERE project_id = ? AND paper_id = ? AND text_sha256 = ?",
        (project_id, paper_id, digest),
    )
    if existing:
        rows = db.query("SELECT id FROM passage WHERE document_id = ? ORDER BY ordinal", (existing["id"],))
        return {"document_id": existing["id"], "passage_ids": [r["id"] for r in rows]}
    with db.tx():
        document_id = store.insert(db, "document", {
            "project_id": project_id, "paper_id": paper_id, "artifact_id": artifact_id,
            "version": version, "access": access, "license": license_id, "extractor": extractor,
            "text_uri": text_uri, "text_sha256": digest, "n_chars": len(text),
            "n_passages": len(passages),
        }, prov)
        passage_ids = [
            store.insert(db, "passage", {
                "project_id": project_id, "document_id": document_id, **passage,
                "text_sha256": sha256_bytes(passage["text"].encode("utf-8")),
            }, prov)
            for passage in passages
        ]
    return {"document_id": document_id, "passage_ids": passage_ids}


# --- screening -------------------------------------------------------------

def screen(
    db: Database, *, project_id: str, protocol_id: str, paper_id: str, stage: str, verdict: str,
    prov: Provenance, criterion: str | None = None, rationale: str | None = None,
    review_seconds: float | None = None,
) -> str:
    """Record one screening decision. From an agent it is a proposal; only a human's row binds.

    ``review_seconds`` is the owner's time over the decision, when it was timed.
    """
    if review_seconds is not None and prov.kind != "human":
        raise LiteratureError("only the owner's decisions are timed")
    payload = {"paper_id": paper_id, "stage": stage, "verdict": verdict}
    if criterion is not None:
        payload["criterion"] = criterion
    if rationale is not None:
        payload["rationale"] = rationale
    validate("screening_decision", payload)
    _, body = _review_protocol(db, project_id, protocol_id)
    _require(db, "paper", paper_id, project_id)
    if stage not in body["screening"]["stages"]:
        raise LiteratureError(f"the protocol has no '{stage}' stage")
    if verdict == "exclude":
        if criterion not in {c["id"] for c in body["exclusion_criteria"]}:
            raise LiteratureError(f"'{criterion}' is not an exclusion criterion of the protocol")
    elif criterion is not None:
        raise LiteratureError("only an exclusion names a criterion")
    if stage == "full_text" and not db.one(
        "SELECT 1 AS found FROM document WHERE project_id = ? AND paper_id = ?", (project_id, paper_id)
    ):
        raise LiteratureError("full-text screening needs the full text: no document is stored for this paper")
    return store.insert(db, "screening_decision", {
        "project_id": project_id, "protocol_id": protocol_id, "paper_id": paper_id, "stage": stage,
        "verdict": verdict, "criterion": criterion, "rationale": rationale,
        "review_seconds": review_seconds,
    }, prov)


def screening_status(db: Database, *, project_id: str, protocol_id: str, stage: str) -> list[dict]:
    """Per paper to screen: the latest proposal and the human's decision.

    The papers are those the protocol's searches found and those a lead of the project
    resolved to (a paper the owner added by hand is screened like any other).
    ``verdict`` is the binding one: the human's, or ``None`` while there is only a proposal.
    """
    papers = {r["paper_id"] for r in db.query(
        "SELECT DISTINCT h.paper_id FROM search_hit h JOIN search_run s ON s.id = h.search_run_id "
        "WHERE s.project_id = ? AND s.protocol_id = ?", (project_id, protocol_id))}
    papers |= {r["paper_id"] for r in db.query(
        "SELECT DISTINCT paper_id FROM lead_resolution WHERE project_id = ? AND outcome = 'resolved'",
        (project_id,))}
    state: dict[str, dict] = {}
    for row in db.query(
        "SELECT * FROM screening_decision WHERE project_id = ? AND protocol_id = ? AND stage = ? "
        "ORDER BY id", (project_id, protocol_id, stage),  # ids sort in the order rows were written
    ):
        entry = state.setdefault(row["paper_id"], {"proposed": None, "verdict": None, "criterion": None})
        if row["actor"].startswith("human:"):
            entry["verdict"], entry["criterion"] = row["verdict"], row["criterion"]
        else:
            entry["proposed"] = row["verdict"]
    blank = {"proposed": None, "verdict": None, "criterion": None}
    return [{"paper_id": paper_id, **state.get(paper_id, blank)} for paper_id in sorted(papers | set(state))]


def screening_digest(db: Database, *, project_id: str, protocol_id: str, stage: str) -> str:
    """Hash of the screening state: what an approval of the inclusion list is bound to."""
    row, _ = _review_protocol(db, project_id, protocol_id)
    status = screening_status(db, project_id=project_id, protocol_id=protocol_id, stage=stage)
    return sha256_json({"protocol_sha256": row["sha256"], "stage": stage, "papers": status})


# --- venue tiers -----------------------------------------------------------

_VENUE_WORD = re.compile(r"[^\W_]+")
PREPRINT_VENUE = "arXiv"


def protocol_problems(body: dict) -> list[str]:
    """What the schema cannot say about a review protocol: repeated ids, a venue in two tiers."""
    problems = []
    for key in ("inclusion_criteria", "exclusion_criteria", "appraisal", "venue_tiers"):
        ids = [item["id"] for item in body.get(key) or []]
        problems += [f"{key}: id '{i}' is used twice" for i in sorted({i for i in ids if ids.count(i) > 1})]
    seen: dict[str, str] = {}
    for tier in body.get("venue_tiers") or []:
        for venue in tier["venues"]:
            key = " ".join(_VENUE_WORD.findall(venue)).casefold()
            if not key:
                problems.append(f"venue_tiers: '{venue}' has no letter or digit")
            elif seen.setdefault(key, tier["id"]) != tier["id"]:
                problems.append(f"venue_tiers: '{venue}' is in tiers {seen[key]} and {tier['id']}")
    return problems


def _same_word(listed: str, found: str) -> bool:
    if listed.isupper() and len(listed) > 1:
        return listed == found
    return listed.casefold() == found.casefold()


def _names_venue(name: str, venue: str) -> bool:
    """Do the words of ``name`` appear in ``venue`` in a row, as whole words?

    An all-capital word of the name (an acronym such as AAAI or KDD) must match in capitals;
    any other word matches whatever its case.
    """
    wanted, have = _VENUE_WORD.findall(name), _VENUE_WORD.findall(venue)
    if not wanted:
        return False
    return any(all(_same_word(word, have[start + i]) for i, word in enumerate(wanted))
               for start in range(len(have) - len(wanted) + 1))


def venue_tier(body: dict, paper: dict) -> dict:
    """The tier the signed protocol gives a paper's venue: ``{"tier", "matched", "venue", "note"}``.

    The venue is the one the registry recorded; a paper with an arXiv identifier and no venue
    counts as ``arXiv``. A listed name matches when its words appear in the venue as whole
    words in a row ("AAAI" in "Proceedings of the AAAI Conference on ..."). A workshop is not
    its conference: a venue with the word "workshop" matches only a name that has it too. A
    venue that matches names of two tiers gets none, and the note says so. Computed from the
    record and the protocol each time; nothing is stored, so nothing can go stale.
    """
    tiers = body.get("venue_tiers") or []
    venue = paper.get("venue") or (PREPRINT_VENUE if paper.get("arxiv_id") else None)
    out = {"tier": None, "matched": None, "venue": venue, "note": None}
    if not tiers:
        return dict(out, note="the protocol lists no venue tiers")
    if not venue:
        return dict(out, note="no venue recorded")
    workshop = "workshop" in venue.casefold()
    found = [(tier["id"], name) for tier in tiers for name in tier["venues"]
             if _names_venue(name, venue) and (not workshop or "workshop" in name.casefold())]
    ids = sorted({tier_id for tier_id, _ in found})
    if len(ids) > 1:
        return dict(out, note=f"matches venues of tiers {' and '.join(ids)}")
    if not ids:
        return dict(out, note="a workshop, and no listed venue is one" if workshop else "venue not listed")
    return dict(out, tier=ids[0], matched=found[0][1])


def tier_counts(db: Database, *, project_id: str, protocol_id: str, stage: str) -> dict:
    """How many papers sit in each tier, among all screened ones and among the included ones.

    ``{"all": {tier or "none": n}, "included": {...}}``. "Included" is the human's decision at
    this stage. An appraisal input ("N of M included papers are tier T1"), not a filter.
    """
    _, body = _review_protocol(db, project_id, protocol_id)
    counts: dict[str, dict] = {"all": {}, "included": {}}
    for row in screening_status(db, project_id=project_id, protocol_id=protocol_id, stage=stage):
        paper = db.one("SELECT venue, arxiv_id FROM paper WHERE id = ? AND project_id = ?",
                       (row["paper_id"], project_id))
        tier = venue_tier(body, paper)["tier"] or "none"
        counts["all"][tier] = counts["all"].get(tier, 0) + 1
        if row["verdict"] == "include":
            counts["included"][tier] = counts["included"].get(tier, 0) + 1
    return counts


# --- extraction ------------------------------------------------------------

_TYPES = {"string": str, "number": (int, float), "boolean": bool, "list": list}


def extract(
    db: Database, *, project_id: str, protocol_id: str, paper_id: str, field: str,
    prov: Provenance, value: object = None, passage_id: str | None = None, quote: str | None = None,
) -> str:
    """Record one field of one paper. Leave value, passage and quote out for "not reported"."""
    reported = value is not None or passage_id is not None or quote is not None
    validate("extraction_record", {"paper_id": paper_id, "field": field, "reported": reported,
                                   "value": value, "passage_id": passage_id, "quote": quote})
    _, body = _review_protocol(db, project_id, protocol_id)
    _require(db, "paper", paper_id, project_id)
    fields = {f["name"]: f["type"] for f in body["extraction_fields"]}
    if field not in fields:
        raise LiteratureError(f"'{field}' is not an extraction field of the protocol")
    row = {"project_id": project_id, "protocol_id": protocol_id, "paper_id": paper_id, "field": field,
           "reported": reported, "value_json": None, "passage_id": None, "quote": None}
    if reported:
        kind = fields[field]
        if not isinstance(value, _TYPES[kind]) or (kind == "number" and isinstance(value, bool)):
            raise LiteratureError(f"'{field}' is declared as {kind}")
        passage = db.one(
            "SELECT ps.text FROM passage ps JOIN document d ON d.id = ps.document_id "
            "WHERE ps.id = ? AND ps.project_id = ? AND d.paper_id = ?", (passage_id, project_id, paper_id),
        )
        if not passage:
            raise LiteratureError("the passage does not belong to the extracted paper")
        wanted, _ = locate_quote(quote or "", passage["text"], min_chars=1)
        if kind == "number" and not _number_in(value, wanted):
            raise LiteratureError("the number is not written in the quote")
        row.update(value_json=canonical_json(value), passage_id=passage_id, quote=wanted)
    return store.insert(db, "extraction", row, prov)


# --- citations -------------------------------------------------------------

def cite(
    db: Database, *, project_id: str, claim_id: str, passage_id: str, quote: str,
    prov: Provenance, relation: str = "supports",
) -> str:
    """Tie a claim to the words that support or contradict it. Returns the link id.

    Records the checks a program can make: the passage was located (always, or the link is
    refused), the reference exists (when the paper came from a registry response) and the
    version is the one that was read (when the document carries an arXiv version or a DOI; the
    citation must then name exactly that identifier). The record of the located passage also
    says whether the quote is a whole sentence and which negations or hedges it leaves out
    (see ``quote_context``).
    """
    if prov.kind == "agent":
        raise LiteratureError("an agent proposes a quote; the link is written by a tool or a human")
    _require(db, "claim", claim_id, project_id)
    passage = _require(db, "passage", passage_id, project_id)
    wanted, offset = locate_quote(quote, passage["text"])
    context = quote_context(wanted, passage["text"])
    existing = db.one(
        "SELECT id FROM claim_passage WHERE claim_id = ? AND passage_id = ? AND quote = ?",
        (claim_id, passage_id, wanted),
    )
    if existing:
        return existing["id"]
    paper = db.one(
        "SELECT p.registry, p.record_sha256, d.version FROM paper p JOIN document d ON d.paper_id = p.id "
        "WHERE d.id = ?", (passage["document_id"],),
    )
    with db.tx():
        link_id = store.insert(db, "claim_passage", {
            "project_id": project_id, "claim_id": claim_id, "passage_id": passage_id,
            "relation": relation, "quote": wanted,
        }, prov)
        checker = Provenance(CHECKER, f"actor:{prov.actor}", run_ref=prov.run_ref or link_id)
        check(db, project_id=project_id, claim_passage_id=link_id, level=3, outcome="pass",
              method="exact-substring", prov=checker,
              details={"offset": offset, "passage_sha256": passage["text_sha256"],
                       "whole_sentence": context["whole_sentence"],
                       "left_out_negations": context["negations"],
                       "left_out_hedges": context["hedges"]})
        if paper["registry"] != "manual":
            check(db, project_id=project_id, claim_passage_id=link_id, level=1, outcome="pass",
                  method="registry-record", prov=checker,
                  details={"registry": paper["registry"], "record_sha256": paper["record_sha256"]})
        if not paper["version"].startswith("file:"):
            check(db, project_id=project_id, claim_passage_id=link_id, level=2, outcome="pass",
                  method="version-match", prov=checker, details={"cite_as": paper["version"]})
    return link_id


def check(
    db: Database, *, project_id: str, claim_passage_id: str, level: int, outcome: str, method: str,
    prov: Provenance, details: dict | None = None,
) -> str:
    """Record the outcome of one of the four checks on a citation."""
    if METHODS.get(method) != level:
        raise LiteratureError(f"'{method}' is not a method for level {level}")
    if method == "human-judgment" and prov.kind != "human":
        raise LiteratureError("a human judgment is recorded by a human")
    _require(db, "claim_passage", claim_passage_id, project_id)
    return store.insert(db, "citation_check", {
        "project_id": project_id, "claim_passage_id": claim_passage_id, "level": level,
        "outcome": outcome, "method": method, "details_json": canonical_json(details or {}),
    }, prov)


def citation_status(db: Database, *, project_id: str, claim_id: str) -> list[dict]:
    """Per cited passage: the state of the four checks, and whether the citation may be used.

    The latest row of a level wins. Level 4 from a model shows as ``proposed`` when it passes:
    whether the words support the claim is settled by a human.
    """
    links = db.query(
        "SELECT * FROM v_claim_sources WHERE claim_id = ? AND project_id = ? ORDER BY claim_passage_id",
        (claim_id, project_id),
    )
    result = []
    for link in links:
        levels: dict[int, str | None] = dict.fromkeys(LEVELS)
        for row in db.query(
            "SELECT level, outcome, method FROM citation_check WHERE claim_passage_id = ? "
            "ORDER BY id", (link["claim_passage_id"],),  # ids sort in the order rows were written
        ):
            proposed = row["method"] == "model-judgment" and row["outcome"] == "pass"
            levels[row["level"]] = "proposed" if proposed else row["outcome"]
        passage = db.one("SELECT text FROM passage WHERE id = ?", (link["passage_id"],))
        result.append({
            "claim_passage_id": link["claim_passage_id"], "relation": link["relation"],
            "paper_id": link["paper_id"], "passage_id": link["passage_id"], "levels": levels,
            "verified": all(state == "pass" for state in levels.values()),
            "context": quote_context(link["quote"], passage["text"]),
        })
    return result


def trace(db: Database, claim_id: str, *, project_id: str, actor: str = "human:owner") -> list[dict]:
    """From a claim back to the words, the document, its version and the registry record."""
    check_read(actor, "claim")
    return db.query(
        "SELECT * FROM v_claim_sources WHERE claim_id = ? AND project_id = ? ORDER BY claim_passage_id",
        (claim_id, project_id),
    )


def verify(db: Database, claim_id: str, *, project_id: str) -> list[str]:
    """Re-check a claim's citations against the stored text. Returns the problems (empty = intact)."""
    rows = trace(db, claim_id, project_id=project_id)
    if not rows:
        return [f"claim {claim_id} cites no passage"]
    problems: list[str] = []
    status = {s["claim_passage_id"]: s for s in citation_status(db, project_id=project_id, claim_id=claim_id)}
    for row in rows:
        label = f"citation {row['claim_passage_id']}"
        passage = _require(db, "passage", row["passage_id"], project_id)
        if sha256_bytes(passage["text"].encode("utf-8")) != row["passage_sha256"]:
            problems.append(f"{label}: the stored passage no longer matches its hash")
        if row["quote"] not in passage["text"]:
            problems.append(f"{label}: the quote is not in the passage")
        for level, state in status[row["claim_passage_id"]]["levels"].items():
            if state != "pass":
                problems.append(f"{label}: level {level} ({LEVELS[level]}) is {state or 'not checked'}")
    if rows[0]["claim_stale"]:
        problems.append("claim is marked stale")
    return problems
