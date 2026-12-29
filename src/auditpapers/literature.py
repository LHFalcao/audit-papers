"""Literature layer: sources, screening, extraction and citations.

The rule enforced here is the counterpart of "the model does no arithmetic":
**the model does not cite from memory**.

- A paper exists in the database only because a registry returned it or a human
  typed it in. An agent cannot create one. No command types one in today, and a paper
  typed in (registry ``manual``) can never be verified: its citations get no level 1.
- A search is recorded with its query, its date and the hash of what came back,
  and only if a signed review protocol planned it.
- A screening decision or an extracted value written by an agent is a proposal; the
  owner's latest answer binds (``screening_status``, ``extraction_status``).
- A value read from a paper, and a claim about a paper, carry the passage and
  the exact words. The words are compared with the stored text character for
  character, here and again by a database trigger; here they must also be whole
  words and numbers of the passage (the trigger does not check that yet).
- A citation may be used only after four checks: the reference exists, it is
  the right version, the passage was located, the passage supports the claim.
  The last one counts only when a human made it.

This module holds the data model's write path and the deterministic checks.
It does not download or read PDFs and it never calls a model. Searching is done
by a registry client (``auditpapers.registries``) handed to ``run_search``.

STATUS: the quote and number checks are tested on fixture passages, also as seeded
property tests (tests/test_literature_properties.py); numbers are read as values, with
thousands commas and exponents; a date ("2016-07-01"), a zero-padded part ("09" of
"09:30") or a decimal comma ("0,375") gives no value. Not tested on a real corpus: a list written with commas
and no spaces ("96,192,336") reads as one number and "2019,2020" as none, "1 000" as two,
and a long dash with no space joins the words on its two sides, so a quote must take both
or stop at a space.
"""

from __future__ import annotations

import json
import math
import re
import tempfile
import unicodedata
from decimal import Decimal, InvalidOperation
from pathlib import Path

from . import store
from .contracts import validate
from .data.fetch import store_bronze
from .db import Database
from .hashing import canonical_json, sha256_bytes, sha256_json
from .ids import utcnow
from .protocol import Protocol
from .provenance import Provenance, check_read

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


class QuoteCut(LiteratureError):
    """The quoted characters are in the passage, but only as part of a longer word or number."""


# --- the key of a paper ----------------------------------------------------

# How code names a paper where a text cites it: the first author's family name and the year.
# One function, read by the synthesis of the literature (``synthesis.cite_keys``) and by the
# writer of the manuscript (``agents.writer``), so the two give a paper the same name and year.
# The letter that tells two papers of one name and year apart is not made here: each of the two
# chooses it among the papers it names (the synthesis: none, b, c by paper id among the evidence;
# the writer: none, a, b among the keys its manuscript uses), so for such papers one key can
# name different papers in a statement of the synthesis and in the manuscript.
# The rules are numbered, and a rule is never edited: a statement of the synthesis is read
# back under the rule it was written with (``synthesis.keys_of``), and a key once shown to a
# reader or to the owner never changes. A change of how a paper is named is a new number.
#   1 (until 2026-12-15): the last run of letters of the name, as written. A name with an
#     accent gave a key the answers' schemas refuse, and "Smith-Jones" gave Jones.
#   2 (until 2026-12-21): the last word of the name folded to ASCII letters: "Núñez-Müller"
#     gives NunezMuller.
#   3: the name of rule 2. What changed is the papers the synthesis tells apart by a letter:
#     those of the inclusion list (the last screening stage the protocol names), where rules 1
#     and 2 took the papers the owner included by title and abstract (``synthesis.keys_of``).
KEY_RULE = 3
_KEY_NAME = re.compile(r"[^\W\d_]+")
_KEY_ASCII = re.compile(r"[A-Za-z]+")


def _ascii_letters(word: str) -> str:
    folded = unicodedata.normalize("NFKD", word)
    return "".join(_KEY_ASCII.findall("".join(char for char in folded if not unicodedata.combining(char))))


def paper_key(paper: dict, rule: int = KEY_RULE) -> str:
    """The key of a paper before any letter that tells it from another: family name and year.

    ``paper`` carries ``authors_json`` and ``year`` as the paper table holds them. A paper with
    no author, or whose name leaves no letter under the rule, is "Paper"; one with no year has
    none. Whoever uses the key makes it unique among the papers it names.
    """
    authors = json.loads(paper["authors_json"] or "[]")
    if not authors:
        words: list[str] = []
    elif rule == 1:
        words = _KEY_NAME.findall(authors[0])
    else:
        words = [word for word in (_ascii_letters(part) for part in str(authors[0]).split()) if word]
    return (words[-1] if words else "Paper") + str(paper["year"] or "")


# --- identifiers -----------------------------------------------------------

_DOI = re.compile(r"^10\.\d{4,9}/\S+$")
_DOI_PREFIXES = ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:")
_ARXIV_NEW = re.compile(r"^(\d{2})(\d{2})\.(\d{4,5})(?:v(\d+))?$")
_ARXIV_OLD = re.compile(r"^([a-z-]+(?:\.[a-z]{2})?/\d{7})(?:v(\d+))?$")
_ARXIV_PREFIXES = ("https://arxiv.org/abs/", "http://arxiv.org/abs/", "https://arxiv.org/pdf/",
                   "http://arxiv.org/pdf/", "arxiv:")
ARXIV_DOI_PREFIX = "10.48550/arxiv."
"""The DOI arXiv mints for a preprint is this prefix followed by the arXiv identifier."""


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


def join_arxiv_id(base: str, version: int | None) -> str:
    """The arXiv identifier as text from the two parts ``normalize_arxiv_id`` returns: ``base`` or
    ``base`` followed by ``v<N>``."""
    return f"{base}v{version}" if version else base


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
        if not doi.startswith(ARXIV_DOI_PREFIX):
            return "doi:" + doi
        if not record.get("arxiv_id"):
            return "arxiv:" + normalize_arxiv_id(doi[len(ARXIV_DOI_PREFIX):])[0]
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


# A word or a number as a quote must keep it whole: letters and digits next to each other, and
# those joined by a hyphen or an apostrophe (LTSF-Linear, non-stationary, don't), digits joined
# by a decimal point or a comma (0.375, 1,000, 0,375), the sign of an exponent (2.5E+3), a name
# or a number and the digits after its slash (PatchTST/64, 1/2). Matched in matching form, where
# every dash is "-": a word joined to the next by a dash with no space is read as one word, and
# the refusal says so. With quotes on these bounds, the numbers read in a quote alone
# (``_number_in``) are the numbers the passage writes there.
_WHOLE = re.compile(r"[^\W_]+(?:(?:['-]|(?<=\d)[.,](?=\d)|(?<=\d[eE])\+(?=\d)|(?<=[^\W_])/(?=\d))[^\W_]+)*")


def _cuts(text: str, words: list[tuple[int, int]], start: int, end: int) -> bool:
    """Does ``text[start:end]`` begin or end inside one of the ``words`` (spans of ``_WHOLE``)?

    Starting right after a minus sign or a point that stands before a digit counts as inside
    the number: "0.5" taken from "-0.5" or "375" from ".375" leaves out what makes it that number.
    """
    if any(left < start < right or left < end < right for left, right in words):
        return True
    return 0 < start < len(text) and text[start - 1] in "-." and text[start].isdigit()


def _whole_at(wanted: str, text: str) -> tuple[int | None, bool]:
    """``(offset of the first place where wanted stands as whole words, found at all)``."""
    offset = text.find(wanted)
    if offset < 0:
        return None, False
    words = [match.span() for match in _WHOLE.finditer(text)]
    while offset >= 0:
        if not _cuts(text, words, offset, offset + len(wanted)):
            return offset, True
        offset = text.find(wanted, offset + 1)
    return None, True


def _at_a_dash(wanted: str, text: str) -> bool:
    """Is some place of ``wanted`` in ``text`` bounded by a dash with no space, "-" between two letters or digits?

    In matching form a long dash is "-", so "language\u2014fail" is one word: a quote that starts
    at "fail" is cut there, though the paper shows two words.
    """
    def joining(at: int) -> bool:
        return 0 < at < len(text) - 1 and text[at] == "-" and text[at - 1].isalnum() and text[at + 1].isalnum()

    offset = text.find(wanted)
    while offset >= 0:
        if joining(offset - 1) or joining(offset + len(wanted)):
            return True
        offset = text.find(wanted, offset + 1)
    return False


def written_whole(words: str, text: str) -> bool:
    """Are ``words`` written in ``text`` as whole words and numbers, letter case aside?

    "ETTh1" is written in "on ETTh1, ETTm1", "ETTh" is not. For the items of a list a model
    copied from a quote.
    """
    wanted = matching_form(words).casefold()
    return bool(wanted) and _whole_at(wanted, matching_form(text).casefold())[0] is not None


def locate_quote(quote: str, passage_text: str, *, min_chars: int = MIN_QUOTE_CHARS,
                 whole: bool = True) -> tuple[str, int]:
    """``(quote in matching form, offset in the passage)``. Raises if the words are not there.

    No fuzzy matching, no ellipsis: a paraphrase, a merged sentence or a changed digit fails.
    Nor a quote that begins or ends inside a word or a number of the passage (``QuoteCut``):
    "effective" cut out of "ineffective", "0.37" out of "0.375" and "0.5" out of "-0.5" are
    characters of the passage, not its words. The first place where the quote stands as whole
    words is the one returned. ``whole=False`` only reads a quote already stored, which was
    written before this rule; every write path keeps the default.
    """
    wanted = matching_form(quote)
    if len(wanted) < min_chars:
        raise LiteratureError(f"a quote needs at least {min_chars} characters")
    if not whole:
        offset = passage_text.find(wanted)
        if offset < 0:
            raise QuoteNotFound("the quoted words are not in the passage")
        return wanted, offset
    offset, found = _whole_at(wanted, passage_text)
    if not found:
        raise QuoteNotFound("the quoted words are not in the passage")
    if offset is None:
        if _at_a_dash(wanted, passage_text):
            raise QuoteCut("the quote starts or ends inside a word or a number of the passage: a dash with no "
                           "space joins the words on its two sides there; quote the word on the other side of "
                           "the dash too, or start and end the quote at a space")
        raise QuoteCut("the quote starts or ends inside a word or a number of the passage: "
                       "copy whole words and whole numbers")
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
# A full stop after one of these words, in any case ("Fig.", "fig."), or after a single capital
# (an initial), does not end a sentence. The single capital stays case-sensitive, so "a." still does.
_ABBREVIATION = re.compile(r"(?:\b(?i:e\.g|i\.e|et al|figs?|eqs?|sec|tab|vs|cf|resp|approx|no)|\b[A-Z])\.$")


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
    try:
        wanted, offset = locate_quote(quote, passage_text, min_chars=1)
    except QuoteCut:                      # a quote stored before quotes had to be whole words
        wanted, offset = locate_quote(quote, passage_text, min_chars=1, whole=False)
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


# Where a number written in a text starts and ends. Digits glued to a letter, a digit or a dot
# belong to a name or another number (ETTh1, M4, L2, v1.2); so do digits after a letter and a
# hyphen or a slash (GPT-3, PatchTST/64). A letter or digit right after ends nothing (96M), but
# an exponent belongs to its number (1e-5, 2.5E+3). A minus sign is the number's own when it
# does not join two words or numbers: "-0.5" and "by -3.2%" are negative, "96-720" is a range
# of two positive numbers. A comma is a thousands comma after a group of one to three digits
# that does not start with 0 and before groups of exactly three: "1,000" is one number, read as
# 1000. Any other comma between digits keeps them as one written form ("0,375", "1,05",
# "2019,2020"): a decimal comma or a list with no spaces, which ``number_value`` gives no value.
# So is a date written year-month-day ("2016-07-01"): it is not a range of three numbers.
_SIGNED = r"(?<![\w.,])-"
_UNSIGNED = r"(?<![\w.])(?<![^\W\d_][-/])(?<![^\w.]-)(?<!^-)(?<!\d,)"
_NUMBER_END = r"(?!\w)(?!\.\d)"
_DATE = r"(?<![\w.-])\d{4}-\d{2}-\d{2}(?![\w-])(?!\.\d)"
_WRITTEN = re.compile(_DATE + r"|(?:" + _SIGNED + r"|" + _UNSIGNED + r")(?:\d+(?:,\d+)*(?:\.\d+)?|\.\d+)"
                      r"(?:[eE][+-]?\d+)?" + _NUMBER_END)
_THOUSANDS = re.compile(r"(?<![\w.,])[1-9]\d{0,2}(?:,\d{3})+(?!\d)(?!,\d)")
# A value is read only from a plain form: no comma left, and no 0 before another digit of the
# whole part ("07" of a date, "09" of a time, "00.5").
_VALUED = re.compile(r"-?(?:(?:0|[1-9]\d*)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")


def numbers_written(text: str) -> list[str]:
    """The numbers written in a text, as written but for thousands commas, with their minus sign.

    The one reading of numbers, for a quote (``_number_in``) and for a statement that copies
    its numbers: digits of a name (ETTh1, GPT-3) are no number of either, "1,000" is 1000 in
    both, and "1e-5" is one number in both. A date ("2016-07-01"), a zero-padded part ("09" of
    "09:30") or digits joined by a comma that is not a thousands comma ("0,375") are read as
    written; they have no value (``number_value``), so a quote that writes them proves no number.
    """
    plain = _THOUSANDS.sub(lambda match: match.group(0).replace(",", ""), matching_form(text))
    return [match.group(0) for match in _WRITTEN.finditer(plain)]


def number_value(literal: str) -> Decimal | None:
    """The value of a number ``numbers_written`` read, or ``None`` when its form gives none.

    None for a date ("2016-07-01"), a zero-padded whole part ("07", "-07", "00.5"), digits joined
    by a comma that is not a thousands comma ("0,375", "2019,2020") and an exponent past what a
    decimal holds.
    """
    if not _VALUED.fullmatch(literal):
        return None
    try:
        return Decimal(literal)
    except InvalidOperation:                # an exponent past what a decimal holds (1e999999999999999999999)
        return None


def _number_word_written(value: int, quote: str) -> bool:
    """Is the whole number ``value`` written as its English word in the quote?

    Not as a part of a longer word or a hyphenated number word ("twenty-five"), and "one" not
    before "of".
    """
    after_one = r"(?!\s+of\b)" if value == 1 else ""
    pattern = (r"(?<![^\W\d_])(?<![^\W\d_]-)" + _NUMBER_WORDS[value]
               + r"(?![^\W\d_])(?!-[^\W\d_])" + after_one)
    return re.search(pattern, quote, re.IGNORECASE) is not None


def _number_in(value: float | Decimal, quote: str) -> bool:
    """Is the number written in the quote, as a number and not as part of another one?

    The quote's numbers are read by ``numbers_written`` and compared with the value as numbers:
    0.375 is written in "0.3750" and in ".375", 1000 in "1,000", 3 in "3.0", 0.00005 (which a
    JSON answer gives as 5e-05) in "0.00005" and in "5e-5". Not as digits of a name, and with
    its sign: 0.5 is not written in "changes by -0.5", -0.5 is. Not from a zero-padded part or
    a decimal comma or a date: 7 is not written in "2016-07-01", nor 375 or 0.375 in "0,375".

    A whole number up to twenty also counts when it is written as its English word ("five runs"
    for 5), but not inside a longer number word ("twenty-five", "fifty-five"), nor "one" before
    "of" ("one of the strongest baselines" is no count of one; "twenty of them" is twenty):
    papers write small counts that way. Seen on 2026-12-07: without this, a count stated in
    words was refused and the extractor then answered "not reported". A number written in the
    quote still proves only that it is written, not that it was read right: a section, a year
    or a reference number passes.
    """
    if isinstance(value, bool) or (isinstance(value, float) and not math.isfinite(value)):
        return False
    if isinstance(value, Decimal) and not value.is_finite():
        return False
    if isinstance(value, int) and 0 <= value < len(_NUMBER_WORDS) and _number_word_written(value, quote):
        return True
    # the shortest digits that give the value: 0.1, not 0.1000000000000000055
    wanted = value if isinstance(value, Decimal) else Decimal(repr(value))
    return any(number_value(literal) == wanted for literal in numbers_written(quote))


# --- protocol --------------------------------------------------------------
# What `literature sign` checks beyond the schema is ``protocol_problems``: it stands with the
# venue tiers below, because half of it is the tier rule and it reads their ``_VENUE_WORD``.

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
        arxiv_id = join_arxiv_id(*normalize_arxiv_id(record["arxiv_id"]))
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
    """What the protocol fixes for one query: its scope, its filters and the publication window.

    The keys are the keyword arguments of every registry client's ``search``.
    """
    for search in body["searches"]:
        if search["registry"] == registry and search["query"] == query:
            return {"scope": search.get("scope", "all"), "filters": search.get("filters", {}),
                    "window": body["window"]}
    raise LiteratureError("this query is not in the signed protocol; amend the protocol first")


def _checked_search(protocol: Protocol, registry: str, query: str) -> tuple[dict, dict]:
    """The protocol's body and what it fixes for this query, once the protocol is signed and
    valid and lists this query for this registry; otherwise a ``LiteratureError``."""
    if not protocol.signed:
        raise LiteratureError("the review protocol must be signed before the first search")
    body = validate("review_protocol", protocol.body)
    return body, planned_search(body, registry, query)


def run_search(
    db: Database, *, project_id: str, protocol: Protocol, registry: str, query: str, client,
    home: str | Path, prov: Provenance,
) -> dict:
    """Run one planned query through a registry client and record everything it returned.

    Nothing is sent before the protocol is checked. What the client kept goes to the bronze
    layer under its hash: the pages as the client read them (parsed JSON for OpenAlex, the
    decoded text for arXiv) with the request URLs (which never carry a key), written as
    canonical JSON. The hash is of that file, not of the bytes received. The search row points
    at it. Returns what ``record_search`` returns plus the counts a report needs.
    """
    body, planned = _checked_search(protocol, registry, query)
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
    the file ``run_search`` stored (the pages as the client read them, not the bytes received);
    without one, the hash of the records is kept.

    ``protocol`` is the review protocol as it is on disk now. It must be signed and must list
    this query for this registry: a search nobody planned is a deviation, and a deviation is a
    new protocol version, not a silent extra.
    """
    body, planned = _checked_search(protocol, registry, query)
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
            "query": query,
            "filters_json": canonical_json(planned),     # the whole plan: scope, filters, window
            # n_hits: the works the registry sent, including any that became no record; the
            # search_hit rows below count distinct papers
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
        return {"document_id": existing["id"], "passage_ids": [r["id"] for r in rows], "new": False}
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
    return {"document_id": document_id, "passage_ids": passage_ids, "new": True}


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


def written_before(row_id: str, other_id: str) -> bool:
    """Was row ``row_id`` written before row ``other_id``, whatever their tables?

    Ids are ``<prefix>_<time><tail>`` and sort in the order rows were written; the part after
    the prefix compares across tables.
    """
    return row_id.split("_", 1)[1] < other_id.split("_", 1)[1]


def found_papers(db: Database, project_id: str, protocol_id: str) -> set[str]:
    """The papers a review has to screen: those its searches found and those a lead resolved to.

    A resolved lead records no review (``lead_resolution`` names the project only), so a paper
    the owner added by hand is in every review of its project.
    """
    papers = {r["paper_id"] for r in db.query(
        "SELECT DISTINCT h.paper_id FROM search_hit h JOIN search_run s ON s.id = h.search_run_id "
        "WHERE s.project_id = ? AND s.protocol_id = ?", (project_id, protocol_id))}
    return papers | {r["paper_id"] for r in db.query(
        "SELECT DISTINCT paper_id FROM lead_resolution WHERE project_id = ? AND outcome = 'resolved'",
        (project_id,))}


def screening_status(db: Database, *, project_id: str, protocol_id: str, stage: str,
                     before: str | None = None) -> list[dict]:
    """Per paper to screen: the latest proposal and the human's decision.

    The papers are those the protocol's searches found and those a lead of the project
    resolved to (a paper the owner added by hand is screened like any other).
    ``verdict`` is the binding one: the human's, or ``None`` while there is only a proposal.
    With ``before``, the id of a row of any table, the decisions are those written before
    that row: the state as it was when the row was written.
    """
    papers = found_papers(db, project_id, protocol_id)
    state: dict[str, dict] = {}
    for row in db.query(
        "SELECT * FROM screening_decision WHERE project_id = ? AND protocol_id = ? AND stage = ? "
        "ORDER BY id", (project_id, protocol_id, stage),  # ids sort in the order rows were written
    ):
        if before is not None and not written_before(row["id"], before):
            break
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


def stages_of(body: dict) -> list[str]:
    """The screening stages a review protocol names, in the order a paper goes through them."""
    return [stage for stage in STAGES if stage in body["screening"]["stages"]]


def inclusion(db: Database, *, project_id: str, protocol_id: str, before: str | None = None) -> dict:
    """The inclusion list of a review: the owner's decisions and nothing else (gate 6).

    A paper goes through the stages the protocol names, in order, and is ``included`` when the
    owner included it at the last one. He excludes it at any stage (``excluded``). A stage where
    he said ``unsure``, or said nothing, is his to decide (``unsure``, ``undecided``): both are
    in ``waiting``, each with its sentence. One case is neither: a paper that reached the full-text
    stage and whose text was never stored cannot be decided on its full text. It is ``not
    retrieved``: not included, not excluded, and named. The first stage he did not include a
    paper at says its state: a later decision of his is not read past it.

    The papers are those the review found (``found_papers``) and those a person decided on. A
    proposal of an agent is not read here: it changes no state, and one made on a paper the
    review did not find adds no paper. ``to_read`` names the papers whose stored text waits for
    his full-text decision.
    With ``before``, the id of a row of any table, the decisions and the stored texts are those
    written before that row; the papers found are those found by now.
    """
    row, body = _review_protocol(db, project_id, protocol_id)
    stages = stages_of(body)
    decided = {stage: {item["paper_id"]: item for item in screening_status(
        db, project_id=project_id, protocol_id=protocol_id, stage=stage, before=before)} for stage in stages}
    listed = found_papers(db, project_id, protocol_id) | {
        paper_id for found in decided.values() for paper_id, item in found.items() if item["verdict"]}
    stored = {item["paper_id"] for item in db.query(
        "SELECT id, paper_id FROM document WHERE project_id = ? ORDER BY id", (project_id,))
        if before is None or written_before(item["id"], before)}
    papers, waiting, to_read = [], [], []
    for paper_id in sorted(listed):
        decisions: dict[str, dict | None] = {}
        state = None
        for stage in stages:
            status = decided[stage].get(paper_id) or {}
            verdict = status.get("verdict")
            decisions[stage] = {"verdict": verdict, "criterion": status.get("criterion")} if verdict else None
            if state is not None or verdict == "include":
                continue
            if verdict == "exclude":
                state = "excluded"
            elif verdict == "unsure":
                state = "unsure"
                waiting.append({"paper_id": paper_id, "stage": stage,
                                "why": f"{paper_id} is 'unsure' at {stage}: the owner decides it"})
            elif stage == "full_text" and paper_id not in stored:
                state = "not retrieved"            # the state as printed; its key below is not_retrieved
            else:
                state = "undecided"
                why = ("has a stored text and no decision of the owner at full_text" if stage == "full_text"
                       else f"has no decision of the owner at {stage}")
                waiting.append({"paper_id": paper_id, "stage": stage, "why": f"{paper_id} {why}"})
                if stage == "full_text":           # its text is stored (the branch above took the rest)
                    to_read.append(paper_id)
        papers.append({"paper_id": paper_id, "state": state or "included", "decisions": decisions})

    def those(state: str) -> list[str]:
        return [paper["paper_id"] for paper in papers if paper["state"] == state]

    return {"protocol_id": protocol_id, "stages": stages, "papers": papers, "included": those("included"),
            "excluded": those("excluded"), "not_retrieved": those("not retrieved"), "waiting": waiting,
            "to_read": to_read,
            "sha256": sha256_json({"protocol_sha256": row["sha256"], "stages": stages, "papers": papers})}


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
    """Record one field of one paper. Leave value, passage and quote out for "not reported".

    Whoever records it, the words are checked: the quote is in the passage as whole words and
    numbers, a number is written in it, and every item of a list is written in it as whole
    words. The extractor's own checks add a minimum quote length and refuse passages with
    instruction-like text (``extractor.check``).
    """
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
        if kind == "list":
            if not value or not all(isinstance(item, str) and item.strip() for item in value):
                raise LiteratureError("a list holds at least one item and only text")
            if not all(written_whole(item, wanted) for item in value):
                raise LiteratureError("an item of the list is not written in the quote as whole words")
        row.update(value_json=canonical_json(value), passage_id=passage_id, quote=wanted)
    return store.insert(db, "extraction", row, prov)


def extraction_status(db: Database, *, project_id: str, protocol_id: str, paper_id: str) -> dict[str, dict]:
    """Per field of one paper: the owner's answer, the proposals, and the answers that stand.

    An extractor's row is a proposal; the owner's latest row for a field binds, as in screening
    (P-58: appraisal questions are extraction fields on the same proposal-then-owner path).
    ``standing`` is the owner's row when there is one, else every proposal: what the synthesis
    draws its evidence from.
    """
    out: dict[str, dict] = {}
    for row in db.query(
        "SELECT id, field, reported, value_json, passage_id, quote, actor, source FROM extraction "
        "WHERE project_id = ? AND protocol_id = ? AND paper_id = ? ORDER BY id",  # ids sort in the order rows were written
        (project_id, protocol_id, paper_id),
    ):
        entry = out.setdefault(row["field"], {"owner": None, "proposed": []})
        if row["actor"].startswith("human:"):
            entry["owner"] = row
        else:
            entry["proposed"].append(row)
    for entry in out.values():
        entry["standing"] = [entry["owner"]] if entry["owner"] else entry["proposed"]
    return out


# --- citations -------------------------------------------------------------

def cite(
    db: Database, *, project_id: str, claim_id: str, passage_id: str, quote: str,
    prov: Provenance, relation: str = "supports",
) -> str:
    """Tie a claim to the words that support or contradict it. Returns the link id.

    Records the checks a program can make: the passage was located (always, or the link is
    refused), the reference exists (level 1, when the paper came from a registry response)
    and the version is the one that was read (level 2).

    Level 2 passes when the document was filed under an arXiv version or a DOI (``add_document``
    checked that it belongs to the paper); that identifier is recorded as ``cite_as`` and is
    what a citation of these words must name (P-37). Nothing in this function compares it with a
    reference list. A file registered by hand gets level 2 only from the owner, ``attest_version``.
    A paper typed in by hand (registry ``manual``) gets no level 1, so its citations are never
    verified; no command registers such a paper today. The record of the located passage also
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


def attest_version(
    db: Database, *, project_id: str, claim_passage_id: str, cite_as: str, prov: Provenance,
    note: str | None = None,
) -> str:
    """The owner's word on which version a file registered by hand is: level 2 of one citation.

    ``cite`` gives no level 2 to a ``file:`` document (P-37): nobody established its version.
    Here the owner attests it: ``cite_as`` is a DOI or an arXiv identifier with its version,
    and it must be one of the paper's identifiers. The row records the identifier, the file
    it is said of and that the owner said it; code compares nothing in the file with the
    identifier (what the owner looks at before attesting is the owner's to decide).
    Returns the id of the check.
    """
    if prov.kind != "human":
        raise LiteratureError("which version a file is can only be attested by the owner")
    _require(db, "claim_passage", claim_passage_id, project_id)
    found = db.one(
        "SELECT d.version, p.doi, p.arxiv_id FROM claim_passage cp JOIN passage ps ON ps.id = cp.passage_id "
        "JOIN document d ON d.id = ps.document_id JOIN paper p ON p.id = d.paper_id WHERE cp.id = ?",
        (claim_passage_id,))
    if not found["version"].startswith("file:"):
        raise LiteratureError(f"the document cited is not a file registered by hand: its version "
                              f"({found['version']}) was matched when it was cited")
    kind, value = version_ref(cite_as)
    if kind == "file":
        raise LiteratureError("cite a file as a DOI or an arXiv identifier with its version")
    if not _version_belongs(kind, value, found):
        raise LiteratureError(f"{kind}:{value} is not an identifier of this paper")
    details = {"cite_as": f"{kind}:{value}", "file": found["version"], "attested": "owner"}
    if note:
        details["note"] = note
    return check(db, project_id=project_id, claim_passage_id=claim_passage_id, level=2, outcome="pass",
                 method="version-match", prov=prov, details=details)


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


def fourth_level(rows: list[dict]) -> dict | None:
    """The row that settles level 4 among a citation's level-4 rows, given oldest first.

    The latest human judgment when there is one: whether the words support the claim is
    settled by a person (P-31), so a model's reading written later, agreeing or not, does not
    replace it. Without one, the latest reading of a model stands for a proposal. A row of any
    other method is no judgment and settles nothing, passed or failed: ``check`` and the
    database (migration 014) refuse it, so only a database written before that migration can
    hold one.
    """
    judged = [row for row in rows if METHODS.get(row["method"]) == 4]
    human = [row for row in judged if row["method"] == "human-judgment"]
    return (human or judged or [None])[-1]


def citation_status(db: Database, *, project_id: str, claim_id: str) -> list[dict]:
    """Per cited passage: the state of the four checks, and whether the citation may be used.

    The latest row of levels 1 to 3 wins, so a later failure of a check withdraws the
    citation. Level 4 is the owner's latest judgment when there is one (``fourth_level``);
    until then a model's reading shows as ``proposed`` when it passes and as ``fail`` when
    it does not, and only a human's row makes level 4 pass. A level-4 row that is neither
    leaves level 4 not checked.
    """
    links = db.query(
        "SELECT * FROM v_claim_sources WHERE claim_id = ? AND project_id = ? ORDER BY claim_passage_id",
        (claim_id, project_id),
    )
    result = []
    for link in links:
        levels: dict[int, str | None] = dict.fromkeys(LEVELS)
        fourth = []
        for row in db.query(
            "SELECT level, outcome, method FROM citation_check WHERE claim_passage_id = ? "
            "ORDER BY id", (link["claim_passage_id"],),  # ids sort in the order rows were written
        ):
            if row["level"] == 4:
                fourth.append(row)
            else:
                levels[row["level"]] = row["outcome"]
        settled = fourth_level(fourth)
        if settled is not None:
            by_human = settled["method"] == "human-judgment"
            levels[4] = "proposed" if settled["outcome"] == "pass" and not by_human else settled["outcome"]
        passage = db.one("SELECT text FROM passage WHERE id = ?", (link["passage_id"],))
        try:
            context = quote_context(link["quote"], passage["text"])
        except QuoteNotFound:
            # The stored words are no longer in the stored passage (a restored or edited database):
            # the citation is not verified, and `verify` says so in its list instead of raising here.
            context = None
        result.append({
            "claim_passage_id": link["claim_passage_id"], "relation": link["relation"],
            "paper_id": link["paper_id"], "passage_id": link["passage_id"], "levels": levels,
            "verified": all(state == "pass" for state in levels.values()) and context is not None,
            "context": context or {"sentence": "", "whole_sentence": False, "negations": [], "hedges": [],
                                   "not_found": True},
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
        if row["quote"] not in passage["text"] or status[row["claim_passage_id"]]["context"].get("not_found"):
            problems.append(f"{label}: the quote is not in the passage")
        for level, state in status[row["claim_passage_id"]]["levels"].items():
            if state != "pass":
                problems.append(f"{label}: level {level} ({LEVELS[level]}) is {state or 'not checked'}")
    if rows[0]["claim_stale"]:
        problems.append("claim is marked stale")
    return problems
