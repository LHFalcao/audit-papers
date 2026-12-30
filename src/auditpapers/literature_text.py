"""The text of the literature layer: the key of a paper, identifiers, quotes and numbers.

Pure functions of strings, with no database and no file: what the record module
(``literature``) and the registry clients (``auditpapers.registries``) both need.

- ``paper_key``: how code names a paper where a text cites it (family name and year).
- ``normalize_doi``, ``normalize_arxiv_id``, ``title_key``, ``dedup_key``: one form for an
  identifier and one key for a record, so that the same paper found twice is one paper.
- ``matching_form``, ``split_passages``, ``locate_quote``, ``written_whole``, ``quote_context``:
  the words quoted from a paper are compared with the stored passage character for character,
  and they must be whole words and numbers of it.
- ``numbers_written``, ``number_value``: the numbers a text writes, read as values.

The errors of the literature layer are defined here, so that a registry client can refuse a
record without importing the record module; ``literature`` gives them the same names.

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
import unicodedata
from decimal import Decimal, InvalidOperation

from .hashing import sha256_json

MIN_QUOTE_CHARS = 20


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
# (``number_in``) are the numbers the passage writes there.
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

    The one reading of numbers, for a quote (``number_in``) and for a statement that copies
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


def number_in(value: float | Decimal, quote: str) -> bool:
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
