"""Checks on the LaTeX text of a manuscript: no number, citation or quotation without its evidence.

The text of an article may hold a number only through the result macro, `\\res{<id>}`,
whose id names a record the build fills in; a citation only with a key that was verified;
a quotation only next to its citation. The check reads the text and knows nothing else:
it is given the ids and keys that exist and says where the text steps outside them.

Rules
  M001  a number written by hand in the text (a standalone number in prose; in mathematics
        only a decimal or a percentage, however spaced or braced: `$0{.}375$` and `$0. 375$`
        print 0.375; indices and integers are notation, thousands grouped by a thin space or a
        braced comma included: `$10\\,000$`, `$10{,}000$`. A braced comma after 0, or before
        other than groups of three digits, is a decimal comma: `$0{,}375$`, `$12{,}5$`; so
        `$1{,}375$` is read as the integer 1375, as English typesetting prints it)
  M002  `\\res{...}` with an id that does not exist
  M003  a citation key that is not in the verified set
  M004  no statement of the use of AI tools before the first section (`\\aiuse{...}`)
  M005  a term of the keep-out list
  M006  a quotation of five words or more with no citation in the same sentence
  M007  `\\input`, `\\include` or `\\subfile`: the included file is not seen by this check
  M008  the result or citation macro is defined again inside the text

A quotation (M006) is text between ``...'' or straight double quotes (12 characters or more),
typographic double or single quotes, guillemets, the commands that print them
(`\\textquotedblleft`, `\\textquoteleft`, and their right ones) or what the T1 encoding of the
build prints as them (`,,...``` and, outside mathematics, `<<...>>`); the argument of
`\\enquote`, `\\textquote` or `\\blockquote`; or a quote, quotation or displayquote environment.
A word is what stands between spaces and holds a letter or a digit. A single closing quote is
also the apostrophe, so it closes a quotation only where no letter or digit follows it: a
quotation that holds a plural possessive ("the authors’ table") ends there, and passes if what
is left is under five words. A quotation inside another is judged with it. A quotation ends
at a blank line, and an opening mark of its own kind starts a new one: an unclosed mark is
read only up to the next, and the check takes time in proportion to the text.

Names that carry digits (ETTh1, T4, H1) are names, not numbers. The preamble, comments,
verbatim blocks and the options and the first argument of structural commands (labels, references,
file names, lengths) are not text; nor are the options of the result and citation
macros (`\\citep[p.~5]{key}`), the count of parameters of a definition and the space after a
line break. Any other square bracket is read, as text or as mathematics: an interval typed by
hand, `[0.370, 0.381]`, is a number written by hand, and so is a number in the option of a
command this check does not list (`\\caption[...]`, `\\footnote[3]`). This is a filter for
mistakes, not a proof: a number spelled in words, or smuggled through a new macro of the
author's, passes.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

from .manuscript_text import CITE, RESULT

RESULT_MACRO = RESULT
AI_MACRO = "aiuse"
# The citation commands of biblatex are read too, though a statement may not use them
# (manuscript_text): a text not written through manuscript_text is still checked.
_BIBLATEX_CITE = ("parencite", "textcite", "autocite")
_CITE = "(?:" + "|".join(CITE + _BIBLATEX_CITE) + ")"
# Commands whose arguments are not prose. The optional and the first mandatory argument are blanked.
_STRUCTURAL = ("label", "ref", "eqref", "autoref", "cref", "Cref", "pageref", "includegraphics", "url",
               "bibliographystyle", "bibliography", "vspace", "hspace", "setlength", "setcounter",
               "addtocounter", "begin", "end", "input", "include", "documentclass", "usepackage",
               "hypersetup", "definecolor", "color", "textcolor", "multicolumn", "multirow", "cline",
               "cmidrule", "rule", "resizebox", "scalebox", "fontsize", "pagenumbering", "thispagestyle",
               "pagestyle", "captionsetup", "href")
_VERBATIM = ("verbatim", "lstlisting", "minted", "comment")
_MATH_ENVS = ("equation", "align", "gather", "multline", "eqnarray", "displaymath", "math")
_NUMBER = re.compile(r"(?<![A-Za-z0-9_\\])[-+]?\d[\d,]*(?:\.\d+)?%?(?![A-Za-z0-9_])|(?<![A-Za-z0-9_\\])\.\d+")
# In mathematics TeX drops spaces, and a brace or a thin space next to the point does not show:
# '$0. 375$', '$0{.}375$', '$0.\!375$' and '$0{,}375$' all print a decimal.
_GAP = r"(?:\s|[{}~]|\\[,;:! ])*"
# A braced comma is also how English typesetting groups thousands: an integer that starts with
# 1 to 3 digits (not 0) and goes on in groups of three, with no point and no percent after it, is
# notation ('$10{,}000$', like '$10\,000$'). Such a match is found first and skipped.
_COMMA = r"\{\s*,\s*\}"
_DECIMAL = re.compile(rf"(?P<thousands>(?<![\d.])[1-9]\d{{0,2}}(?:{_COMMA}\d{{3}})+"
                      rf"(?!\d|{_GAP}(?:\.{_GAP}\d|\\%|{_COMMA})))"
                      rf"|\d+{_GAP}(?:\.|{_COMMA}){_GAP}\d+|\d+{_GAP}\\%|(?<![A-Za-z0-9_.])\.{_GAP}\d+")
_SENTENCE_END = re.compile(r"[.!?](?:\s|$)|\n\s*\n")
# Quotation marks (M006). A double mark is only ever a quotation mark. A single closing mark is
# also the apostrophe: it closes only where no letter or digit follows it ("the model’s" does not
# close, "the authors’ table" does). An escaped mark is an accent (G\"odel, \`a, \'e), not a quote.
# A quotation does not run across a blank line, nor across another opening mark of its own kind:
# each unclosed mark is then read only up to the next one, and the check takes time in
# proportion to the text (a section's statements are one paragraph of the built main.tex).


def _inside(opening: str) -> str:
    """The text of a quotation: up to a blank line or the next opening mark of the same kind."""
    return rf"(?:(?!\n[ \t]*\n|{opening}).)+?"


_DOUBLE_OPENING = r"``|\u201c|\\textquotedblleft(?![A-Za-z])"
_SINGLE_OPENING = r"\u2018|(?<![`\\])`(?!`)|\\textquoteleft(?![A-Za-z])"
_LETTER = r"[^\W\d_]"
_INLINE_QUOTE = re.compile(
    rf"(?:{_DOUBLE_OPENING})(?P<double>{_inside(_DOUBLE_OPENING)})"
    rf"(?:''|\u201d|\\textquotedblright(?![A-Za-z]))"
    rf"|\u201e(?P<low>{_inside(chr(0x201e))})[\u201c\u201d]|,,(?P<low_ascii>{_inside(',,')})(?:``|'')"
    rf"|\u00ab(?P<angle>{_inside(chr(0xab))})\u00bb|\u00bb(?P<angle_back>{_inside(chr(0xbb))})\u00ab"
    rf"|\u2039(?P<single_angle>{_inside(chr(0x2039))})\u203a"
    rf"|\u203a(?P<single_angle_back>{_inside(chr(0x203a))})\u2039"
    rf"|(?:{_SINGLE_OPENING})(?P<single>{_inside(_SINGLE_OPENING)})"
    rf"(?:\u2019(?![^\W_])|(?<![\\'])'(?![^\W_]|')|\\textquoteright(?![A-Za-z])(?!\s*{_LETTER}|\{{\}}{_LETTER}))"
    r"|(?<!\\)\"(?P<straight>(?:[^\"\\\n]|\\[^\n]){12,}?)\"",
    re.DOTALL)
# In the T1 encoding of the build, << and >> print guillemets (and ,, a low quote, read above);
# in mathematics they compare, so they are looked for outside it.
_ASCII_GUILLEMETS = re.compile(rf"<<(?P<ascii_angle>{_inside('<<')})>>|>>(?P<ascii_angle_back>{_inside('>>')})<<",
                               re.DOTALL)
_QUOTE_COMMANDS = "enquote|textquote|blockquote"
_QUOTE_ENVIRONMENT = re.compile(r"\\begin\{(quote|quotation|displayquote)\}(.*?)\\end\{\1\}", re.DOTALL)
# Square brackets that are syntax and are never printed: the count of parameters of a definition,
# and the space after a line break. Any other bracket group is text, or mathematics.
_SYNTAX_OPTION = re.compile(r"\\(?:(?:re)?newcommand|providecommand|DeclareRobustCommand)\*?\s*"
                            r"(?:\{\s*\\[A-Za-z@]+\s*\}|\\[A-Za-z@]+)\s*(\[\s*\d\s*\])"
                            r"|(?<!\\)\\\\\*?\s*(\[[^\[\]\n]*\])")


# How a text is read when a term is looked for: as it is printed, not as it is typed. An escaped
# character is the character, a tie or a spacing command is a space, and a command name and the
# braces of its argument are not there (`\emph{Jane} Doe` prints "Jane Doe").
_TYPED = re.compile(r"\\(?P<escaped>[&_%#$])|(?P<space>~|\\[ ,;:!])|(?P<gone>\\[A-Za-z]+\*?|[{}])|(?P<plain>.)",
                    re.DOTALL)


def _printed(text: str) -> tuple[str, list[int]]:
    """The text as it is printed, and for each of its characters where it is in the text as written."""
    view, where = [], []
    for token in _TYPED.finditer(text):
        if token.group("gone") is not None:
            continue
        view.append(token.group("escaped") or (" " if token.group("space") is not None else token.group("plain")))
        where.append(token.start())
    return "".join(view), where


def term_hits(text: str, term: str) -> list[int]:
    """Where ``term`` is in ``text``: the offsets, in the text as written, of each place it begins.

    The term is looked for whole (not inside a longer word), whatever the case, in the text as it
    is printed: the words of a term may be apart by any run of spaces, line breaks, ties and
    spacing commands, and a command between them does not hide it. An accent written as a
    command is not read as its letter.

    It is ALSO looked for in the text as written, and a place found by either reading counts. The
    printed reading alone drops a command and its braces with nothing in their place, so a term
    right before one was joined to what follows and missed (`Acme\\cite{key}`, a title before
    its `\\label`, `\\emph{Acme}s`, a term after a `\\\\` line break), and it reads a file that is
    not LaTeX (the JSON of a release, where `\\n` is an escape) as if it were. A term is never
    less found than by the plain search.
    """
    words = term.split()
    if not words:
        return []
    view, where = _printed(text)
    pattern = r"(?<![A-Za-z0-9])" + r"\s+".join(re.escape(word) for word in words) + r"(?![A-Za-z0-9])"
    found = {where[hit.start()] for hit in re.finditer(pattern, view, re.IGNORECASE)}
    found |= {hit.start() for hit in re.finditer(pattern, text, re.IGNORECASE)}
    return sorted(found)


@dataclass(frozen=True)
class Finding:
    rule: str
    line: int
    message: str


def _blank(text: str, start: int, end: int) -> str:
    """Replace a span with spaces, keeping line breaks, so positions stay where they were."""
    return text[:start] + re.sub(r"[^\n]", " ", text[start:end]) + text[end:]


def _strip_comments(text: str) -> str:
    return re.sub(r"(?<!\\)%[^\n]*", lambda found: " " * len(found.group()), text)


def _group_end(text: str, start: int, opening: str = "{", closing: str = "}") -> int:
    """Index after the group that opens at ``start``; -1 if it never closes."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "\\":
            continue
        if text[index] == opening and (index == 0 or text[index - 1] != "\\"):
            depth += 1
        elif text[index] == closing and text[index - 1] != "\\":
            depth -= 1
            if depth == 0:
                return index + 1
    return -1


def _arguments(text: str, name_pattern: str):
    """Yield (command start, argument start, argument end, argument) of `\\name[..]{argument}`."""
    for found in re.finditer(r"\\(" + name_pattern + r")\*?(?![A-Za-z])", text):
        index = found.end()
        while index < len(text) and text[index] in " \t":
            index += 1
        while index < len(text) and text[index] == "[":
            index = _group_end(text, index, "[", "]")
            if index < 0:
                break
        if index < 0 or index >= len(text) or text[index] != "{":
            continue
        end = _group_end(text, index)
        if end > 0:
            yield found.start(), index + 1, end - 1, text[index + 1:end - 1]


def _line(text: str, position: int) -> int:
    return text.count("\n", 0, position) + 1


def _math_spans(text: str) -> list[tuple[int, int]]:
    spans = [(m.start(), m.end()) for m in re.finditer(r"(?<!\\)\$\$.+?(?<!\\)\$\$", text, re.DOTALL)]
    spans += [(m.start(), m.end()) for m in re.finditer(r"\\\[.+?\\\]|\\\(.+?\\\)", text, re.DOTALL)]
    for name in _MATH_ENVS:
        spans += [(m.start(), m.end()) for m in
                  re.finditer(r"\\begin\{" + name + r"\*?\}.+?\\end\{" + name + r"\*?\}", text, re.DOTALL)]
    taken = sorted(spans)
    inline = [(m.start(), m.end()) for m in re.finditer(r"(?<![\\$])\$(?!\$).+?(?<![\\$])\$(?!\$)", text, re.DOTALL)
              if not any(a <= m.start() < b for a, b in taken)]
    return sorted(taken + inline)


def quotations(text: str) -> list[tuple[int, int, str]]:
    """Each quotation of a LaTeX text, in order: ``(start, end, the quoted text as written)``.

    The marks read are listed in the module docstring (M006). A quotation inside another one is
    part of it, not a quotation of its own.
    """
    found = [(m.start(), m.end(), m.group(m.lastgroup)) for m in _INLINE_QUOTE.finditer(text)]
    outside_mathematics = text
    for begin, end in _math_spans(text):
        outside_mathematics = _blank(outside_mathematics, begin, end)
    found += [(m.start(), m.end(), text[m.start(m.lastgroup):m.end(m.lastgroup)])
              for m in _ASCII_GUILLEMETS.finditer(outside_mathematics)]
    found += [(begin, end + 1, argument) for begin, _, end, argument in _arguments(text, _QUOTE_COMMANDS)]
    found += [(m.start(), m.end(), m.group(2)) for m in _QUOTE_ENVIRONMENT.finditer(text)]
    kept: list[tuple[int, int, str]] = []
    for start, end, quoted in sorted(found, key=lambda quote: (quote[0], -quote[1])):
        if kept and start < kept[-1][1]:
            continue
        kept.append((start, end, quoted))
    return kept


def _words(text: str) -> int:
    """Words of a quotation: what stands between spaces and holds a letter or a digit."""
    return sum(1 for token in text.split() if re.search(r"[^\W_]", token))


def _unread(source: str) -> tuple[str, int]:
    """The source with what is not text blanked: comments, the preamble, what follows the end of
    the document, and verbatim. Returns it, and where the body starts (0 with no
    `\\begin{document}`). Positions stay where they were in the source."""
    text = _strip_comments(source)
    document_at = text.find(r"\begin{document}")
    body_start = document_at + len(r"\begin{document}") if document_at >= 0 else 0
    if document_at >= 0:
        text = _blank(text, 0, body_start)
    finish = text.find(r"\end{document}")
    if finish >= 0:
        text = _blank(text, finish, len(text))
    for name in _VERBATIM:
        for block in re.finditer(r"\\begin\{" + name + r"\}.*?\\end\{" + name + r"\}", text, re.DOTALL):
            text = _blank(text, block.start(), block.end())
    for inline in re.finditer(r"\\verb(.).*?\1", text):
        text = _blank(text, inline.start(), inline.end())
    return text, body_start


def _sentence_around(start: int, end: int, text: str, stop_starts: list[int],
                     stop_ends: list[int]) -> tuple[int, int]:
    """The span of the sentence that holds ``text[start:end]``, from the ends of sentences found
    once (their starts and ends, in order): a bisection, not a new scan of the text."""
    before = bisect.bisect_right(stop_ends, start)          # the stops that end before the span
    low = stop_ends[before - 1] if before else 0
    if start > 0 and text[start - 1] in ".!?":              # a stop right before the opening mark
        low = start
    after = bisect.bisect_left(stop_starts, end)            # the first stop after it
    high = stop_ends[after] if after < len(stop_ends) else len(text)
    return low, high


def _numbers(text: str) -> list[Finding]:
    """M001: blank what is not prose, then look at prose and at mathematics separately."""
    found: list[Finding] = []
    prose = text
    spans = _math_spans(text)
    for names in (RESULT_MACRO, _CITE, "|".join(_STRUCTURAL)):
        for begin, _, end, _ in list(_arguments(prose, names)):     # options included: \citep[p.~5]{key}
            prose = _blank(prose, begin, end + 1)
    for option in _SYNTAX_OPTION.finditer(prose):                    # never printed: \newcommand{\x}[1], \\[2pt]
        option_start, option_end = option.span(1) if option.group(1) else option.span(2)
        prose = _blank(prose, option_start, option_end)
    prose = re.sub(r"\\[A-Za-z]+\*?", lambda m: " " * len(m.group()), prose)       # command names
    for begin, end in spans:
        for hit in _DECIMAL.finditer(prose, begin, end):
            if hit.group("thousands"):
                continue
            found.append(Finding("M001", _line(prose, hit.start()), f"'{hit.group().strip()}' is written by "
                                 f"hand in a formula: a measured value goes through \\{RESULT_MACRO}"))
        prose = _blank(prose, begin, end)
    for hit in _NUMBER.finditer(prose):
        found.append(Finding("M001", _line(prose, hit.start()), f"'{hit.group()}' is written by hand: a number "
                             f"in the text goes through \\{RESULT_MACRO}"))
    return found


def lint(source: str, *, results: set[str] | frozenset[str] = frozenset(),
         citations: set[str] | frozenset[str] = frozenset(), keep_out: tuple[str, ...] | list[str] = (),
         require_ai_statement: bool = True) -> list[Finding]:
    """Check one LaTeX source. ``results`` and ``citations`` are the ids and keys that exist."""
    found: list[Finding] = []
    text, body_start = _unread(source)

    # Things that are found before their arguments are blanked.
    for begin, _, _, argument in _arguments(text, "input|include|subfile"):
        found.append(Finding("M007", _line(text, begin), f"'{argument.strip()}' is included: "
                                                         "this check does not see inside it"))
    for definition in re.finditer(r"\\(?:re)?newcommand\*?\s*\{?\\(\w+)|\\def\s*\\(\w+)|"
                                  r"\\DeclareRobustCommand\*?\s*\{?\\(\w+)", text):
        name = next(group for group in definition.groups() if group)
        if name == RESULT_MACRO or re.fullmatch(_CITE, name):
            found.append(Finding("M008", _line(text, definition.start()),
                                 f"\\{name} is defined again inside the text"))
    for begin, _, _, argument in _arguments(text, RESULT_MACRO):
        if argument.strip() not in results:
            found.append(Finding("M002", _line(text, begin), f"\\{RESULT_MACRO}{{{argument.strip()}}} names "
                                                             "no result that exists"))
    cited_at = []
    for begin, _, end, argument in _arguments(text, _CITE):
        cited_at.append((begin, end))
        for key in (part.strip() for part in argument.split(",")):
            if key and key not in citations:
                found.append(Finding("M003", _line(text, begin), f"citation key '{key}' is not in the "
                                                                 "verified set"))
    if require_ai_statement:
        statement = next(iter(_arguments(text, AI_MACRO)), None)
        first_section = re.search(r"\\section\*?(?![A-Za-z])", text)
        if statement is None or not statement[3].strip():
            found.append(Finding("M004", _line(text, body_start), "no statement of the use of AI tools "
                                                                 f"(\\{AI_MACRO}{{...}})"))
        elif first_section and statement[0] > first_section.start():
            found.append(Finding("M004", _line(text, statement[0]), "the statement of the use of AI tools "
                                                                    "comes after the first section"))

    # Quotations, before citations are blanked: a citation must be in the same sentence.
    # The ends of sentences and the citations are found once and searched by position, so the
    # check takes time in proportion to the text however many quotations it holds.
    stops = [(m.start(), m.end()) for m in _SENTENCE_END.finditer(text)]
    stop_starts, stop_ends = [begin for begin, _ in stops], [finish for _, finish in stops]
    cited_begins = sorted(begin for begin, _ in cited_at)
    for quote_start, quote_end, quoted in quotations(text):
        if _words(quoted) < 5:
            continue
        low, high = _sentence_around(quote_start, quote_end, text, stop_starts, stop_ends)
        first = bisect.bisect_left(cited_begins, low)
        if not (first < len(cited_begins) and cited_begins[first] < high):
            found.append(Finding("M006", _line(text, quote_start), "a quotation with no citation in its sentence"))

    for term in keep_out:
        for term_at in term_hits(text, term):          # in the text as printed: ties, breaks, commands
            found.append(Finding("M005", _line(text, term_at), f"'{term}' is on the keep-out list"))

    found += _numbers(text)
    unique = {(f.rule, f.line, f.message): f for f in found}
    return sorted(unique.values(), key=lambda f: (f.line, f.rule, f.message))
