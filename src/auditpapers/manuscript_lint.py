"""Checks on the LaTeX text of a manuscript: no number, citation or quotation without its evidence.

The text of an article may hold a number only through the result macro, `\\res{<id>}`,
whose id names a record the build fills in; a citation only with a key that was verified;
a quotation only next to its citation. The check reads the text and knows nothing else:
it is given the ids and keys that exist and says where the text steps outside them.

Rules
  M001  a number written by hand in the text (a standalone number in prose; in mathematics
        only a decimal or a percentage: indices and small integers are notation)
  M002  `\\res{...}` with an id that does not exist
  M003  a citation key that is not in the verified set
  M004  no statement of the use of AI tools before the first section (`\\aiuse{...}`)
  M005  a term of the keep-out list
  M006  a quotation of five words or more with no citation in the same sentence
  M007  `\\input` or `\\include`: the included file is not seen by this check
  M008  the result or citation macro is defined again inside the text

Names that carry digits (ETTh1, T4, H1) are names, not numbers. The preamble, comments,
verbatim blocks and the arguments of structural commands (labels, references, file names,
lengths) are not text. This is a filter for mistakes, not a proof: a number spelled in
words, or smuggled through a new macro of the author's, passes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

RESULT_MACRO = "res"
AI_MACRO = "aiuse"
_CITE = r"(?:cite|citep|citet|citealp|citeauthor|citeyear|parencite|textcite|autocite)"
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
_DECIMAL = re.compile(r"\d+\.\d+|\d+\s*\\%|(?<![A-Za-z0-9_.])\.\d+")
_SENTENCE_END = re.compile(r"[.!?](?:\s|$)|\n\s*\n")


@dataclass(frozen=True)
class Finding:
    rule: str
    line: int
    message: str

    def to_dict(self) -> dict:
        return {"rule": self.rule, "line": self.line, "message": self.message}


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


def lint(source: str, *, results: set[str] | frozenset[str] = frozenset(),
         citations: set[str] | frozenset[str] = frozenset(), keep_out: tuple[str, ...] | list[str] = (),
         require_ai_statement: bool = True) -> list[Finding]:
    """Check one LaTeX source. ``results`` and ``citations`` are the ids and keys that exist."""
    found: list[Finding] = []
    text = _strip_comments(source)
    start = text.find(r"\begin{document}")
    body_start = start + len(r"\begin{document}") if start >= 0 else 0
    if start >= 0:
        text = _blank(text, 0, body_start)
    finish = text.find(r"\end{document}")
    if finish >= 0:
        text = _blank(text, finish, len(text))
    for name in _VERBATIM:
        for block in re.finditer(r"\\begin\{" + name + r"\}.*?\\end\{" + name + r"\}", text, re.DOTALL):
            text = _blank(text, block.start(), block.end())
    for inline in re.finditer(r"\\verb(.).*?\1", text):
        text = _blank(text, inline.start(), inline.end())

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
    for quote in re.finditer(r"``(.+?)''|\\enquote\{(.+?)\}|\"([^\"\n]{12,})\"", text, re.DOTALL):
        words = (quote.group(1) or quote.group(2) or quote.group(3)).split()
        if len(words) < 5:
            continue
        before = [m.end() for m in _SENTENCE_END.finditer(text, 0, quote.start())]
        after = _SENTENCE_END.search(text, quote.end())
        low, high = (before[-1] if before else 0), (after.end() if after else len(text))
        if not any(low <= begin < high for begin, _ in cited_at):
            found.append(Finding("M006", _line(text, quote.start()), "a quotation with no citation in its "
                                                                     "sentence"))

    for term in keep_out:
        pattern = r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])"
        for hit in re.finditer(pattern, text, re.IGNORECASE):
            found.append(Finding("M005", _line(text, hit.start()), f"'{term}' is on the keep-out list"))

    # Numbers. Blank what is not prose, then look at prose and at mathematics separately.
    prose = text
    spans = _math_spans(text)
    for names in (RESULT_MACRO, _CITE, "|".join(_STRUCTURAL)):
        for begin, _, end, _ in list(_arguments(prose, names)):
            prose = _blank(prose, begin, end + 1)
    prose = re.sub(r"\\[A-Za-z]+\*?", lambda m: " " * len(m.group()), prose)       # command names
    prose = re.sub(r"\[[^\]\n]{0,40}\]", lambda m: " " * len(m.group()), prose)   # short optional arguments
    for begin, end in spans:
        for hit in _DECIMAL.finditer(prose, begin, end):
            found.append(Finding("M001", _line(prose, hit.start()), f"'{hit.group().strip()}' is written by "
                                 f"hand in a formula: a measured value goes through \\{RESULT_MACRO}"))
        prose = _blank(prose, begin, end)
    for hit in _NUMBER.finditer(prose):
        found.append(Finding("M001", _line(prose, hit.start()), f"'{hit.group()}' is written by hand: a number "
                             f"in the text goes through \\{RESULT_MACRO}"))
    unique = {(f.rule, f.line, f.message): f for f in found}
    return sorted(unique.values(), key=lambda f: (f.line, f.rule, f.message))


def verdict(findings: list[Finding]) -> str:
    """'fail' when anything was found: every rule here guards a factual statement."""
    return "fail" if findings else "pass"
