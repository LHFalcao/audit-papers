"""What the LaTeX of one statement of a manuscript may hold (ADR-060).

A statement is a sentence of an article, kept as a record. Its text is read here before it is
recorded, and again by the build, so that what the build's check (`manuscript_lint`, P-60)
reads is what TeX will print:

- a result is written `\\res{<key>}`, exactly so: no space, no star, no optional argument;
- a citation is written with one of the citation commands of natbib, `\\cite`, `\\citep`,
  `\\citet`, `\\citealp`, `\\citeauthor` or `\\citeyear`, with up to two optional arguments and
  no space: `\\citep[see][p.~3]{key, other}`. An optional argument holds words, or a page,
  section, table or figure locator; no other number;
- other commands come from a closed list: type style and emphasis, references to labels, a
  footnote, accents and escaped characters, spacing, and inside `$...$` the usual symbols of
  mathematics.

Anything else is refused: an environment, a definition, an included file, the end of the
document, a comment, a line or paragraph break, a command the check does not read (a
`\\footcite`, a `\\url`, a `\\char`), `^^` notation, unbalanced braces or dollars. The list is
closed on purpose: a number can reach the printed text through a command no check knows, and a
statement has no need of one.

`read` returns the keys a statement uses and what is wrong with it; it writes nothing.

The module also holds how the value of a record is printed (`format_value`): a statement is
bound to a record only if its value can be printed truthfully (`manuscript.record_problem`), and
the build prints it with the same rule (`manuscript_build`). It reads no record.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from math import floor, isfinite, log10

RESULT = "res"
# The citation commands the build supports (natbib), all read by the manuscript check.
CITE = ("cite", "citep", "citet", "citealp", "citeauthor", "citeyear")
KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,62}")

_TEXT = frozenset({
    # Emphasis and type style.
    "emph", "textit", "textbf", "textsc", "texttt", "textsf", "textrm", "textup", "textsl", "textnormal",
    "underline",
    "footnote",
    # Dashes, quotes and dots by name.
    "ldots", "dots", "textendash", "textemdash", "textquoteleft", "textquoteright", "textquotedblleft",
    "textquotedblright",
    # Accents and letters given by command.
    "u", "v", "H", "c", "d", "b", "t", "r", "k", "i", "j", "o", "O", "l", "L", "ss", "ae", "AE", "oe", "OE",
    "aa", "AA",
    "LaTeX", "TeX",
})
_MATH = frozenset({
    "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta", "vartheta", "iota",
    "kappa", "lambda", "mu", "nu", "xi", "pi", "varpi", "rho", "varrho", "sigma", "varsigma", "tau", "upsilon",
    "phi", "varphi", "chi", "psi", "omega", "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma",
    "Upsilon", "Phi", "Psi", "Omega",
    "times", "cdot", "pm", "mp", "div", "ast", "star", "circ", "bullet", "leq", "le", "geq", "ge", "neq", "ne",
    "approx", "sim", "simeq", "equiv", "propto", "ll", "gg", "in", "notin", "subset", "subseteq", "supset",
    "supseteq", "cup", "cap", "setminus", "emptyset", "forall", "exists", "neg", "land", "lor", "to",
    "rightarrow", "leftarrow", "Rightarrow", "Leftarrow", "leftrightarrow", "mapsto", "infty", "partial",
    "nabla", "sum", "prod", "int", "lim", "limsup", "liminf", "sup", "inf", "max", "min", "arg", "log", "ln",
    "exp", "sin", "cos", "tan", "det", "dim", "mathrm", "mathbf", "mathit", "mathcal", "mathbb", "mathsf",
    "mathtt", "boldsymbol", "operatorname", "text", "frac", "dfrac", "tfrac", "sqrt", "hat", "widehat", "bar",
    "overline", "tilde", "widetilde", "vec", "dot", "ddot", "prime", "left", "right", "big", "Big", "bigl",
    "bigr", "Bigl", "Bigr", "lvert", "rvert", "lVert", "rVert", "mid", "vert", "Vert", "langle", "rangle",
    "lfloor", "rfloor", "lceil", "rceil", "ldots", "cdots", "vdots", "ddots", "dots", "quad", "qquad", "top",
    "intercal",
})
# References to labels: the number they print is LaTeX's, not the author's. The label is read
# whole, so that its characters are not taken for text.
_LABEL_COMMANDS = frozenset({"ref", "eqref", "autoref", "cref", "Cref", "pageref"})
# Commands that are not a citation of natbib but read like one: refused by name, so that the
# message says what to write instead.
_CITE_LIKE = re.compile(r"(?i)\w*cite\w*")
# Control symbols: escaped characters, accents and spacing.
_SYMBOLS_TEXT = frozenset("%&_#${}'`^\"~=., ;:!@/-")
_SYMBOLS_MATH = frozenset("%&_#${},;:!| ")
# What an optional argument of a citation may hold: words, or one locator with its number.
_PLAIN_NOTE = re.compile(r"[A-Za-z .,;:~()'\-]*")
_LOCATOR = re.compile(r"(?:(?:see|cf\.|e\.g\.,?)\s+)?(?:p|pp|ch|chap|sec|fig|tab|table|eq|app)\.?\s*~?\s*"
                      r"\d+(?:\s*(?:-|--|\u2013)\s*\d+)?", re.IGNORECASE)
_RESULT_FORM = re.compile(r"\\res\{([^{}\s]*)\}")
_CITE_FORM = re.compile(r"\\(" + "|".join(CITE) + r")((?:\[[^\[\]{}]*\]){0,2})\{([^{}]*)\}")
_REFERENCE_FORM = re.compile(r"\\(" + "|".join(sorted(_LABEL_COMMANDS)) + r")\{([A-Za-z0-9_.:\-]+)\}")


@dataclass
class Reading:
    """The keys a statement uses, each once and in the order of the text, and what is wrong."""

    results: list[str] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def keys(self) -> list[str]:
        return list(dict.fromkeys(self.results + self.cited))


def is_key(text: str) -> bool:
    return bool(KEY.fullmatch(text))


def _notes_problem(notes: str) -> str | None:
    for note in re.findall(r"\[([^\[\]]*)\]", notes):
        if _PLAIN_NOTE.fullmatch(note) or _LOCATOR.fullmatch(note.strip()):
            continue
        if any(char.isnumeric() for char in note):
            return (f"the note '[{note}]' of a citation holds a number that is not a page, section, table or "
                    "figure: a number reaches the text only through \\res")
        return (f"the note '[{note}]' of a citation holds a character a note may not hold (letters without "
                "accents, spaces and . , ; : ~ ( ) ' -)")
    return None


def read(text: str) -> Reading:
    """Read one statement: the result and citation keys it uses, and why it may not be recorded."""
    found = Reading()
    problems = found.problems
    if not text.strip():
        problems.append("the statement is empty")
        return found
    if "^^" in text:
        problems.append("'^^' writes a character by its code: a statement may not use it")
    if re.search(r"\n[ \t]*\n", text):
        problems.append("a statement is one paragraph: it may not hold a blank line")
    index, depth, math = 0, 0, False
    while index < len(text):
        char = text[index]
        if char == "\\":
            word = re.match(r"[A-Za-z]+", text[index + 1:])
            if word is None:
                symbol = text[index + 1] if index + 1 < len(text) else ""
                allowed = _SYMBOLS_MATH if math else _SYMBOLS_TEXT
                if symbol == "\\":
                    problems.append("'\\\\' breaks the line: a statement is one sentence or a few, in one paragraph")
                elif symbol and symbol in "()[]":
                    problems.append(f"'\\{symbol}' opens or closes mathematics: write inline mathematics "
                                    "between single dollar signs")
                elif not symbol or symbol not in allowed:
                    problems.append(f"'\\{symbol}' is not a command a statement may use")
                index += 2
                continue
            name = word.group()
            if name == RESULT:
                form = _RESULT_FORM.match(text, index)
                if form is None:
                    problems.append("a result is written \\res{<key>}, with no space, star or option")
                    index += 1 + len(name)
                    continue
                key = form.group(1)
                if not is_key(key):
                    problems.append(f"'{key}' is not a key a result can have")
                elif key not in found.results:
                    found.results.append(key)
                index = form.end()
                continue
            if name in CITE:
                form = _CITE_FORM.match(text, index)
                if form is None or form.group(1) != name:
                    problems.append(f"a citation is written \\{name}[...][...]{{<key>, ...}}, with no space and "
                                    "at most two notes")
                    index += 1 + len(name)
                    continue
                wrong = _notes_problem(form.group(2))
                if wrong:
                    problems.append(wrong)
                keys = [part.strip() for part in form.group(3).split(",")]
                if not all(keys):
                    problems.append(f"\\{name}{{{form.group(3)}}} has an empty key")
                for key in (key for key in keys if key):
                    if not is_key(key):
                        problems.append(f"'{key}' is not a key a citation can have")
                    elif key not in found.cited:
                        found.cited.append(key)
                index = form.end()
                continue
            if name in _LABEL_COMMANDS:
                form = _REFERENCE_FORM.match(text, index)
                if form is None or form.group(1) != name:
                    problems.append(f"a reference is written \\{name}{{<label>}}, with no space, and a label of "
                                    "letters, digits and _ . : -")
                    index += 1 + len(name)
                    continue
                index = form.end()
                continue
            allowed = (_MATH | _TEXT) if math else _TEXT
            if _CITE_LIKE.fullmatch(name):
                problems.append(f"\\{name} is not one of the citation commands the build supports "
                                f"({', '.join(CITE)})")
            elif name not in allowed:
                where = "in mathematics" if math else "in text"
                problems.append(f"\\{name} is not a command a statement may use {where}")
            index += 1 + len(name)
            continue
        if char == "%":
            problems.append("an unescaped % would hide the rest of the line from the reader: write \\%")
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                problems.append("a closing brace has no opening one")
                depth = 0
        elif char == "$":
            if text.startswith("$$", index):
                problems.append("displayed mathematics ($$) is not part of a statement")
                index += 2
                continue
            math = not math
        elif char in "#&":
            problems.append(f"an unescaped {char} is not text: write \\{char}")
        elif char in "_^" and not math:
            problems.append(f"'{char}' outside mathematics: write \\{char} or put it between dollar signs")
        index += 1
    if depth:
        problems.append("the braces of the statement are not balanced")
    if math:
        problems.append("a dollar sign opens mathematics that is never closed")
    found.problems = list(dict.fromkeys(problems))
    return found


# -- values ---------------------------------------------------------------------------------

# How many decimals a value keeps. Below the smallest or above the largest of FIXED, a value is
# written in scientific notation with SIGNIFICANT digits. A count, an alpha and a p-value have
# their own rules in format_value and are not in this table.
DECIMALS = {"metric": 3, "mean_difference": 3, "statistic": 2}
FIXED = (1e-4, 1e6)
SIGNIFICANT = 3


class Unprintable(ValueError):
    """A value that cannot be printed truthfully: the message says why."""


def _scientific(value: float, digits: int) -> str:
    mantissa, exponent = f"{value:.{digits - 1}e}".split("e")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}"


def format_value(value: float, field: str) -> str:
    """The LaTeX of one value, as the text prints it. ``field``: 'metric' or the number of a test.

    A value that cannot be printed truthfully (not finite; a p-value of exactly zero, which is
    below what the computation resolves; a count that is not whole) raises Unprintable.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise Unprintable(f"{value!r} is not a finite number")
    if field == "n":
        if float(value) != int(value) or value < 0:
            raise Unprintable(f"a count is a whole number, not {value}")
        return str(int(value))
    if field == "alpha":
        # As the protocol wrote it (0.05, 0.01), down to FIXED[0]; below, as a p-value that small is.
        return f"{value:g}" if value >= FIXED[0] else _scientific(value, 2)
    if field in ("p_value", "adjusted_p_value"):
        # Three decimals down to 0.001, and two significant digits below.
        if not 0 < value <= 1:
            raise Unprintable(f"a p-value of {value!r} cannot be printed truthfully: print the statistic instead")
        return f"{value:.3f}" if value >= 0.001 else _scientific(value, 2)
    if value == 0:
        return "0"
    if not FIXED[0] <= abs(value) < FIXED[1]:
        return _scientific(value, SIGNIFICANT)
    places = max(DECIMALS[field], SIGNIFICANT - 1 - floor(log10(abs(value))))
    return f"{value:.{places}f}"
