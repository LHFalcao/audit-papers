"""The self-containment check on the text of a claim: it must read correctly without its source.

A claim goes to gate 4, and later into a manuscript, away from the table, the cell and the
paragraph it was written beside. The check reads the text and is told what the database knows
of the claim (the model, dataset and horizon of its cell, the metrics of its evidence); it
says where the text leans on something that is not in it.

Rules
  C000  the text is empty
  C001  a reference to something outside the text ("as shown above", "see Table 2",
        "the former", "the aforementioned")
  C002  the text opens with a pronoun or demonstrative that has nothing before it, also in a
        contraction ("It's", "That's")
  C003  the model, the dataset or the horizon of the claim's cell is not named in the text
        (asked only for what is known of the claim). A name counts only whole and with its
        case: "DLinear" does not name Linear, "ETTh12" does not name ETTh1
  C004  a measurement (a decimal or a percentage) and no metric named anywhere in the text;
        when the metrics of the claim's evidence are known, one of those is the name looked for

This is a filter for mistakes, not a proof. The patterns are English; a claim that leans on
its context in other words passes, and C004 asks for a metric somewhere in the text, not
beside each number.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

# Metric names looked for when the claim's own metrics are not known.
METRICS = ("mse", "mae", "rmse", "mape", "smape", "mase", "accuracy", "error", "loss")

_OUTSIDE = re.compile(
    r"\bas (?:noted|shown|described|mentioned|discussed|stated|seen|said)\b[^.;]*"
    r"|\b(?:table|figure|fig\.|section|appendix|equation|eq\.)\s*\d+"
    r"|\bthe (?:table|figure|section|paragraph|equation|results?|numbers?|values?) (?:above|below)\b"
    r"|\b(?:shown|given|listed|described|mentioned|noted) (?:above|below|earlier|previously)\b"
    r"|\bthe (?:previous|preceding|following|next) (?:section|table|figure|paragraph)\b"
    r"|\bthe (?:former|latter)\b"
    r"|\b(?:aforementioned|above-mentioned)\b",
    re.IGNORECASE)
# Case-sensitive on purpose: a claim is expected to open with a capital, as every text the code
# writes does, and a lower-case opening ("this beats ...") is not looked for.
_OPENING = re.compile(r"\s*(It|Its|This|These|They|Their|Them|That|Those|Such|He|She)\b")
# The percentage comes first, so that "2.5%" is quoted with its sign and not as the decimal 2.5.
_MEASUREMENT = re.compile(r"\d+(?:\.\d+)?\s?%|\d+\.\d+")


@dataclass(frozen=True)
class Finding:
    """One finding: its rule, a sentence for the owner, and the words of the text it points at (empty
    when the finding is of something missing)."""

    rule: str
    message: str
    excerpt: str


def _named(word: str, text: str, *, any_case: bool = True) -> bool:
    """Is ``word`` in the text whole, not inside a longer name or word?"""
    flags = re.IGNORECASE if any_case else 0
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])", text, flags) is not None


def check(text: str, *, model: str | None = None, dataset: str | None = None, horizon: int | None = None,
          metrics: Iterable[str] | None = None) -> list[Finding]:
    """The findings on one claim, in the order of the rules. An empty list: nothing was found."""
    if not text or not text.strip():
        return [Finding("C000", "the claim has no text", "")]
    found = [Finding("C001", f"refers to something outside the text: '{match.group(0).strip()}'",
                     match.group(0).strip()) for match in _OUTSIDE.finditer(text)]
    opening = _OPENING.match(text)
    if opening:
        found.append(Finding("C002", f"opens with '{opening.group(1)}', which has nothing before it to stand for",
                             opening.group(1)))
    known = (("model", model), ("dataset", dataset))
    for what, name in known:
        if name and not _named(name, text, any_case=False):
            found.append(Finding("C003", f"does not name the {what} '{name}' of its cell", ""))
    # The horizon counts whole: no letter, digit or dot before it ("ETTh1" does not name horizon 1),
    # and no digit after it, alone or after a dot ("96-step" and "96." at a sentence end do name 96).
    if horizon is not None and not re.search(rf"(?<![A-Za-z0-9.]){int(horizon)}(?![\d.]\d|\d)", text):
        found.append(Finding("C003", f"does not name the horizon {int(horizon)} of its cell", ""))
    measurement = _MEASUREMENT.search(text)
    names = [name for name in (metrics or []) if name] or list(METRICS)
    if measurement and not any(_named(name, text) for name in names):
        asked = ", ".join(names) if metrics else "a metric"
        found.append(Finding("C004", f"gives the number {measurement.group(0)} and names no metric ({asked})",
                             measurement.group(0)))
    return found
