"""A results table built from metric rows, each number traceable to the rows it came from.

Input: one row per run and metric (cell, model, metric, seed, value, metric id, scale).
Output: for one metric, a grid of cells by models with the aggregate over the seeds, its
spread and the ids of the metric rows behind every number.

What it refuses, instead of deciding in silence: two rows for the same run and metric (a
rerun has to be chosen, not averaged in), values on different scales in one table, a
value that is not a number. What it shows, instead of hiding: a cell with no run is
printed as missing; a cell with fewer seeds than planned is marked and never takes part
in "best". The best model of a cell is the lowest (or highest) aggregate among complete
entries; models that print the same number at the digits shown are all marked.

A number is rounded once, from the stored value: half to even on the shortest decimal that
reads back as that float (its repr). The
text of a table depends only on the rows: the same rows give the same bytes.

The aggregate of one model's seeds is `center`. The judge of gate 4 reads the numbers of a
study through it, so that a claim, its table and the judge's arguments give the same number.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from decimal import ROUND_HALF_EVEN, Context, Decimal

from .hashing import sha256_json

AGGREGATES = ("mean_over_seeds", "median_over_seeds")


class TableError(ValueError):
    """The rows cannot make a table without a decision nobody has taken."""


@dataclass(frozen=True)
class Entry:
    cell: str
    model: str
    value: float
    n: int
    std: float | None            # sample standard deviation; None with fewer than two runs
    metric_ids: tuple[str, ...]
    missing_seeds: tuple[int, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.missing_seeds


@dataclass(frozen=True)
class Table:
    metric: str
    scale: str
    aggregate: str
    lower_is_better: bool
    cells: tuple[str, ...]
    models: tuple[str, ...]
    entries: dict[tuple[str, str], Entry] = field(default_factory=dict)

    def entry(self, cell: str, model: str) -> Entry | None:
        return self.entries.get((cell, model))

    @property
    def sha256(self) -> str:
        """Hash of every number in the table and of the rows each came from."""
        return sha256_json({
            "metric": self.metric, "scale": self.scale, "aggregate": self.aggregate,
            "entries": [[e.cell, e.model, repr(e.value), e.n, None if e.std is None else repr(e.std),
                         list(e.metric_ids), list(e.missing_seeds)]
                        for _, e in sorted(self.entries.items())]})


def _ordered(values) -> tuple:
    seen: dict = {}
    for value in values:
        seen.setdefault(value, None)
    return tuple(seen)


def center(values, aggregate: str = "mean_over_seeds") -> float:
    """The aggregate of one model's values over its seeds: the number a table prints for them.

    The judge of gate 4 reads a study's numbers through this function, so that a claim, its
    table and the judge's argument give the same number.
    """
    if aggregate not in AGGREGATES:
        raise TableError(f"unknown aggregate: {aggregate}")
    values = [float(value) for value in values]
    return math.fsum(values) / len(values) if aggregate == "mean_over_seeds" else statistics.median(values)


def spread(values) -> float | None:
    """The spread of one model's values over its seeds: the sample standard deviation (n - 1 in the
    denominator, as ADR-057 has it), the number a table prints after +/-. None with fewer than two."""
    values = [float(value) for value in values]
    return statistics.stdev(values) if len(values) > 1 else None


def build(rows: list[dict], metric: str, *, aggregate: str = "mean_over_seeds", lower_is_better: bool = True,
          planned: list[dict] | None = None) -> Table:
    """Aggregate the rows of one metric.

    ``planned`` lists the runs the design committed to, as ``{"cell", "model", "seed"}``
    (seed ``None`` for a deterministic model). With it, the grid has every planned cell
    and model, in the planned order, and an entry knows which seeds it lacks; a row that
    was never planned is refused. Without it, the grid is what the rows hold.
    """
    if aggregate not in AGGREGATES:
        raise TableError(f"unknown aggregate: {aggregate}")
    chosen = [row for row in rows if row["metric"] == metric]
    if not chosen:
        raise TableError(f"no row for the metric '{metric}'")
    scales = _ordered(row["scale"] for row in chosen)
    if len(scales) > 1:
        raise TableError(f"'{metric}' has rows on different scales: {', '.join(scales)}")
    groups: dict[tuple[str, str], dict] = {}
    for row in chosen:
        value = row["value"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise TableError(f"metric row {row['metric_id']} holds a value that is not a number")
        by_seed = groups.setdefault((row["cell"], row["model"]), {})
        if row["seed"] in by_seed:
            raise TableError(f"two rows of '{metric}' for {row['model']} on {row['cell']}, seed {row['seed']}: "
                             f"{by_seed[row['seed']]['metric_id']} and {row['metric_id']}")
        by_seed[row["seed"]] = row
    wanted: dict[tuple[str, str], list] = {}
    for run in planned or []:
        wanted.setdefault((run["cell"], run["model"]), []).append(run["seed"])
    if planned is not None:
        for (cell, model), by_seed in groups.items():
            extra = [seed for seed in by_seed if seed not in wanted.get((cell, model), [])]
            if extra:
                raise TableError(f"{model} on {cell} has a run that was not planned (seed {extra[0]})")
    keys = list(wanted) if planned is not None else list(groups)
    entries = {}
    for key in keys:
        by_seed = groups.get(key)
        if not by_seed:
            continue
        # A deterministic model has one run, of seed None. The sort key puts None after every
        # integer seed, so that None is never compared with one. None is never listed as a
        # missing seed: when that one run is absent there is no entry at all, and the cell is
        # printed as having no run.
        ordered = [by_seed[seed] for seed in sorted(by_seed, key=lambda seed: (seed is None, seed))]
        values = [float(row["value"]) for row in ordered]
        entries[key] = Entry(
            key[0], key[1], center(values, aggregate), len(values), spread(values),
            tuple(row["metric_id"] for row in ordered),
            tuple(sorted(seed for seed in wanted.get(key, []) if seed not in by_seed and seed is not None)))
    return Table(metric, scales[0], aggregate, lower_is_better, _ordered(key[0] for key in keys),
                 _ordered(key[1] for key in keys), entries)


# The largest finite float has 309 digits before the point. The default decimal context holds
# 28 digits, too few from 1e25 on at three decimals; a context of 309 + digits holds any float.
_FLOAT_INTEGER_DIGITS = 309


def shown(value: float, digits: int) -> str:
    """The value at ``digits`` decimals, rounded half to even on the shortest decimal that reads
    back as the float (its repr).

    Every finite float can be shown, however large: the long number is printed in full.
    """
    context = Context(prec=_FLOAT_INTEGER_DIGITS + max(digits, 1))
    return str(Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_EVEN,
                                                    context=context))


def best(table: Table, cell: str, digits: int) -> tuple[str, ...]:
    """The models to mark in a cell: complete entries that print the best number."""
    candidates = [entry for model in table.models
                  if (entry := table.entry(cell, model)) is not None and entry.complete]
    if len(candidates) < 2:
        return ()
    printed = {entry.model: Decimal(shown(entry.value, digits)) for entry in candidates}
    target = min(printed.values()) if table.lower_is_better else max(printed.values())
    return tuple(model for model, value in printed.items() if value == target)


def _text(table: Table, cell: str, model: str, digits: int, with_spread: bool) -> tuple[str, bool]:
    entry = table.entry(cell, model)
    if entry is None:
        return "", False
    text = shown(entry.value, digits)
    if with_spread and entry.std is not None:
        text += " +/- " + shown(entry.std, digits)
    return text, not entry.complete


def _notes(table: Table) -> list[str]:
    notes = []
    for (cell, model), entry in table.entries.items():
        if not entry.complete:
            notes.append(f"{model} on {cell}: {entry.n} run(s); seeds "
                         f"{', '.join(str(seed) for seed in entry.missing_seeds)} did not return")
    absent = [f"{model} on {cell}" for cell in table.cells for model in table.models
              if table.entry(cell, model) is None]
    if absent:
        notes.append("no run: " + "; ".join(absent))
    return notes


def to_markdown(table: Table, *, digits: int = 3, with_spread: bool = True) -> str:
    """The table as Markdown. `*` marks an entry with fewer runs than planned; `n/a` no run at all."""
    lines = ["| " + " | ".join(["cell", *table.models]) + " |", "|" + " --- |" * (len(table.models) + 1)]
    for cell in table.cells:
        marked = best(table, cell, digits)
        row = [cell]
        for model in table.models:
            text, partial = _text(table, cell, model, digits, with_spread)
            text = (f"**{text}**" if model in marked else text) + ("*" if partial else "") if text else "n/a"
            row.append(text)
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append(f"{table.metric} ({table.scale} scale), {table.aggregate.replace('_', ' ')}"
                 f"{', +/- sample standard deviation' if with_spread else ''}; best per cell in bold among complete "
                 f"entries. Table {table.sha256[:16]}.")
    lines += [f"* {note}" for note in _notes(table)]
    return "\n".join(lines) + "\n"


def to_latex(table: Table, *, digits: int = 3, with_spread: bool = True) -> str:
    """The table body as LaTeX (booktabs). `$^{*}$` marks fewer runs than planned; `--` no run."""
    def clean(text: str) -> str:
        return text.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    lines = [r"\begin{tabular}{l" + "c" * len(table.models) + "}", r"\toprule",
             " & ".join(["Cell", *[clean(model) for model in table.models]]) + r" \\", r"\midrule"]
    for cell in table.cells:
        marked = best(table, cell, digits)
        row = [clean(cell)]
        for model in table.models:
            text, partial = _text(table, cell, model, digits, with_spread)
            if not text:
                row.append("--")
                continue
            text = text.replace(" +/- ", r" $\pm$ ")
            text = r"\textbf{" + text + "}" if model in marked else text
            row.append(text + (r"$^{*}$" if partial else ""))
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", f"% table {table.sha256}"]
    lines += [f"% * {note}" for note in _notes(table)]
    return "\n".join(lines) + "\n"

