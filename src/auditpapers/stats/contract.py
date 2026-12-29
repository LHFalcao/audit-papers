"""Choose the statistical test from the design of the experiment.

The unit of analysis and the dependence between observations are checked
before any number is produced. Seeds and windows of one dataset are not
independent datasets and are refused as such.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dm import diebold_mariano
from .friedman import MAX_MODELS, nemenyi


class DesignError(ValueError):
    """The design does not support a valid test."""


@dataclass(frozen=True)
class Unit:
    """One observation of the analysis. ``dataset`` is where it comes from."""

    id: str
    dataset: str
    kind: str  # forecast_origin | dataset | seed | window


@dataclass(frozen=True)
class Design:
    """What the experiment compares: the models, the units of analysis, whether they are paired, and
    the forecast horizon (needed by Diebold-Mariano only)."""

    models: tuple[str, ...]
    units: tuple[Unit, ...]
    paired: bool
    horizon: int | None = None

    def to_dict(self) -> dict:
        kinds = sorted({u.kind for u in self.units})
        return {
            "models": list(self.models),
            "n_units": len(self.units),
            "unit_kinds": kinds,
            "datasets": sorted({u.dataset for u in self.units}),
            "paired": self.paired,
            "horizon": self.horizon,
        }


def choose_test(design: Design) -> str:
    """The name of the test the design allows: "diebold_mariano" or "friedman_nemenyi".

    Refuses with `DesignError`: fewer than two distinct models, no units, unpaired models, mixed
    kinds of unit, forecast origins from several datasets or without a horizon, several units of one
    dataset, fewer than 5 datasets, more models than Nemenyi tabulates, and units that are seeds or
    windows (not independent observations).
    """
    if len(set(design.models)) != len(design.models) or len(design.models) < 2:
        raise DesignError("need at least two distinct models")
    if not design.units:
        raise DesignError("no units of analysis")
    if not design.paired:
        raise DesignError("both tests compare models on the same units; the design must be paired")
    kinds = {u.kind for u in design.units}
    datasets = {u.dataset for u in design.units}
    if len(kinds) != 1:
        raise DesignError(f"mixed units of analysis: {sorted(kinds)}")
    kind = next(iter(kinds))

    if kind == "forecast_origin":
        if len(design.models) != 2:
            raise DesignError("Diebold-Mariano compares exactly two forecasts on one series")
        if len(datasets) != 1:
            raise DesignError("forecast origins from different datasets cannot be pooled into one series")
        if not design.horizon or design.horizon < 1:
            raise DesignError("the forecast horizon is needed to model the dependence between origins")
        return "diebold_mariano"

    if kind == "dataset":
        if len(datasets) != len(design.units):
            raise DesignError(
                "several units come from the same dataset; seeds and windows of one dataset "
                "are not independent datasets"
            )
        if len(design.units) < 5:
            raise DesignError("Friedman needs at least 5 independent datasets to be meaningful")
        if len(design.models) > MAX_MODELS:
            raise DesignError(f"Nemenyi critical values are tabulated for at most {MAX_MODELS} models")
        return "friedman_nemenyi"

    raise DesignError(
        f"units of kind '{kind}' are not independent observations. Seeds and windows of one "
        "dataset describe variability; they do not support a significance test across datasets."
    )


def _cautions(design: Design) -> list[str]:
    """What a reader of a valid test's result should know: Friedman on fewer than 10 datasets."""
    if {u.kind for u in design.units} == {"dataset"} and len(design.units) < 10:
        return ["fewer than 10 datasets: the chi-square approximation is rough; read the result with care"]
    return []


def run(design: Design, data, *, alpha: float = 0.05, higher_is_better: bool = False,
        alternative: str = "two-sided") -> dict:
    """Run the test the design allows. ``data`` is:

    diebold_mariano   -> {design.models[0]: losses per origin, design.models[1]: losses per origin}
    friedman_nemenyi  -> matrix [datasets x models] in the order of ``design.models``

    ``higher_is_better`` is the direction of the Friedman scores; Diebold-Mariano reads losses and
    ignores it. Friedman takes ``alpha`` 0.05 or 0.10 (the Nemenyi table holds those two).
    ``alternative`` is the side of a Diebold-Mariano test ('two-sided', 'less': the first model has the
    smaller loss, 'greater'); Friedman has no side, so any other than 'two-sided' is refused with it.
    """
    test = choose_test(design)
    if test == "diebold_mariano":
        a, b = design.models
        # The design first: losses that are not one per declared origin are not this design's test.
        if len(data[a]) != len(design.units):
            raise DesignError("one loss per declared forecast origin is required")
        result = diebold_mariano(data[a], data[b], h=design.horizon, alternative=alternative)
        return {"test": test, "alpha": alpha, "design": design.to_dict(), "warnings": _cautions(design),
                "result": result.to_dict(), "reject_h0": bool(result.p_value < alpha)}
    if alternative != "two-sided":
        raise DesignError(f"the Friedman test has no side: the alternative '{alternative}' is not tested by it")
    scores = np.asarray(data, dtype=np.float64)
    if scores.shape != (len(design.units), len(design.models)):
        raise DesignError("score matrix must be units x models")
    result = nemenyi(scores, list(design.models), alpha=alpha, higher_is_better=higher_is_better)
    return {"test": test, "alpha": alpha, "design": design.to_dict(), "warnings": _cautions(design),
            "result": result, "reject_h0": bool(result["friedman"]["p_f"] < alpha)}
