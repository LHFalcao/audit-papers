"""Choose the statistical test from the design of the experiment.

The unit of analysis and the dependence between observations are checked
before any number is produced. Seeds and windows of one dataset are not
independent datasets and are refused as such.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dm import diebold_mariano
from .friedman import nemenyi

ALLOWED_TESTS = ("diebold_mariano", "friedman_nemenyi")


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
    models: tuple[str, ...]
    units: tuple[Unit, ...]
    paired: bool
    horizon: int | None = None
    warnings: list[str] = field(default_factory=list, compare=False)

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
        if len(design.models) > 10:
            raise DesignError("Nemenyi critical values are tabulated for at most 10 models")
        if len(design.units) < 10:
            design.warnings.append(
                "fewer than 10 datasets: the chi-square approximation is rough; read the result with care"
            )
        return "friedman_nemenyi"

    raise DesignError(
        f"units of kind '{kind}' are not independent observations. Seeds and windows of one "
        "dataset describe variability; they do not support a significance test across datasets."
    )


def run(design: Design, data, *, alpha: float = 0.05, loss_higher_is_better: bool = False) -> dict:
    """Run the test the design allows. ``data`` is:

    diebold_mariano   -> {"model_a": losses per origin, "model_b": losses per origin}
    friedman_nemenyi  -> matrix [datasets x models] in the order of ``design.models``
    """
    test = choose_test(design)
    if test == "diebold_mariano":
        a, b = design.models
        # The design first: losses that are not one per declared origin are not this design's test.
        if len(data[a]) != len(design.units):
            raise DesignError("one loss per declared forecast origin is required")
        result = diebold_mariano(data[a], data[b], h=design.horizon)
        return {"test": test, "alpha": alpha, "design": design.to_dict(), "warnings": design.warnings,
                "result": result.to_dict(), "reject_h0": bool(result.p_value < alpha)}
    scores = np.asarray(data, dtype=np.float64)
    if scores.shape != (len(design.units), len(design.models)):
        raise DesignError("score matrix must be units x models")
    result = nemenyi(scores, list(design.models), alpha=alpha, higher_is_better=loss_higher_is_better)
    return {"test": test, "alpha": alpha, "design": design.to_dict(), "warnings": design.warnings,
            "result": result, "reject_h0": bool(result["friedman"]["p_f"] < alpha)}
