"""Diebold-Mariano test for equal predictive accuracy of two forecasts.

Input: one loss per forecast origin for each model, same origins, same order.
For h-step-ahead forecasts the loss differential is at most (h-1)-dependent,
so the long-run variance uses autocovariances up to lag h-1. The
Harvey-Leybourne-Newbold small-sample correction is applied by default and
the statistic is compared with Student's t with n-1 degrees of freedom.

References: Diebold & Mariano (1995); Harvey, Leybourne & Newbold (1997).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .dist import norm_sf, t_sf


@dataclass(frozen=True)
class DMResult:
    statistic: float
    p_value: float
    alternative: str
    n: int
    h: int
    mean_difference: float
    long_run_variance: float
    variance_estimator: str
    small_sample_correction: bool
    reference_distribution: str

    def to_dict(self) -> dict:
        return asdict(self)


def diebold_mariano(
    loss_a,
    loss_b,
    *,
    h: int = 1,
    alternative: str = "two-sided",
    small_sample_correction: bool = True,
) -> DMResult:
    """Test H0: E[loss_a - loss_b] = 0.

    ``alternative``: 'two-sided', 'less' (model A has smaller loss) or 'greater'.
    """
    a = np.asarray(loss_a, dtype=np.float64)
    b = np.asarray(loss_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("loss series must be one-dimensional and aligned")
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError("alternative must be 'two-sided', 'less' or 'greater'")
    n = len(a)
    if h < 1 or n <= 2 * h:
        raise ValueError(f"need more than 2*h forecast origins (n={n}, h={h})")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("NaN or infinity in the loss series")
    d = a - b
    mean = float(d.mean())
    centered = d - mean
    gammas = [float(np.dot(centered[k:], centered[: n - k]) / n) for k in range(h)]
    variance = (gammas[0] + 2.0 * sum(gammas[1:])) / n
    estimator = "rectangular"
    if variance <= 0:
        # The rectangular kernel can go negative. Bartlett weights cannot.
        variance = (gammas[0] + 2.0 * sum((1.0 - k / h) * gammas[k] for k in range(1, h))) / n
        estimator = "bartlett"
    if variance <= 0:
        if mean == 0.0:
            return DMResult(0.0, 1.0, alternative, n, h, 0.0, 0.0, estimator, small_sample_correction, "none")
        raise ArithmeticError("loss differential has zero variance but non-zero mean")
    statistic = mean / math.sqrt(variance)
    # Each tail is computed directly. Taking 1 - (other tail) would lose every digit
    # of a very small p-value to cancellation.
    if small_sample_correction:
        statistic *= math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        upper, lower = t_sf(statistic, n - 1), t_sf(-statistic, n - 1)
        reference = f"t({n - 1})"
    else:
        upper, lower = norm_sf(statistic), norm_sf(-statistic)
        reference = "normal"
    if alternative == "two-sided":
        p_value = 2.0 * min(upper, lower)
    elif alternative == "greater":
        p_value = upper
    else:
        p_value = lower
    return DMResult(
        float(statistic), float(min(1.0, p_value)), alternative, n, h, mean, float(variance * n),
        estimator, small_sample_correction, reference,
    )
