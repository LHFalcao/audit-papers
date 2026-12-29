"""Diebold-Mariano test for equal predictive accuracy of two forecasts.

Input: one loss per forecast origin for each model, same origins, same order.
For h-step-ahead forecasts the loss differential is at most (h-1)-dependent,
so the long-run variance uses autocovariances up to lag h-1. The
Harvey-Leybourne-Newbold small-sample correction is applied by default and
the statistic is compared with Student's t with n-1 degrees of freedom. The
tails are SciPy's, checked against the project's own functions (ADR-042,
`checked.py`); the statistic is own code, as SciPy has no such test.

Calibration (numerics-P1, the remedy is the owner's to choose). With origins one
row apart and h = H, the estimate of the long-run variance is noisy when (h-1)/n
is not small, and the test rejects a true null too often. Under a null with
exactly the dependence it assumes, on the ETTh1 test range, the rate of p < 0.05
two-sided is 0.054 at (h-1)/n = 0.008 (H = 24), 0.066 at 0.034 (H = 96), 0.116
at 0.132 (H = 336) and 0.213 at 0.333 (H = 720); one-sided about 0.08 and 0.13
at the last two. It grows as the level shrinks: p < 1e-4 turns up 1.9, 9.5, 143
and 700 times as often as it should at these four horizons, and at H = 336 one
null replicate in 150 gives p < 1e-6. These figures come from a vectorised copy
of this function, tests/test_numerics_dm_calibration.py, which prints them when
run as a script (100,000 replicates at H = 24 and 336, 400,000 at 96, 50,000 at
720). A ratio is a count of rejections over its expected count: the 1.9 at H = 24
rests on about 19 rejections and is uncertain by about a quarter of itself, the
others by a few percent. At those sizes a p-value of this test is
smaller than the probability it names, and the smaller, the more so. The suite
checks the 5% rate at H = 24 and H = 336 (tests/test_stats.py) and the 5% rate
and the p < 1e-3 count at H = 96 (tests/test_numerics_dm_calibration.py).

References: Diebold & Mariano (1995); Harvey, Leybourne & Newbold (1997).

STATUS: tested (tests/test_stats.py) against an exact rational-arithmetic
reference (n 8 to 60, h up to n/2, both estimators, with and without the
correction, three alternatives), hand values with the correction and with the
Bartlett fallback, a reference at the sizes of a study on ETTh1, its rejection
rate under a null at H = 24 and H = 336, and losses that are equal, differ by a
constant (judged at each origin, numerics-R3), or are too large or too small
for binary64, and a statistic that does not move when losses near 0.5 are
multiplied by factors from 1e-160 to 1e155 (numerics-R4). Not tested against a
published worked example: none is in the repository.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .checked import norm_sf, t_sf

# How far apart two losses may be and still count as equal up to rounding: a few units in the
# last place of the larger of the two losses at the same origin. A constant difference built by
# adding a constant to a varying loss stays within 2 eps of the larger loss at each origin; two
# models whose losses differ by 1e-6 near 0.4 are 1e10 times further apart than this, and are tested.
_ROUNDING = 4.0 * float(np.finfo(np.float64).eps)


class DegenerateDifferential(ArithmeticError, ValueError):
    """The loss differential allows no test: it is constant, or its variance is not representable.

    An ArithmeticError, as this refusal always was, and a ValueError, as a refused input is: a
    caller that catches either one records that the test could not be computed, and why.
    """


def _largest(a: np.ndarray, b: np.ndarray) -> float:
    return float(max(np.abs(a).max(), np.abs(b).max()))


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

    Rounding is judged at each origin, within a few units in the last place of the larger of
    its two losses. Two series equal up to rounding give statistic 0 and p = 1. A difference
    that is constant up to rounding and not zero has no variance to test against: it raises
    `DegenerateDifferential`, whatever the constant. The arithmetic runs on the differential
    divided by a power of two, so the statistic does not depend on the scale of the losses;
    only a long-run variance that cannot be recorded in binary64 (a differential of the order
    of 1e154 or more, or 1e-161 or less) raises `DegenerateDifferential` too.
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
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        d = a - b
        if not np.isfinite(d).all():
            raise DegenerateDifferential(
                f"the loss differential is not finite: the losses (largest {_largest(a, b):.3g}) are too large "
                "for binary64")
        # Rounding is judged at each origin, on the scale of that origin's losses: one origin where both
        # models blow up alike must not hide a difference at the others (numerics-R3).
        slack = _ROUNDING * np.maximum(np.abs(a), np.abs(b))
        if bool(np.all(np.abs(d) <= slack)):
            # The two series agree up to rounding: there is no difference to test.
            return DMResult(
                statistic=0.0, p_value=1.0, alternative=alternative, n=n, h=h,
                mean_difference=float(d.mean()), long_run_variance=0.0, variance_estimator="none",
                small_sample_correction=small_sample_correction, reference_distribution="none")
        if float(np.max(d - slack)) <= float(np.min(d + slack)):
            # One value lies within rounding of the differential at every origin: it is constant.
            raise DegenerateDifferential(
                f"the loss differential is constant ({float(d.mean()):.6g} at every origin, up to rounding): "
                "it has no variance to test against")
        # The arithmetic runs on the differential divided by a power of two, so that its largest value is
        # near 1: no product overflows or falls into the subnormal range, and the statistic does not
        # depend on the scale of the losses. Dividing by a power of two is exact, so at ordinary scales
        # every number is the one the unscaled arithmetic gives, to the bit (numerics-R4).
        exponent = math.frexp(float(np.abs(d).max()))[1]
        d = np.ldexp(d, -exponent)
        # Both quantities below are in units of 2**exponent (the variance in units of 2**(2*exponent)),
        # and the second is the variance of the mean: the long-run variance divided by n. The statistic
        # is their ratio, so it needs no scaling back; the two recorded fields are scaled back below.
        scaled_mean = float(d.mean())
        centered = d - scaled_mean
        gammas = [float(np.dot(centered[k:], centered[: n - k]) / n) for k in range(h)]
        scaled_variance_of_mean = (gammas[0] + 2.0 * sum(gammas[1:])) / n
        estimator = "rectangular"
        if scaled_variance_of_mean <= 0:
            # The rectangular kernel can go negative. Bartlett weights cannot.
            scaled_variance_of_mean = (gammas[0] + 2.0 * sum((1.0 - k / h) * gammas[k] for k in range(1, h))) / n
            estimator = "bartlett"
    if not scaled_variance_of_mean > 0:
        raise DegenerateDifferential(
            "the long-run variance of the loss differential is not positive in binary64, although the "
            "differential is not constant")
    mean_difference = math.ldexp(scaled_mean, exponent)
    try:
        long_run_variance = math.ldexp(scaled_variance_of_mean * n, 2 * exponent)
    except OverflowError:
        long_run_variance = math.inf
    if not math.isfinite(long_run_variance):
        raise DegenerateDifferential(
            f"the long-run variance of the loss differential cannot be recorded: the losses (largest "
            f"{_largest(a, b):.3g}) are too large for binary64")
    if long_run_variance == 0.0:
        raise DegenerateDifferential(
            f"the long-run variance of the loss differential underflows to zero although the differential is "
            f"not constant: the losses (largest {_largest(a, b):.3g}) are too small for binary64")
    statistic = scaled_mean / math.sqrt(scaled_variance_of_mean)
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
        statistic=float(statistic), p_value=float(min(1.0, p_value)), alternative=alternative, n=n, h=h,
        mean_difference=mean_difference, long_run_variance=long_run_variance, variance_estimator=estimator,
        small_sample_correction=small_sample_correction, reference_distribution=reference,
    )
