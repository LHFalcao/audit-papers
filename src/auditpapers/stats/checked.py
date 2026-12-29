"""What SciPy computes for the tests, checked against the project's own code (ADR-042).

SciPy computes what it offers: the normal, Student t, chi-square and F tails a test refers
its statistic to, and the Friedman statistic. The project's own functions (`dist.py`,
standard library only, and the arithmetic of `friedman.py`) compute the same number beside
it, and a disagreement stops the test with `Disagreement` instead of printing either number.
Diebold-Mariano and Nemenyi stay own code: SciPy 1.18.1 has neither (its `scipy.stats`
offers `friedmanchisquare`, `tukey_hsd` and `dunnett`, no Nemenyi). The ADR applies from the
study of sprint 4 on; the signed pilot keeps the numbers it printed, and nothing here
recomputes a recorded test (a new run of the pilot command would get SciPy's tails, which
differ from the own ones by less than 1e-12 relative at the pilot's sizes: measured 5e-13
at t = 7.58 with 2,784 degrees of freedom).

Two numbers agree when they differ by at most `RELATIVE` of the larger, or both are below
`FLOOR`. Measured against SciPy 1.18.1, the own tails agree to 1e-12 or better in the tails;
the own t tail loses digits near t = 0 when the degrees of freedom are large (it rounds
df / (df + t^2) to 1: 2.2e-6 relative at df 67,112, 6.9e-5 at df 1e8), and the own F tail
near 1 (1e-8). Below the smallest normal double SciPy gives 0 where the own code gives a
subnormal number, hence the floor. A difference of 1e-4 of a p-value changes no printed
digit that matters and no decision.

SciPy is imported at the first call, so that only the statistical tests need it. Without it they stop
with an ImportError that names ADR-042, never with a number from the own code alone.

STATUS: tested in tests/test_stats.py against SciPy 1.18.1, including a disagreement on
either side (each mocked) and an import of SciPy that fails (mocked). Not run on a machine
without SciPy.

The figures above were measured at SciPy 1.18.1, the version uv.lock gives from Python 3.12 on.
The lock gives 1.15.3 on Python 3.10, where the hosted CI also runs tests/test_stats.py, and
1.17.1 on Python 3.11, which no job runs; the measured gaps were not measured again on those two.
"""

from __future__ import annotations

from . import dist

RELATIVE = 1e-4
FLOOR = 1e-300


class Disagreement(ArithmeticError):
    """SciPy and the project's own code give two different numbers for the same quantity."""


def scipy_stats():
    """`scipy.stats`, or an ImportError that says why the tests need it."""
    try:
        from scipy import stats
    except ImportError as error:
        raise ImportError(
            "SciPy computes the distributions of the statistical tests (ADR-042) and cannot be "
            "imported here: install the project's dependencies") from error
    return stats


def agree(scipy_value: float, own: float, *, scale: float = 0.0) -> bool:
    """Within `RELATIVE` of the larger of the two (and of ``scale``), or both below `FLOOR`."""
    if scipy_value == own:
        return True
    larger = max(abs(scipy_value), abs(own))
    return larger < FLOOR or abs(scipy_value - own) <= RELATIVE * max(larger, scale)


def confirm(name: str, arguments: tuple, scipy_value, own: float, *, scale: float = 0.0) -> float:
    """SciPy's number, once the own code gave the same. ``scale`` is for a statistic that can be 0:
    the Friedman chi-square is compared on the scale of a chi-square variable, at least 1."""
    scipy_value = float(scipy_value)
    if not agree(scipy_value, own, scale=scale):
        shown = ", ".join(repr(value) for value in arguments)
        raise Disagreement(
            f"SciPy and the project's own code disagree on {name}({shown}): {scipy_value!r} against "
            f"{own!r} (ADR-042: the test is not computed)")
    return scipy_value


def norm_sf(x: float) -> float:
    """P(Z > x) for the standard normal."""
    return confirm("norm_sf", (x,), scipy_stats().norm.sf(x), dist.norm_sf(x))


def t_sf(t: float, df: float) -> float:
    """P(T > t) for Student's t with ``df`` degrees of freedom."""
    return confirm("t_sf", (t, df), scipy_stats().t.sf(t, df), dist.t_sf(t, df))


def chi2_sf(x: float, df: float) -> float:
    """P(X > x) for the chi-square with ``df`` degrees of freedom."""
    return confirm("chi2_sf", (x, df), scipy_stats().chi2.sf(x, df), dist.chi2_sf(x, df))


def f_sf(f: float, d1: float, d2: float) -> float:
    """P(F > f) for the F distribution with ``d1`` and ``d2`` degrees of freedom."""
    return confirm("f_sf", (f, d1, d2), scipy_stats().f.sf(f, d1, d2), dist.f_sf(f, d1, d2))
