import math
import sys
import unittest
import warnings
from fractions import Fraction
from types import SimpleNamespace
from unittest import mock

import numpy as np
from _util import ROOT  # noqa: F401
from scipy import stats as scipy_stats

from auditpapers.stats import dist
from auditpapers.stats.contract import Design, DesignError, Unit, choose_test, run
from auditpapers.stats.dm import diebold_mariano
from auditpapers.stats.friedman import (
    friedman,
    friedman_from_mean_ranks,
    nemenyi,
    nemenyi_critical_difference,
    rank_rows,
)


class Distributions(unittest.TestCase):
    """Tail probabilities checked against standard table values."""

    def test_normal(self):
        self.assertAlmostEqual(dist.norm_sf(1.959964), 0.025, places=6)

    def test_student_t(self):
        self.assertAlmostEqual(2 * dist.t_sf(2.228, 10), 0.05, places=4)
        self.assertAlmostEqual(dist.t_sf(1.812, 10), 0.05, places=4)
        self.assertAlmostEqual(dist.t_sf(-1.812, 10), 0.95, places=4)
        self.assertAlmostEqual(2 * dist.t_sf(2.576, 1e6), 0.01, places=4)   # converges to the normal

    def test_chi_square(self):
        for x, df in ((3.841, 1), (7.815, 3), (18.307, 10), (43.773, 30)):
            self.assertAlmostEqual(dist.chi2_sf(x, df), 0.05, places=4)

    def test_f(self):
        self.assertAlmostEqual(dist.f_sf(4.965, 1, 10), 0.05, places=4)
        self.assertAlmostEqual(dist.f_sf(2.845, 3, 39), 0.05, places=3)

    def test_incomplete_beta_symmetry(self):
        self.assertAlmostEqual(dist.betainc(2.5, 4.0, 0.3) + dist.betainc(4.0, 2.5, 0.7), 1.0, places=12)

    def test_scipy_agreement(self):
        # SciPy is a dependency (ADR-042): this test no longer skips.
        for t, df in ((0.3, 5), (2.2, 17), (9.0, 200)):
            self.assertAlmostEqual(dist.t_sf(t, df), scipy_stats.t.sf(t, df), places=10)
        self.assertAlmostEqual(dist.chi2_sf(12.3, 7), scipy_stats.chi2.sf(12.3, 7), places=10)
        self.assertAlmostEqual(dist.f_sf(3.3, 4, 22), scipy_stats.f.sf(3.3, 4, 22), places=10)


def _relative(own: float, reference: float) -> float:
    if own == reference:
        return 0.0
    return abs(own - reference) / max(abs(own), abs(reference))


class SciPyComputesTheOwnCodeChecks(unittest.TestCase):
    """ADR-042: SciPy computes the tails and the Friedman statistic; the own functions check them.

    A disagreement stops the test instead of printing either number. Before the fix every
    p-value came from `dist.py` and SciPy appeared only in one test, skipped without it.
    """

    def test_the_tails_the_tests_use_are_scipys(self):
        from auditpapers.stats import checked
        for t, df in ((0.3, 5), (2.2, 17), (-7.5838, 2784), (9.0, 200)):
            self.assertEqual(checked.t_sf(t, df), float(scipy_stats.t.sf(t, df)))
        self.assertEqual(checked.norm_sf(1.7), float(scipy_stats.norm.sf(1.7)))
        self.assertEqual(checked.chi2_sf(12.3, 7), float(scipy_stats.chi2.sf(12.3, 7)))
        self.assertEqual(checked.f_sf(3.3, 4, 22), float(scipy_stats.f.sf(3.3, 4, 22)))

    def test_diebold_mariano_and_friedman_take_their_numbers_from_scipy(self):
        rng = np.random.default_rng(4)
        a, b = rng.normal(size=80) ** 2, rng.normal(0.2, 1, size=80) ** 2
        result = diebold_mariano(a, b, h=3)
        self.assertEqual(result.p_value, 2 * float(scipy_stats.t.sf(abs(result.statistic), result.n - 1)))
        plain = diebold_mariano(a, b, h=3, small_sample_correction=False, alternative="less")
        self.assertEqual(plain.p_value, float(scipy_stats.norm.sf(-plain.statistic)))
        scores = rng.normal(size=(12, 4))
        scores[3, 1] = scores[3, 2]                     # a tie, which both correct for
        found, said = friedman(scores), scipy_stats.friedmanchisquare(*scores.T)
        self.assertEqual(found.chi2, float(said.statistic))
        self.assertLess(_relative(found.p_chi2, float(said.pvalue)), 1e-12)

    def test_a_disagreement_stops_the_test(self):
        from auditpapers.stats import checked
        rng = np.random.default_rng(5)
        a, b = rng.normal(size=80) ** 2, rng.normal(0.2, 1, size=80) ** 2
        own = dist.t_sf
        with mock.patch.object(dist, "t_sf", lambda t, df: own(t, df) * 1.001):
            with self.assertRaisesRegex(ArithmeticError, "disagree"):
                checked.t_sf(2.0, 10)
            with self.assertRaisesRegex(ArithmeticError, "disagree"):
                diebold_mariano(a, b, h=2)
        with mock.patch.object(scipy_stats.f, "sf", lambda *args: 0.5), \
                self.assertRaisesRegex(ArithmeticError, "disagree"):
            checked.f_sf(3.3, 4, 22)
        scores = rng.normal(size=(12, 4))
        wrong = SimpleNamespace(statistic=1.0, pvalue=0.8)
        with mock.patch.object(scipy_stats, "friedmanchisquare", lambda *columns: wrong), \
                self.assertRaisesRegex(ArithmeticError, "disagree"):
            friedman(scores)

    def test_the_check_allows_what_the_own_functions_are_known_to_lose(self):
        from auditpapers.stats import checked
        # Near t = 0 with many degrees of freedom the own t tail rounds df / (df + t^2) to 1
        # (measured against SciPy 1.18.1: 2.2e-6 relative at df 67112, 6.9e-5 at df 1e8).
        for t, df in ((2.7e-6, 67112), (-2.7e-6, 67112), (3e-5, 1e8), (8.6e-5, 1e8)):
            self.assertLess(_relative(checked.t_sf(t, df), dist.t_sf(t, df)), checked.RELATIVE)
        # Below the smallest normal double SciPy gives 0 where the own tail gives a subnormal.
        self.assertEqual(checked.t_sf(38.5, 78831), 0.0)
        self.assertGreater(dist.t_sf(38.5, 78831), 0.0)
        self.assertEqual(checked.norm_sf(38.0), float(scipy_stats.norm.sf(38.0)))
        self.assertLess(_relative(checked.f_sf(1e-9, 1, 1e5), dist.f_sf(1e-9, 1, 1e5)), 1e-7)

    def test_the_two_agree_over_the_ranges_the_tests_use(self):
        from auditpapers.stats import checked
        rng = np.random.default_rng(6)
        for _ in range(3000):
            df = float(rng.integers(4, 100_001))
            t = float(rng.normal() * 10 ** rng.uniform(-8, 1.6))
            checked.t_sf(t, df)                          # raises if the two disagree
        for x in np.linspace(-12, 37, 99):
            checked.norm_sf(float(x))
        for x in (0.0, 1e-6, 0.5, 3.841, 12.3, 43.773, 300.0):
            for df in (1, 2, 3, 9, 30):
                checked.chi2_sf(x, df)
        for f in (0.0, 1e-6, 0.5, 2.845, 4.965, 50.0):
            for d1, d2 in ((1, 10), (3, 39), (9, 99), (2, 1000)):
                checked.f_sf(f, d1, d2)
        for case in range(300):                         # Friedman, ties and all: SciPy and the own agree
            n, k = int(rng.integers(2, 30)), int(rng.integers(3, 9))
            scores = (rng.normal(size=(n, k)), rng.integers(0, 4, size=(n, k)).astype(float),
                      np.round(rng.normal(size=(n, k)), 1))[case % 3]
            friedman(scores)

    def test_without_scipy_the_test_stops_with_a_clear_error(self):
        from auditpapers.stats import checked
        with mock.patch.dict(sys.modules, {"scipy": None, "scipy.stats": None}), \
                self.assertRaisesRegex(ImportError, "SciPy .*ADR-042"):
            checked.t_sf(2.0, 10)


class DieboldMariano(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_identical_forecasts(self):
        loss = self.rng.normal(size=100) ** 2
        result = diebold_mariano(loss, loss)
        self.assertEqual((result.statistic, result.p_value), (0.0, 1.0))

    def test_clear_difference_is_detected_with_the_right_sign(self):
        a = self.rng.normal(size=400) ** 2
        b = a + 1.0 + self.rng.normal(0, 0.3, 400)
        result = diebold_mariano(a, b, h=4)
        self.assertLess(result.statistic, 0)           # model A has the smaller loss
        self.assertLess(result.p_value, 1e-6)
        self.assertLess(diebold_mariano(a, b, h=4, alternative="less").p_value, 1e-6)
        self.assertGreater(diebold_mariano(a, b, h=4, alternative="greater").p_value, 0.99)

    def test_very_small_p_values_do_not_collapse_to_zero(self):
        a = self.rng.normal(size=300) ** 2
        b = a + 2.0 + self.rng.normal(0, 0.5, 300)
        p = diebold_mariano(a, b, h=4).p_value
        self.assertGreater(p, 0.0)
        self.assertLess(p, 1e-50)

    def test_size_under_the_null_is_close_to_nominal(self):
        rejections = 0
        for i in range(400):
            rng = np.random.default_rng(i)
            if diebold_mariano(rng.normal(size=200) ** 2, rng.normal(size=200) ** 2).p_value < 0.05:
                rejections += 1
        self.assertLess(abs(rejections / 400 - 0.05), 0.035)

    def test_hand_computed_statistic(self):
        a, b = np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.array([0.0, 0.0, 1.0, 5.0, 2.0])
        d = a - b                                        # 1, 2, 2, -1, 3 ; mean 1.4
        expected = d.mean() / np.sqrt(d.var() / 5)       # h = 1, no correction
        self.assertAlmostEqual(diebold_mariano(a, b, small_sample_correction=False).statistic, expected)

    def test_small_sample_correction_shrinks_the_statistic(self):
        a = self.rng.normal(size=60) ** 2
        b = self.rng.normal(0.3, 1, size=60) ** 2
        plain = diebold_mariano(a, b, h=3, small_sample_correction=False).statistic
        corrected = diebold_mariano(a, b, h=3).statistic
        self.assertLess(abs(corrected), abs(plain))

    def test_too_few_origins_for_the_horizon_is_refused(self):
        with self.assertRaises(ValueError):
            diebold_mariano(np.ones(10), np.zeros(10), h=6)


def _t5_sf(t: float) -> float:
    """P(T > t) for Student's t with 5 degrees of freedom, in closed form: shares no code with SciPy or dist.py."""
    theta = math.atan(t / math.sqrt(5.0))
    return 0.5 - (theta + math.sin(theta) * math.cos(theta) * (1.0 + 2.0 / 3.0 * math.cos(theta) ** 2)) / math.pi


def _reference(a, b, h: int, correction: bool = True) -> tuple[float, float, str]:
    """Diebold-Mariano written from the formulas, in exact rational arithmetic.

    d_t = a_t - b_t;  gamma_k = (1/n) sum_{t=k}^{n-1} (d_t - dbar)(d_{t-k} - dbar);
    V = (gamma_0 + 2 sum_{k=1}^{h-1} gamma_k) / n, or with the Bartlett weights 1 - k/h when V <= 0;
    DM = dbar / sqrt(V); the correction multiplies by sqrt((n + 1 - 2h + h(h-1)/n) / n)
    (Diebold & Mariano 1995; Harvey, Leybourne & Newbold 1997). Only the last square root is a
    float. Returns the statistic, the long-run variance V * n and the estimator.
    """
    d = [Fraction(float(x)) - Fraction(float(y)) for x, y in zip(a, b, strict=True)]
    n = len(d)
    mean = sum(d) / n
    c = [x - mean for x in d]
    gamma = [sum(c[t] * c[t - k] for t in range(k, n)) / n for k in range(h)]
    variance = (gamma[0] + 2 * sum(gamma[1:])) / n
    estimator = "rectangular"
    if variance <= 0:
        variance = (gamma[0] + 2 * sum((1 - Fraction(k, h)) * gamma[k] for k in range(1, h))) / n
        estimator = "bartlett"
    square = mean * mean / variance
    if correction:
        square *= (n + 1 - 2 * h + Fraction(h * (h - 1), n)) / n
    return math.copysign(math.sqrt(square), mean), float(variance * n), estimator


def _reference_p(statistic: float, n: int, alternative: str, correction: bool = True) -> float:
    law = scipy_stats.t(n - 1) if correction else scipy_stats.norm
    upper, lower = float(law.sf(statistic)), float(law.cdf(statistic))
    return {"two-sided": min(1.0, 2 * min(upper, lower)), "greater": upper, "less": lower}[alternative]


class AgainstReferences(unittest.TestCase):
    """The statistic against values that do not come from the code under test (numerics-P5).

    Before, the only reference value was h = 1 without the correction: changing the correction
    factor, the factor 2 of the autocovariance sum or the Bartlett weights failed no test.
    """

    def test_a_hand_value_with_two_lags_and_the_correction(self):
        # d = 1, 2, 3, 2, 1, 3: mean 2, gamma_0 = 2/3, gamma_1 = -1/6, V = (2/3 - 1/3) / 6 = 1/18,
        # DM = 2 / sqrt(1/18) = 6 sqrt(2), correction sqrt((6 + 1 - 4 + 2/6) / 6) = sqrt(5) / 3: 2 sqrt(10).
        a, b = np.array([1.5, 3.0, 5.5, 4.0, 2.0, 7.0]), np.array([0.5, 1.0, 2.5, 2.0, 1.0, 4.0])
        result = diebold_mariano(a, b, h=2)
        self.assertAlmostEqual(result.statistic, 2 * math.sqrt(10), places=12)
        self.assertAlmostEqual(result.long_run_variance, 1 / 3, places=14)
        self.assertEqual((result.variance_estimator, result.reference_distribution), ("rectangular", "t(5)"))
        self.assertAlmostEqual(result.mean_difference, 2.0, places=15)
        self.assertLess(_relative(result.p_value, 2 * _t5_sf(2 * math.sqrt(10))), 1e-9)

    def test_a_hand_value_of_the_bartlett_fallback(self):
        # d = 3, 1, 3, 1, 3, 1: centred +-1, gamma_0 = 1, gamma_1 = -5/6. The rectangular estimate
        # (1 - 5/3) / 6 is negative; Bartlett gives (1 - 5/6) / 6 = 1/36, so DM = 12 and, with the
        # correction sqrt(5) / 3, the statistic is 4 sqrt(5).
        result = diebold_mariano(np.array([3.0, 1.0, 3.0, 1.0, 3.0, 1.0]), np.zeros(6), h=2)
        self.assertEqual(result.variance_estimator, "bartlett")
        self.assertAlmostEqual(result.statistic, 4 * math.sqrt(5), places=12)
        self.assertAlmostEqual(result.long_run_variance, 1 / 6, places=14)
        self.assertLess(_relative(result.p_value, 2 * _t5_sf(4 * math.sqrt(5))), 1e-9)
        greater = diebold_mariano(np.array([3.0, 1.0, 3.0, 1.0, 3.0, 1.0]), np.zeros(6), h=2, alternative="greater")
        self.assertLess(_relative(greater.p_value, _t5_sf(4 * math.sqrt(5))), 1e-9)

    def test_random_cases_against_the_exact_reference(self):
        rng = np.random.default_rng(12345)
        cases = fallbacks = 0
        for trial in range(160):
            n = int(rng.integers(8, 61))
            h = int(rng.integers(1, (n - 1) // 2 + 1))
            kind = trial % 4
            if kind == 0:                                           # independent squared errors
                d = rng.normal(size=n) ** 2 - rng.normal(size=n) ** 2
            elif kind == 1:                                         # MA(h-1), as the test assumes
                d = np.convolve(rng.normal(size=n + h - 1), np.ones(h) / h, mode="valid") + 0.1
            elif kind == 2:                                         # strongly negative autocorrelation
                e = rng.normal(size=n + 1)
                d = e[1:] - 0.95 * e[:-1] + 0.05
            else:                                                   # persistent AR(1)
                d = np.zeros(n)
                for t in range(1, n):
                    d[t] = 0.9 * d[t - 1] + rng.normal()
                d += 0.3
            for correction in (True, False):
                statistic, variance, estimator = _reference(d, np.zeros(n), h, correction)
                fallbacks += estimator == "bartlett"
                for alternative in ("two-sided", "less", "greater"):
                    with self.subTest(n=n, h=h, kind=kind, correction=correction, alternative=alternative):
                        got = diebold_mariano(d, np.zeros(n), h=h, alternative=alternative,
                                              small_sample_correction=correction)
                        self.assertEqual(got.variance_estimator, estimator)
                        self.assertLess(abs(got.statistic - statistic), 1e-9 * max(1.0, abs(statistic)))
                        self.assertLess(_relative(got.long_run_variance, variance), 1e-9)
                        self.assertLess(_relative(got.p_value, _reference_p(statistic, n, alternative, correction)),
                                        1e-7)
                        cases += 1
        self.assertEqual(cases, 960)
        self.assertGreater(fallbacks, 20)       # the Bartlett fallback is exercised, not only the main path

    def test_at_the_sizes_of_a_study_on_etth1(self):
        # Origins of the ETTh1 test range (2880 rows): n = 2880 - H + 1. The reference sums the
        # autocovariances with math.fsum, not with the dot product of the code under test.
        rng = np.random.default_rng(99)
        for horizon in (96, 336, 720):
            n = 2880 - horizon + 1
            d = _window_means(rng, n, horizon) + 0.02
            mean = math.fsum(d) / n
            c = d - mean
            gamma = [math.fsum(c[k:] * c[:n - k]) / n for k in range(horizon)]
            variance = (gamma[0] + 2 * math.fsum(gamma[1:])) / n
            self.assertGreater(variance, 0)
            statistic = mean / math.sqrt(variance) * math.sqrt(
                (n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
            for alternative in ("two-sided", "less"):
                with self.subTest(horizon=horizon, alternative=alternative):
                    got = diebold_mariano(d, np.zeros(n), h=horizon, alternative=alternative)
                    self.assertEqual((got.n, got.h, got.variance_estimator), (n, horizon, "rectangular"))
                    self.assertLess(_relative(got.statistic, statistic), 1e-10)
                    self.assertLess(_relative(got.p_value, _reference_p(statistic, n, alternative)), 1e-8)


def _window_means(rng, n: int, h: int) -> np.ndarray:
    """n loss differentials of overlapping windows: each the mean of h independent row differentials.

    The dependence stops at lag h - 1, exactly what the test assumes: the best case for it.
    """
    rows = rng.normal(size=n + h - 1)
    total = np.concatenate([[0.0], np.cumsum(rows)])
    return (total[h:h + n] - total[:n]) / h


class SizeAtTheSizesAStudyUses(unittest.TestCase):
    """How often the test rejects a true null at 5% where the project uses it (numerics-P1, -P5).

    n is the number of test origins of ETTh1 with the registered split (2880 - H + 1) and h = H,
    as the pilot and a study call it. Seeds are fixed, so each rate is the same at every run;
    the bands are about three Monte Carlo standard errors of 800 replicates. Before, the only
    size test simulated h = 1 on 200 independent values.
    """

    def rate(self, horizon: int, seed: int, alternative: str = "two-sided", replicates: int = 800) -> float:
        n = 2880 - horizon + 1
        rng, zero = np.random.default_rng(seed), np.zeros(n)
        rejected = sum(diebold_mariano(_window_means(rng, n, horizon), zero, h=horizon,
                                       alternative=alternative).p_value < 0.05 for _ in range(replicates))
        return rejected / replicates

    def test_it_holds_its_level_where_the_windows_barely_overlap(self):
        # H = 24: (h - 1) / n = 0.008
        self.assertLess(abs(self.rate(24, seed=2024) - 0.05), 0.023)

    def test_it_rejects_a_true_null_too_often_at_the_horizons_of_the_example_study(self):
        # H = 336: (h - 1) / n = 0.132. The example study registers first_better ('less') at 5%.
        # These seeds give 0.094 and 0.084; the review measured 0.119 and 0.114 two-sided, 0.086
        # and 0.083 one-sided (4,000 and 2,000 replicates). This is the defect numerics-P1 names,
        # kept in view here, not approved: a change of method changes this test.
        above_nominal = 0.05 + 3 * math.sqrt(0.05 * 0.95 / 800)      # 0.073
        two_sided = self.rate(336, seed=336)
        one_sided = self.rate(336, seed=337, alternative="less")
        self.assertTrue(above_nominal < two_sided < 0.16, two_sided)
        self.assertTrue(above_nominal < one_sided < 0.13, one_sided)

    def test_windows_that_share_no_target_row_hold_the_level(self):
        # The second option of numerics-P1: origins H rows apart, tested with h = 1 (8 of them at H = 336).
        rng, rejected = np.random.default_rng(338), 0
        for _ in range(800):
            spaced = _window_means(rng, 2545, 336)[::336]
            rejected += diebold_mariano(spaced, np.zeros(len(spaced)), h=1).p_value < 0.05
        self.assertLess(abs(rejected / 800 - 0.05), 0.023)


class DegenerateLosses(unittest.TestCase):
    """A loss differential with no variance has no test, and rounding must not decide that (numerics-P6).

    Before the fix an exactly constant difference raised for some constants and sizes and printed
    a statistic near 1e16 with p = 0 for others, and losses near 1e200 gave p = 1 in silence.
    """

    def test_a_constant_difference_is_refused_whatever_the_constant_and_the_size(self):
        for constant in (1.0, 0.1, 0.3, 1 / 3, 2.2):
            for n in (10, 50, 2785):
                base = np.linspace(0.2, 3.0, n)
                for a, b in ((np.full(n, constant), np.zeros(n)), (base + constant, base),
                             (base, base + constant)):
                    for h in (1, 4):
                        with self.subTest(constant=constant, n=n, h=h), \
                                self.assertRaisesRegex(ValueError, "constant"):
                            diebold_mariano(a, b, h=h)

    def test_the_refusal_is_an_arithmetic_error_and_a_value_error(self):
        # The pilot, the agents' experiment and the study catch either; the agents' tool catches
        # ValueError, and must say that the test does not apply rather than that it failed.
        with self.assertRaises(ArithmeticError):
            diebold_mariano(np.full(50, 1.0), np.zeros(50))
        with self.assertRaises(ValueError):
            diebold_mariano(np.full(50, 0.1), np.zeros(50))

    def test_losses_equal_up_to_rounding_are_no_difference(self):
        loss = np.linspace(0.2, 3.0, 40)
        result = diebold_mariano(np.nextafter(loss, np.inf), loss, h=2)   # one unit in the last place
        self.assertEqual((result.statistic, result.p_value), (0.0, 1.0))
        self.assertEqual(result.reference_distribution, "none")

    def test_two_nearly_identical_models_are_still_tested(self):
        rng = np.random.default_rng(3)
        loss = rng.uniform(0.3, 0.5, 300)
        noise = diebold_mariano(loss + 1e-6 * rng.normal(size=300), loss, h=4)
        self.assertEqual(noise.reference_distribution, "t(299)")
        self.assertTrue(0.0 < noise.p_value < 1.0)
        shifted = diebold_mariano(loss + 1e-6 + 1e-7 * rng.normal(size=300), loss, h=4)
        self.assertGreater(shifted.statistic, 10.0)

    def test_one_origin_where_both_models_blow_up_alike_hides_no_difference(self):
        # numerics-R3: the rounding tolerance is per origin. With one tolerance from the largest loss
        # of the series, one shared loss of 1e14 made a difference of 0.01 at every other origin count
        # as equal up to rounding (p = 1); this test gave statistic -296 before the tolerance existed.
        rng = np.random.default_rng(0)
        b = rng.uniform(0.3, 0.6, 2785)
        a = b - 0.01 + 0.002 * rng.normal(size=2785)
        a[100] = b[100] = 0.5 + 1e14
        result = diebold_mariano(a, b, h=96, alternative="less")
        self.assertEqual(result.variance_estimator, "rectangular")
        self.assertLess(result.statistic, -100.0)
        self.assertLess(result.p_value, 1e-10)

    def test_one_huge_origin_does_not_make_a_varying_difference_constant(self):
        # numerics-R3: a difference of 0.01 plus noise of 5e-5, and one origin at 1e12 that carries
        # the 0.01 too. It varies far beyond rounding at every ordinary origin, so it is tested.
        rng = np.random.default_rng(1)
        b = rng.uniform(0.3, 0.6, 2785)
        a = b + 0.01 + 5e-5 * rng.normal(size=2785)
        b[7] = 1e12
        a[7] = b[7] + 0.01
        result = diebold_mariano(a, b, h=96)
        self.assertGreater(result.statistic, 1000.0)
        # And a difference that is constant up to the rounding of each origin is still refused,
        # however large one origin's losses are.
        base = np.linspace(0.2, 3.0, 300)
        base[5] = 1e12
        with self.assertRaisesRegex(ValueError, "constant"):
            diebold_mariano(base + 0.1, base, h=4)
        with self.assertRaisesRegex(ValueError, "constant"):
            diebold_mariano(np.full(300, 0.3), np.zeros(300), h=4)

    def test_the_statistic_does_not_depend_on_the_scale_of_the_losses(self):
        # numerics-R4: the differential is scaled by a power of two before the arithmetic, so neither
        # a partial underflow (subnormal autocovariances near 1e-158) nor products above 1e308 change
        # the statistic. Before, 1e-158 gave -2.297207 against -2.296554 unscaled, with no warning,
        # 1e-160 was refused for a wrong reason and 1e155 was refused as too large.
        rng = np.random.default_rng(3)
        b = rng.uniform(0.3, 0.6, 300)
        a = b - 0.02 + 0.1 * rng.normal(size=300)
        reference = diebold_mariano(a, b, h=4)
        for scale in (2.0**-520, 1e-158, 1e-160, 1e150, 1e153, 1e155):
            with self.subTest(scale=scale), warnings.catch_warnings():
                warnings.simplefilter("error")
                result = diebold_mariano(a * scale, b * scale, h=4)
                self.assertAlmostEqual(result.statistic / reference.statistic, 1.0, delta=1e-12)
                self.assertAlmostEqual(result.p_value / reference.p_value, 1.0, delta=1e-9)
                self.assertAlmostEqual(result.mean_difference / (reference.mean_difference * scale), 1.0, delta=1e-12)
                if scale > 1e-150:   # below, the recorded variance (about 1e-316 and less) is subnormal
                    self.assertAlmostEqual(result.long_run_variance / scale / scale / reference.long_run_variance,
                                           1.0, delta=1e-12)
        # A power of two changes no bit.
        exact = diebold_mariano(a * 2.0**-520, b * 2.0**-520, h=4)
        self.assertEqual(exact.statistic, reference.statistic)
        # Past these scales the statistic is still right, but the long-run variance it is recorded with
        # is not representable: the test is refused, never recorded with an infinite or zero variance.
        with self.assertRaisesRegex(ValueError, "too large"):
            diebold_mariano(a * 2.0**520, b * 2.0**520, h=4)
        with self.assertRaisesRegex(ValueError, "too small"):
            diebold_mariano(a * 1e-165, b * 1e-165, h=4)

    def test_losses_too_large_for_binary64_are_refused_and_not_given_p_one(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with self.assertRaisesRegex(ValueError, "too large"):
                diebold_mariano(np.array([1e200, 2e200, 3e200, 1e200, 5e200]), np.zeros(5))
            with self.assertRaisesRegex(ValueError, "too large"):
                diebold_mariano(np.array([1.7e308, 0.0, 1.0, 2.0, 3.0]), np.array([-1.7e308, 1.0, 0.0, 3.0, 1.0]))

    def test_losses_too_small_for_binary64_are_refused_with_that_reason(self):
        with self.assertRaisesRegex(ValueError, "too small"):
            diebold_mariano(np.array([1e-200, 2e-200, 3e-200, 1e-200, 5e-200]), np.zeros(5))


class FriedmanNemenyi(unittest.TestCase):
    def test_friedman_corrects_for_tied_observations(self):
        result = friedman([[1, 1, 2], [1, 2, 3], [1, 1, 3]])
        self.assertAlmostEqual(result.chi2, 5.6)


    def test_demsar_2006_worked_example(self):
        """Four classifiers on 14 datasets: chi2_F = 9.28, F_F = 3.69, CD = 1.25."""
        result = friedman_from_mean_ranks([3.143, 2.000, 2.893, 1.964], 14)
        self.assertAlmostEqual(result.chi2, 9.28, places=2)
        self.assertAlmostEqual(result.f_statistic, 3.69, places=2)
        self.assertLess(result.p_f, 0.05)
        self.assertAlmostEqual(nemenyi_critical_difference(4, 14), 1.25, places=2)

    def test_mean_ranks_no_data_can_give_are_refused(self):
        """Final review R-0987: a mean rank outside [1, k] was taken and reported as an infinite F
        with p_F = 0."""
        for ranks in ([1.0, 3.0], [0.5, 2.5, 3.0], [1.0, 2.0, float("nan")]):
            with self.subTest(ranks=ranks), self.assertRaisesRegex(ValueError, "between 1 and k"):
                friedman_from_mean_ranks(ranks, 10)
        at_maximum = friedman_from_mean_ranks([1.0, 2.0, 3.0], 10)
        self.assertEqual((at_maximum.chi2, at_maximum.f_statistic), (20.0, math.inf))

    def test_ties_get_average_ranks(self):
        np.testing.assert_array_equal(rank_rows(np.array([[0.3, 0.1, 0.1, 0.5]])), [[3.0, 1.5, 1.5, 4.0]])
        np.testing.assert_array_equal(rank_rows(np.array([[0.3, 0.1, 0.5]]), higher_is_better=True), [[2.0, 3.0, 1.0]])

    def test_datasets_that_all_rank_the_models_alike_give_an_infinite_f(self):
        # numerics-R7: the chi-square then equals n(k-1) and the Iman-Davenport denominator is zero;
        # SciPy's chi-square can fall an ulp short of it, which gave F near 1e16 and a tiny p_F.
        # The eight sizes in k 3..10, n 2..59 where SciPy 1.18.1 falls short, and a few where it does not.
        sizes = [(53, 4), (7, 6), (14, 6), (28, 6), (56, 6), (49, 9), (51, 9), (47, 10), (2, 3), (12, 5), (30, 8)]
        finite = []
        for n, k in sizes:
            result = friedman(np.tile(np.arange(k, dtype=float), (n, 1)))
            if not (math.isinf(result.f_statistic) and result.p_f == 0.0 and result.chi2 == n * (k - 1)):
                finite.append((n, k, result.chi2, result.f_statistic))
        self.assertEqual(finite, [])

    def test_a_chi_square_just_below_its_maximum_still_gives_a_finite_f(self):
        # Every dataset but one ranks the models alike; that one swaps two neighbours. The smallest
        # step below the maximum is far beyond rounding, and F stays finite.
        for n, k in ((2, 3), (40, 10), (500, 20)):
            scores = np.tile(np.arange(k, dtype=float), (n, 1))
            scores[0, [0, 1]] = scores[0, [1, 0]]
            result = friedman(scores)
            self.assertTrue(math.isfinite(result.f_statistic), (n, k))
        small = friedman([[1.0, 0.0, 2.0], [0.0, 1.0, 2.0]])   # chi2 3 of at most 4: F = 1 * 3 / (4 - 3)
        self.assertEqual((small.chi2, small.f_statistic), (3.0, 3.0))
        self.assertGreater(small.p_f, 0.0)

    def test_identical_models_do_not_reject(self):
        scores = np.tile(np.arange(12.0)[:, None], (1, 3))
        self.assertAlmostEqual(friedman(scores).chi2, 0.0)

    def test_dominant_model_is_separated(self):
        rng = np.random.default_rng(1)
        base = rng.uniform(1, 2, size=(20, 1))
        scores = np.hstack([base * 0.5, base, base * 1.1, base * 1.2])
        out = nemenyi(scores, ["a", "b", "c", "d"])
        pair = next(p for p in out["pairs"] if (p["a"], p["b"]) == ("a", "d"))
        self.assertTrue(pair["significant"])


class DesignContract(unittest.TestCase):
    def _origins(self, n=60, dataset="ETTh1"):
        return tuple(Unit(str(i), dataset, "forecast_origin") for i in range(n))

    def test_two_models_on_one_series_use_diebold_mariano(self):
        self.assertEqual(choose_test(Design(("A", "B"), self._origins(), True, horizon=4)), "diebold_mariano")

    def test_several_models_on_independent_datasets_use_friedman(self):
        units = tuple(Unit(f"d{i}", f"d{i}", "dataset") for i in range(12))
        self.assertEqual(choose_test(Design(("A", "B", "C"), units, True)), "friedman_nemenyi")

    def test_seeds_are_not_independent_datasets(self):
        units = tuple(Unit(f"seed{i}", "ETTh1", "seed") for i in range(10))
        with self.assertRaises(DesignError):
            choose_test(Design(("A", "B", "C"), units, True))

    def test_windows_of_one_dataset_disguised_as_datasets_are_refused(self):
        units = tuple(Unit(f"w{i}", "ETTh1", "dataset") for i in range(10))
        with self.assertRaisesRegex(DesignError, "not independent"):
            choose_test(Design(("A", "B", "C"), units, True))

    def test_other_invalid_designs(self):
        with self.assertRaises(DesignError):
            choose_test(Design(("A", "B", "C"), self._origins(), True, horizon=4))     # DM needs exactly two
        with self.assertRaises(DesignError):
            choose_test(Design(("A", "B"), self._origins(), False, horizon=4))          # unpaired
        with self.assertRaises(DesignError):
            choose_test(Design(("A", "B"), self._origins(), True))                       # no horizon
        mixed = self._origins(30, "ETTh1") + self._origins(30, "ETTh2")
        with self.assertRaises(DesignError):
            choose_test(Design(("A", "B"), mixed, True, horizon=4))                      # pooled series
        few = tuple(Unit(f"d{i}", f"d{i}", "dataset") for i in range(3))
        with self.assertRaises(DesignError):
            choose_test(Design(("A", "B", "C"), few, True))

    def test_run_dispatches_and_reports(self):
        rng = np.random.default_rng(0)
        a = rng.normal(size=60) ** 2
        # A real difference: B is worse by 1 on average, not by exactly 1 everywhere (a constant
        # difference has no variance and is refused; until numerics-P6 rounding made it "significant").
        b = a + 1.0 + rng.normal(0, 0.3, 60)
        out = run(Design(("A", "B"), self._origins(), True, horizon=2), {"A": a, "B": b})
        self.assertEqual(out["test"], "diebold_mariano")
        self.assertTrue(out["reject_h0"])
        with self.assertRaises(DesignError):
            run(Design(("A", "B"), self._origins(), True, horizon=2), {"A": a[:10], "B": b[:10]})
        with self.assertRaises(DesignError):    # the design is checked before the losses are tested
            run(Design(("A", "B"), self._origins(), True, horizon=2), {"A": a[:10], "B": a[:10] + 1})

    def test_run_tests_the_side_it_is_given_on_a_paired_design(self):
        """Final review R-0119: run took no alternative, so a one-sided test had to call the statistic
        beside the design contract."""
        rng = np.random.default_rng(0)
        a = rng.normal(size=60) ** 2
        b = a + 1.0 + rng.normal(0, 0.3, 60)
        design = Design(("A", "B"), self._origins(), True, horizon=2)
        for side in ("less", "greater", "two-sided"):
            self.assertEqual(run(design, {"A": a, "B": b}, alternative=side)["result"],
                             diebold_mariano(a, b, h=2, alternative=side).to_dict())
        self.assertLess(run(design, {"A": a, "B": b}, alternative="less")["result"]["p_value"], 0.05)
        self.assertGreater(run(design, {"A": a, "B": b}, alternative="greater")["result"]["p_value"], 0.95)

    def test_run_refuses_a_side_for_a_friedman_design(self):
        """Final review R-0119: a one-sided alternative given with a Friedman design is refused, not
        ignored."""
        units = tuple(Unit(f"d{i}", f"d{i}", "dataset") for i in range(12))
        scores = np.random.default_rng(0).uniform(size=(12, 3))
        with self.assertRaisesRegex(DesignError, "no side"):
            run(Design(("A", "B", "C"), units, True), scores, alternative="less")

    def test_small_number_of_datasets_carries_a_warning(self):
        units = tuple(Unit(f"d{i}", f"d{i}", "dataset") for i in range(6))
        design = Design(("A", "B", "C"), units, True)
        out = run(design, np.random.default_rng(0).uniform(size=(6, 3)))
        self.assertTrue(out["warnings"])

    def test_choosing_the_test_again_does_not_repeat_the_warning(self):
        """Final review R-0981: choose_test appended its warning to a list held by the frozen
        design, so every call on one design added the same sentence again."""
        units = tuple(Unit(f"d{i}", f"d{i}", "dataset") for i in range(6))
        design = Design(("A", "B", "C"), units, True)
        choose_test(design)
        choose_test(design)
        scores = np.random.default_rng(0).uniform(size=(6, 3))
        self.assertEqual(len(run(design, scores)["warnings"]), 1)
        self.assertEqual(len(run(design, scores)["warnings"]), 1)
        twelve = tuple(Unit(f"d{i}", f"d{i}", "dataset") for i in range(12))
        self.assertEqual(run(Design(("A", "B", "C"), twelve, True),
                             np.random.default_rng(0).uniform(size=(12, 3)))["warnings"], [])


if __name__ == "__main__":
    unittest.main()
