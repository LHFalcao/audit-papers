import unittest

import numpy as np
from _util import ROOT  # noqa: F401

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
        self.assertAlmostEqual(dist.norm_cdf(0.0), 0.5)

    def test_student_t(self):
        self.assertAlmostEqual(dist.t_two_sided(2.228, 10), 0.05, places=4)
        self.assertAlmostEqual(dist.t_sf(1.812, 10), 0.05, places=4)
        self.assertAlmostEqual(dist.t_sf(-1.812, 10), 0.95, places=4)
        self.assertAlmostEqual(dist.t_two_sided(2.576, 1e6), 0.01, places=4)   # converges to the normal

    def test_chi_square(self):
        for x, df in ((3.841, 1), (7.815, 3), (18.307, 10), (43.773, 30)):
            self.assertAlmostEqual(dist.chi2_sf(x, df), 0.05, places=4)

    def test_f(self):
        self.assertAlmostEqual(dist.f_sf(4.965, 1, 10), 0.05, places=4)
        self.assertAlmostEqual(dist.f_sf(2.845, 3, 39), 0.05, places=3)

    def test_incomplete_beta_symmetry(self):
        self.assertAlmostEqual(dist.betainc(2.5, 4.0, 0.3) + dist.betainc(4.0, 2.5, 0.7), 1.0, places=12)

    def test_scipy_agreement_when_available(self):
        try:
            from scipy import stats
        except ImportError:
            self.skipTest("scipy not installed")
        for t, df in ((0.3, 5), (2.2, 17), (9.0, 200)):
            self.assertAlmostEqual(dist.t_sf(t, df), stats.t.sf(t, df), places=10)
        self.assertAlmostEqual(dist.chi2_sf(12.3, 7), stats.chi2.sf(12.3, 7), places=10)
        self.assertAlmostEqual(dist.f_sf(3.3, 4, 22), stats.f.sf(3.3, 4, 22), places=10)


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

    def test_ties_get_average_ranks(self):
        np.testing.assert_array_equal(rank_rows(np.array([[0.3, 0.1, 0.1, 0.5]])), [[3.0, 1.5, 1.5, 4.0]])
        np.testing.assert_array_equal(rank_rows(np.array([[0.3, 0.1, 0.5]]), higher_is_better=True), [[2.0, 3.0, 1.0]])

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
        out = run(Design(("A", "B"), self._origins(), True, horizon=2), {"A": a, "B": a + 1.0})
        self.assertEqual(out["test"], "diebold_mariano")
        self.assertTrue(out["reject_h0"])
        with self.assertRaises(DesignError):
            run(Design(("A", "B"), self._origins(), True, horizon=2), {"A": a[:10], "B": a[:10] + 1})

    def test_small_number_of_datasets_carries_a_warning(self):
        units = tuple(Unit(f"d{i}", f"d{i}", "dataset") for i in range(6))
        design = Design(("A", "B", "C"), units, True)
        out = run(design, np.random.default_rng(0).uniform(size=(6, 3)))
        self.assertTrue(out["warnings"])


if __name__ == "__main__":
    unittest.main()
