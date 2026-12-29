import inspect
import unittest

import numpy as np
import pandas as pd
from _util import ROOT  # noqa: F401

from auditpapers import metrics
from auditpapers.hashing import sha256_text_normalized


class KnownValues(unittest.TestCase):
    def test_mse_mae_rmse(self):
        y, p = [1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 5.0, 2.0]   # errors 0, 1, -2, 2
        self.assertAlmostEqual(metrics.mse(y, p), (0 + 1 + 4 + 4) / 4)
        self.assertAlmostEqual(metrics.mae(y, p), (0 + 1 + 2 + 2) / 4)
        self.assertAlmostEqual(metrics.rmse(y, p), 1.5)

    def test_perfect_forecast_is_zero(self):
        y = np.arange(12.0).reshape(3, 2, 2)
        self.assertEqual(metrics.mse(y, y), 0.0)
        self.assertEqual(metrics.mae(y, y), 0.0)

    def test_large_finite_smape_and_unrepresentable_mse(self):
        limit = np.finfo(np.float64).max
        self.assertEqual(metrics.smape([limit], [-limit]), 200.)
        with self.assertRaises((ValueError, FloatingPointError, OverflowError)):
            metrics.mse([limit], [-limit])

    def test_smape(self):
        self.assertAlmostEqual(metrics.smape([100.0, 100.0], [110.0, 90.0]),
                               100 * (2 * 10 / 210 + 2 * 10 / 190) / 2)
        self.assertEqual(metrics.smape([0.0], [0.0]), 0.0)

    def test_mase_is_independent_of_training_and_forecast_layout(self):
        rng = np.random.default_rng(123)
        for _ in range(20):
            train = rng.normal(size=(57, 7))
            forecasts = rng.normal(size=(49, 7))
            truth = np.zeros_like(forecasts)
            self.assertEqual(metrics.mase(truth, forecasts, train),
                             metrics.mase(truth.T.copy().T, forecasts.T.copy().T, train.T.copy().T))

    def test_mase_rejects_invalid_scale(self):
        for series, period in (([2., 1., 3.], -1), ([1., np.nan, 3.], 1)):
            with self.subTest(period=period), self.assertRaises(ValueError):
                metrics.mase([1.], [0.], series, period)

    def test_mase_equals_one_for_the_naive_forecast(self):
        series = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 6.0])
        self.assertAlmostEqual(metrics.mase(series[1:], series[:-1], series, period=1), 1.0)

    def test_metric_reduction_is_independent_of_array_layout(self):
        values = np.random.default_rng(12).normal(size=(97, 83))
        values[::7] *= 1e5
        for metric in (metrics.mse, metrics.mae, metrics.rmse, metrics.smape):
            with self.subTest(metric=metric.__name__):
                first = metric(values, np.ones_like(values))
                other = np.asfortranarray(values)
                self.assertEqual(first, metric(other, np.ones_like(other)))

    def test_multidimensional_mean_is_over_every_element(self):
        y = np.zeros((2, 3, 4))
        p = np.ones((2, 3, 4)) * 2
        self.assertEqual(metrics.mse(y, p), 4.0)

    def test_shape_mismatch_nan_and_empty_are_refused(self):
        with self.assertRaises(ValueError):
            metrics.mse([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            metrics.mae([1.0, float("nan")], [1.0, 2.0])
        with self.assertRaises(ValueError):
            metrics.mse([], [])


class FromPredictions(unittest.TestCase):
    def test_large_integer_origin_losses_use_float64(self):
        frame = pd.DataFrame({"t0": [1], "y_true": [4_000_000_000], "y_pred": [0]})
        self.assertEqual(metrics.origin_losses(frame).iloc[0], metrics.mse(frame.y_true, frame.y_pred))


    def setUp(self):
        self.frame = pd.DataFrame({"t0": [10, 10, 11, 11], "y_true": [1.0, 2.0, 3.0, 4.0],
                                   "y_pred": [1.0, 1.0, 5.0, 2.0]})

    def test_recomputed_from_table(self):
        out = metrics.from_predictions(self.frame)
        self.assertAlmostEqual(out["mse"]["value"], 2.25)
        self.assertAlmostEqual(out["mae"]["value"], 1.25)
        self.assertEqual(out["mse"]["n_obs"], 4)
        self.assertEqual(out["mse"]["formula_ref"], "auditpapers.metrics.mse")
        self.assertEqual(len(out["mse"]["formula_sha256"]), 64)

    def test_formula_hash_is_stable_and_specific(self):
        self.assertEqual(metrics.formula_ref("mse"), metrics.formula_ref("mse"))
        self.assertNotEqual(metrics.formula_ref("mse")[1], metrics.formula_ref("mae")[1])

    def test_each_formula_hash_covers_its_helpers_in_a_fixed_order(self):
        """Final review R-0752: the functions hashed with each metric, and their order, are pinned.

        Every recorded `formula_sha256` was made from these sources in this order; another list or
        order would mark every stored metric as having a changed formula.
        """
        m = metrics
        parts = {"mse": (m._check, m._mean, m.mse), "mae": (m._check, m._mean, m.mae),
                 "rmse": (m._check, m._mean, m.mse, m.rmse), "smape": (m._check, m._mean, m.smape)}
        self.assertEqual(set(parts), set(metrics.METRICS))
        for name, functions in parts.items():
            with self.subTest(metric=name):
                source = "\n".join(inspect.getsource(function) for function in functions)
                self.assertEqual(metrics.formula_ref(name),
                                 (f"auditpapers.metrics.{name}", sha256_text_normalized(source)))

    def test_origin_losses(self):
        losses = metrics.origin_losses(self.frame, "squared_error")
        self.assertEqual(list(losses.index), [10, 11])
        self.assertAlmostEqual(losses.loc[10], 0.5)
        self.assertAlmostEqual(losses.loc[11], 4.0)
        self.assertAlmostEqual(metrics.origin_losses(self.frame, "absolute_error").loc[11], 2.0)


class BreakdownRecombination(unittest.TestCase):
    """Parts of an error breakdown weigh back to the metric with their sizes (numerics-P5).

    Seven origins cut in three periods give parts of 3, 2 and 2 origins (the earlier parts take
    the origins left over), so the plain mean of the period values is not the MSE. The test of
    the breakdown that says every breakdown recombines holds only because its table has six.
    """

    def setUp(self):
        rng = np.random.default_rng(8)
        origins = np.arange(100, 107)
        rows = [(origin, step, channel) for origin in origins for step in range(3) for channel in ("a", "b")]
        self.frame = pd.DataFrame(rows, columns=["t0", "step", "channel"])
        self.frame["y_true"] = rng.normal(size=len(rows))
        spread = 1.0 + (self.frame["t0"] - 100)                 # later origins err more
        self.frame["y_pred"] = self.frame["y_true"] + rng.normal(size=len(rows)) * spread
        self.whole = metrics.mse(self.frame["y_true"], self.frame["y_pred"])

    def test_periods_recombine_weighted_by_their_number_of_origins(self):
        period = metrics.error_breakdown(self.frame, "period")
        self.assertEqual(list(period.index), [1, 2, 3])
        sizes = [3, 2, 2]                                       # from the rule, not from the code
        self.assertAlmostEqual(float(np.average(period.to_numpy(), weights=sizes)), self.whole, places=12)
        self.assertGreater(abs(float(period.mean()) - self.whole), 1.0)

    def test_steps_and_channels_recombine_with_a_plain_mean(self):
        for by in ("step", "channel"):                          # parts of equal size
            with self.subTest(by=by):
                self.assertAlmostEqual(float(metrics.error_breakdown(self.frame, by).mean()), self.whole, places=12)

    def test_origin_losses_average_to_the_metric(self):
        self.assertAlmostEqual(float(metrics.origin_losses(self.frame).mean()), self.whole, places=12)


if __name__ == "__main__":
    unittest.main()
