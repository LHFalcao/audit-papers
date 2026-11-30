import unittest

import numpy as np
from _util import ROOT  # noqa: F401

from auditpapers.data.synthetic import make_series
from auditpapers.data.windows import StandardScaler, prepare, proportional_split
from auditpapers.models.dlinear import DLinear, moving_average
from auditpapers.models.naive import repeat_last, seasonal_naive


class MovingAverage(unittest.TestCase):
    def test_constant_series_is_unchanged(self):
        x = np.full((2, 20, 3), 7.0)
        np.testing.assert_allclose(moving_average(x, 5), x)

    def test_known_values_with_edge_replication(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0]).reshape(1, 5, 1)
        # padded: 1 1 2 3 4 5 5 -> means of 3
        np.testing.assert_allclose(moving_average(x, 3).ravel(), [4 / 3, 2, 3, 4, 14 / 3])

    def test_output_length_equals_input_length(self):
        self.assertEqual(moving_average(np.zeros((4, 336, 7)), 25).shape, (4, 336, 7))

    def test_even_kernel_is_refused(self):
        with self.assertRaises(ValueError):
            moving_average(np.zeros((1, 10, 1)), 4)


class DLinearModel(unittest.TestCase):
    def test_nonfinite_validation_loss_cannot_select_initial_weights(self):
        from unittest.mock import patch
        values = make_series(120)
        prepared = prepare(values, proportional_split(len(values)), 5, 2)
        model = DLinear(5, 2, kernel=3)
        with patch.object(model, "mse", return_value=float("nan")), self.assertRaises(FloatingPointError):
            model.fit(prepared, max_epochs=2, batch_size=8, learning_rate=0.01, patience=1, seed=1)


    def test_analytic_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(0)
        model = DLinear(12, 4, kernel=5, seed=1)
        x, y = rng.normal(size=(3, 12, 2)), rng.normal(size=(3, 4, 2))
        _, grads = model.loss_and_grads(x, y)
        self.assertEqual(set(model.params), {"w_seasonal", "b_seasonal", "w_trend", "b_trend"})
        for name, param in model.params.items():
            for _ in range(8):
                index = tuple(rng.integers(0, size) for size in param.shape)
                original = param[index]
                param[index] = original + 1e-6
                up = model.loss_and_grads(x, y)[0]
                param[index] = original - 1e-6
                down = model.loss_and_grads(x, y)[0]
                param[index] = original
                self.assertAlmostEqual((up - down) / 2e-6, grads[name][index], places=6)

    def test_prediction_shape(self):
        model = DLinear(48, 24, seed=0)
        self.assertEqual(model.predict(np.zeros((5, 48, 7))).shape, (5, 24, 7))

    def test_training_is_deterministic_and_beats_the_naive_baseline(self):
        values = make_series(1500, seed=1)
        prepared = prepare(values, proportional_split(len(values)), 48, 24)
        kwargs = {"max_epochs": 3, "batch_size": 32, "learning_rate": 0.005, "patience": 3, "seed": 7}
        first, second = DLinear(48, 24, seed=7), DLinear(48, 24, seed=7)
        history = first.fit(prepared, **kwargs)
        second.fit(prepared, **kwargs)
        origins = prepared.origins("test")
        x, y = prepared.inputs(origins), prepared.targets(origins)
        np.testing.assert_array_equal(first.predict(x), second.predict(x))
        self.assertLess(history.epochs[-1]["train_loss"], history.epochs[0]["train_loss"])
        self.assertLess(np.mean((first.predict(x) - y) ** 2), np.mean((repeat_last(x, 24) - y) ** 2))

    def test_different_seeds_give_different_models(self):
        self.assertFalse(np.array_equal(DLinear(8, 2, seed=1).params["w_trend"], DLinear(8, 2, seed=2).params["w_trend"]))

    def test_learning_rate_halves_each_epoch(self):
        values = make_series(900, seed=2)
        prepared = prepare(values, proportional_split(len(values)), 24, 12)
        history = DLinear(24, 12, seed=0).fit(prepared, max_epochs=3, batch_size=16, learning_rate=0.004,
                                              patience=9, seed=0)
        self.assertEqual([e["lr"] for e in history.epochs], [0.004, 0.002, 0.001])


class PartialTrainingBatch(unittest.TestCase):
    def test_short_training_segment_with_drop_last_disabled(self):
        values = np.arange(60.0).reshape(-1, 1)
        prepared = prepare(values, proportional_split(60), 4, 2)
        history = DLinear(4, 2, kernel=3).fit(
            prepared, max_epochs=1, batch_size=64, learning_rate=0.01, patience=1,
            seed=0, drop_last=False)
        self.assertEqual(history.best_epoch, 1)


class Naive(unittest.TestCase):
    def test_repeat_last(self):
        x = np.arange(12.0).reshape(1, 6, 2)
        np.testing.assert_array_equal(repeat_last(x, 3), np.tile(x[:, -1:, :], (1, 3, 1)))

    def test_seasonal_naive_repeats_the_last_season(self):
        x = np.arange(48.0).reshape(1, 48, 1)
        np.testing.assert_array_equal(seasonal_naive(x, 30, period=24).ravel(),
                                      np.concatenate([np.arange(24, 48), np.arange(24, 30)]).astype(float))


class Windows(unittest.TestCase):
    def test_etth_window_counts_match_the_protocol(self):
        from auditpapers.data.ett import etth_split
        prepared = prepare(np.zeros((17420, 7)) + np.arange(17420)[:, None], etth_split(), 336, 96)
        self.assertEqual(len(prepared.origins("train")), 8640 - 336 - 96 + 1)
        self.assertEqual(len(prepared.origins("val")), 2880 - 96 + 1)
        self.assertEqual(len(prepared.origins("test")), 2880 - 96 + 1)
        self.assertEqual(prepared.origins("test")[0], 11520)

    def test_inputs_end_where_targets_start(self):
        values = np.arange(200.0).reshape(100, 2)
        prepared = prepare(values, proportional_split(100), 5, 3)
        origin = prepared.origins("test")[:1]
        raw_in = prepared.inputs(origin) * prepared.scaler.std + prepared.scaler.mean
        raw_out = prepared.targets(origin) * prepared.scaler.std + prepared.scaler.mean
        np.testing.assert_allclose(raw_in[0, -1], values[origin[0] - 1])
        np.testing.assert_allclose(raw_out[0, 0], values[origin[0]])

    def test_scaler_uses_training_rows_only(self):
        values = np.concatenate([np.zeros((60, 1)), np.full((40, 1), 100.0)])
        scaler = StandardScaler.fit(values, (0, 60))
        self.assertEqual(scaler.mean[0], 0.0)
        self.assertEqual(scaler.fit_range, (0, 60))


if __name__ == "__main__":
    unittest.main()
