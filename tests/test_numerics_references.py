"""Windows and training against references that do not come from the code under test (numerics-O3).

The ETTh1 window counts and borders are set against the formulas of the usual benchmark
loaders (training: 8640 - L - H + 1 windows; validation and test: 2880 - H + 1, their inputs
reaching back L rows), for six pairs of look-back and horizon. Training is set against itself
with every test row replaced by noise: it must not change by a single bit. The leakage checks
look at the inputs and the scaler; this looks at the whole training loop.
"""
import unittest

import numpy as np
from _util import ROOT  # noqa: F401

from auditpapers.data.ett import ETTH_ROWS, etth_split
from auditpapers.data.synthetic import make_series
from auditpapers.data.windows import prepare, proportional_split
from auditpapers.models.dlinear import DLinear

KWARGS = {"max_epochs": 3, "batch_size": 32, "learning_rate": 0.005, "patience": 3, "seed": 11}


class EtthWindows(unittest.TestCase):
    def test_counts_and_borders_match_the_benchmark_loaders(self):
        split = etth_split()
        self.assertEqual((split.train, split.val, split.test), ((0, 8640), (8640, 11520), (11520, 14400)))
        values = np.zeros((ETTH_ROWS, 7))
        for lookback, horizon in ((336, 96), (336, 192), (336, 336), (336, 720), (96, 96), (720, 720)):
            with self.subTest(lookback=lookback, horizon=horizon):
                prepared = prepare(values, split, lookback, horizon)
                train, val, test = (prepared.origins(name) for name in ("train", "val", "test"))
                self.assertEqual(len(train), 8640 - lookback - horizon + 1)
                self.assertEqual((len(val), len(test)), (2880 - horizon + 1, 2880 - horizon + 1))
                # first input row and last target row of each segment
                self.assertEqual((int(train[0]) - lookback, int(train[-1]) + horizon - 1), (0, 8639))
                self.assertEqual((int(val[0]), int(val[-1]) + horizon - 1), (8640, 11519))
                self.assertEqual((int(test[0]), int(test[-1]) + horizon - 1), (11520, 14399))


def _train(values: np.ndarray, split, epochs: int = 3):
    model = DLinear(48, 12, seed=11)
    history = model.fit(prepare(values, split, 48, 12), **{**KWARGS, "max_epochs": epochs})
    return model.params, history


class TrainingNeverSeesTheTestRows(unittest.TestCase):
    def setUp(self):
        self.values = make_series(1200, 3, seed=4)
        self.split = proportional_split(len(self.values))

    def test_dlinear_trains_to_the_same_bits_when_every_test_row_is_noise(self):
        start, end = self.split.test
        changed = self.values.copy()
        changed[start:end] = np.random.default_rng(9).normal(size=(end - start, 3)) * 50
        (first, history_first), (second, history_second) = _train(self.values, self.split), _train(changed, self.split)
        self.assertEqual(sorted(first), sorted(second))
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])
        self.assertEqual(history_first.epochs, history_second.epochs)
        self.assertEqual(history_first.best_epoch, history_second.best_epoch)

    def test_the_comparison_would_see_a_change_in_the_validation_rows(self):
        # The test above would also pass if training ignored its data: show that it does not.
        start, end = self.split.val
        changed = self.values.copy()
        changed[start:end] += 5.0
        (_, history_first), (_, history_second) = _train(self.values, self.split, 2), _train(changed, self.split, 2)
        self.assertEqual([e["train_loss"] for e in history_first.epochs], [e["train_loss"] for e in history_second.epochs])
        self.assertNotEqual([e["val_loss"] for e in history_first.epochs], [e["val_loss"] for e in history_second.epochs])


if __name__ == "__main__":
    unittest.main()
