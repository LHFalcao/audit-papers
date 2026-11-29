import unittest

import numpy as np
from _util import ROOT  # noqa: F401

from auditpapers import leakage
from auditpapers.data.ett import ETT_COLUMNS
from auditpapers.data.synthetic import make_series
from auditpapers.data.windows import LEAK_VARIANTS, Split, StandardScaler, prepare, proportional_split
from auditpapers.models.naive import repeat_last
from auditpapers.predictions import predictions_frame

L, H = 48, 24


def _frame(prepared):
    origins = prepared.origins("test")
    x, y = prepared.inputs(origins), prepared.targets(origins)
    return predictions_frame("run_x", "Repeat", origins, y, repeat_last(x, H), ETT_COLUMNS)


class Detector(unittest.TestCase):
    def setUp(self):
        self.values = make_series(1500, seed=1)
        self.split = proportional_split(len(self.values))

    def _report(self, leak):
        fn = lambda array: prepare(array, self.split, L, H, leak=leak)  # noqa: E731
        return leakage.run_all(self.values, fn, self.split, ETT_COLUMNS, _frame(fn(self.values)))

    def test_clean_pipeline_passes_every_check(self):
        report = self._report(None)
        self.assertTrue(report.passed, report.to_dict())
        self.assertEqual(report.checks_run, ["split", "scaler", "future", "predictions"])

    def test_every_planted_leak_is_detected(self):
        for leak in LEAK_VARIANTS:
            with self.subTest(leak=leak):
                self.assertFalse(self._report(leak).passed)

    def test_scaler_fitted_on_everything(self):
        checks = {f.check for f in self._report("scaler_full").findings}
        self.assertTrue({"scaler", "future", "predictions"} <= checks)

    def test_input_window_reaching_into_the_target(self):
        findings = self._report("future_input").findings
        self.assertEqual({f.check for f in findings}, {"future"})
        self.assertFalse(findings[0].evidence["scaler_changed"])

    def test_test_targets_overlapping_training(self):
        checks = {f.check for f in self._report("split_overlap").findings}
        self.assertTrue({"split", "predictions"} <= checks)


class IndividualChecks(unittest.TestCase):
    def test_split_overlap_and_order(self):
        self.assertEqual(leakage.check_split(Split((0, 600), (600, 800), (800, 1000)), 1000, L, H), [])
        self.assertTrue(leakage.check_split(Split((0, 600), (550, 800), (800, 1000)), 1000, L, H))
        self.assertTrue(leakage.check_split(Split((0, 600), (600, 800), (800, 1200)), 1000, L, H))
        self.assertTrue(leakage.check_split(Split((0, 50), (50, 800), (800, 1000)), 1000, L, H))

    def test_scaler_compared_with_train_only_statistics(self):
        values = make_series(600, seed=3)
        split = proportional_split(600)
        self.assertEqual(leakage.check_scaler(values, split, StandardScaler.fit(values, split.train)), [])
        finding = leakage.check_scaler(values, split, StandardScaler.fit(values, (0, 600)))[0]
        self.assertIn("whole series", finding.message)
        other = leakage.check_scaler(values, split, StandardScaler.fit(values, (0, 500)))[0]
        self.assertIn("differ", other.message)

    def test_misaligned_targets_are_detected(self):
        values = make_series(1500, seed=1)
        split = proportional_split(len(values))
        prepared = prepare(values, split, L, H)
        frame = _frame(prepared)
        self.assertEqual(leakage.check_predictions(frame, values, split, L, H, ETT_COLUMNS), [])
        shifted = frame.copy()
        shifted["y_true"] = np.roll(shifted["y_true"].to_numpy(), len(ETT_COLUMNS))   # one step off
        self.assertTrue(leakage.check_predictions(shifted, values, split, L, H, ETT_COLUMNS))

    def test_predictions_outside_the_test_range_are_detected(self):
        values = make_series(1500, seed=1)
        split = proportional_split(len(values))
        frame = _frame(prepare(values, split, L, H))
        moved = frame.copy()
        moved["t0"] = moved["t0"] - 600
        finding = leakage.check_predictions(moved, values, split, L, H, ETT_COLUMNS)[0]
        self.assertGreater(finding.evidence["rows_inside_train_range"], 0)


if __name__ == "__main__":
    unittest.main()
