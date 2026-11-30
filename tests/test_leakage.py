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
    def test_prediction_check_requires_at_least_one_sample(self):
        prepared = prepare(self.values, self.split, L, H)
        with self.assertRaises(ValueError):
            leakage.check_predictions(_frame(prepared), self.values, self.split, L, H, ETT_COLUMNS, sample=0)

    def test_future_check_requires_at_least_one_probe(self):
        values = np.ones((100, 1))
        with self.assertRaises(ValueError):
            leakage.check_future_invariance(lambda v: prepare(v, proportional_split(100), 4, 2),
                                            values, n_probes=0)

    def test_ett_requires_consecutive_hourly_timestamps(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import pandas as pd
        from auditpapers.data.ett import load_ett

        for dates in (["2020-01-01", "2020-01-01"], ["2020-01-01", "2020-01-02"]):
            with self.subTest(dates=dates), TemporaryDirectory() as tmp:
                path = Path(tmp) / "series.csv"
                pd.DataFrame({"date": dates, **dict.fromkeys(ETT_COLUMNS, [1., 2.])}).to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    load_ett(path)


    def test_scaler_fit_range_matters_when_statistics_coincide(self):
        values = np.ones((100, 1))
        split = proportional_split(100)
        self.assertTrue(leakage.check_scaler(values, split, StandardScaler.fit(values, (0, 100))))

    def test_integer_inputs_can_be_probed(self):
        values = np.arange(100).reshape(-1, 1)
        def pipeline(array):
            return prepare(array, proportional_split(100), 4, 2)
        self.assertEqual(leakage.check_future_invariance(pipeline, values), [])


    def setUp(self):
        self.values = make_series(1500, seed=1)
        self.split = proportional_split(len(self.values))

    def _report(self, leak):
        fn = lambda array: prepare(array, self.split, L, H, leak=leak)  # noqa: E731
        return leakage.run_all(self.values, fn, self.split, ETT_COLUMNS, _frame(fn(self.values)))

    def test_incomplete_test_period_fails_coverage(self):
        prepared = prepare(self.values, self.split, L, H)
        frame = _frame(prepared)
        only_one_origin = frame[frame.t0 == frame.t0.min()]
        self.assertTrue(leakage.check_predictions(only_one_origin, self.values, self.split, L, H, ETT_COLUMNS))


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


class MemoryLayout(unittest.TestCase):
    """A table read by pandas is column-major. The pipeline must not depend on that."""

    def setUp(self):
        self.values = make_series(1500, seed=1) * 7.3 + 11.1          # values that do not sum exactly
        self.split = proportional_split(len(self.values))
        self.column_major = np.asfortranarray(self.values)
        self.assertFalse(self.column_major.flags["C_CONTIGUOUS"])

    def test_scaler_is_bit_identical_for_both_layouts(self):
        a = StandardScaler.fit(self.values, self.split.train)
        b = StandardScaler.fit(self.column_major, self.split.train)
        np.testing.assert_array_equal(a.mean, b.mean)
        np.testing.assert_array_equal(a.std, b.std)
        np.testing.assert_array_equal(prepare(self.values, self.split, L, H).scaled,
                                      prepare(self.column_major, self.split, L, H).scaled)

    def test_clean_pipeline_on_column_major_data_is_not_reported_as_a_leak(self):
        fn = lambda array: prepare(array, self.split, L, H)  # noqa: E731
        report = leakage.run_all(self.column_major, fn, self.split, ETT_COLUMNS)
        self.assertTrue(report.passed, report.to_dict())

    def test_ett_loader_returns_row_major_values_parsed_exactly(self):
        import tempfile
        from pathlib import Path
        from auditpapers.data.ett import load_ett
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ETTh1.csv"
            rows = ["date," + ",".join(ETT_COLUMNS)]
            numbers = [5.827000141143799, 2.009000062942505, 1.5989999771118164, 0.4620000123977661,
                       4.203000068664552, 1.3400000333786009, 30.5310001373291]
            for hour in range(3):
                rows.append(f"2016-07-01 0{hour}:00:00," + ",".join(repr(n + hour) for n in numbers))
            path.write_text("\n".join(rows) + "\n", encoding="utf-8")
            _, values = load_ett(path)
        self.assertTrue(values.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(values[0], np.array(numbers))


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
