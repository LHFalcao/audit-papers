"""A prediction table read back from Parquet and from the CSV fallback is the same, bit for bit (numerics-O3).

The metrics of a run are recomputed from its saved table (metrics.from_predictions). If the
CSV fallback (AUDITPAPERS_ALLOW_CSV=1) gave back other doubles than Parquet, a run saved as CSV
would recompute to another metric than the one recorded. The values here include the hard
cases of a decimal round trip: subnormals, the largest double, neighbours one ulp apart, the
float32 values a model writes, negative zero.
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from _util import ROOT  # noqa: F401

from auditpapers import metrics, tables
from auditpapers.predictions import predictions_frame


def _frame():
    rng = np.random.default_rng(42)
    n, horizon, channels = 40, 12, 3
    y_true = rng.normal(size=(n, horizon, channels))
    y_pred = rng.normal(size=(n, horizon, channels)).astype(np.float32).astype(np.float64)
    hard = np.array([5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, -0.0, 0.1, 1 / 3,
                     np.nextafter(1.0, 2.0), np.nextafter(1.0, 0.0), 123456789.12345679, -2.5e-17])
    y_true.reshape(-1)[: len(hard)] = hard
    y_pred.reshape(-1)[-len(hard):] = hard[::-1]
    return predictions_frame("run-1", "dlinear", np.arange(100, 100 + n), y_true, y_pred, ["HUFL", "OT", "07"])


@unittest.skipUnless(tables.parquet_available(), "pyarrow is not installed: only the CSV fallback exists here")
class ParquetAndCsv(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="auditpapers-test-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def both(self, frame):
        parquet, kind = tables.write_table(frame, self.root / "p" / "predictions")
        self.assertEqual(kind, "parquet")
        with mock.patch.object(tables, "parquet_available", return_value=False), \
                mock.patch.dict(os.environ, {"AUDITPAPERS_ALLOW_CSV": "1"}):
            csv, kind = tables.write_table(frame, self.root / "c" / "predictions")
        self.assertEqual(kind, "csv")
        return tables.read_table(parquet), tables.read_table(csv)

    def test_every_double_comes_back_with_the_same_bits(self):
        frame = _frame()
        from_parquet, from_csv = self.both(frame)
        for column in ("y_true", "y_pred"):
            with self.subTest(column=column):
                original = frame[column].to_numpy().view(np.int64)
                np.testing.assert_array_equal(from_parquet[column].to_numpy().view(np.int64), original)
                np.testing.assert_array_equal(from_csv[column].to_numpy().view(np.int64), original)

    def test_the_other_columns_come_back_the_same(self):
        frame = _frame()
        from_parquet, from_csv = self.both(frame)
        for column in ("run_id", "model", "window_id", "t0", "step", "channel"):
            with self.subTest(column=column):
                self.assertEqual(from_parquet[column].tolist(), frame[column].tolist())
                self.assertEqual(from_csv[column].tolist(), frame[column].tolist())
        self.assertEqual(from_csv["channel"].tolist()[:3], ["HUFL", "OT", "07"])   # "07" stays a string

    def test_the_metrics_recomputed_from_either_are_identical(self):
        frame = _frame()
        finite = (np.abs(frame["y_true"]) < 1e300) & (np.abs(frame["y_pred"]) < 1e300)   # squares stay finite
        frame = frame[finite].reset_index(drop=True)
        from_parquet, from_csv = self.both(frame)
        recorded = metrics.from_predictions(frame)
        for read in (from_parquet, from_csv):
            again = metrics.from_predictions(read)
            for name in ("mse", "mae"):
                self.assertEqual(again[name]["value"].hex(), recorded[name]["value"].hex(), name)


if __name__ == "__main__":
    unittest.main()
