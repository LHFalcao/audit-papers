"""A results table: what it refuses, what it shows as missing, and that its text is stable."""

import unittest

from _util import ROOT  # noqa: F401 - puts src on the path

from auditpapers import results_table as rt

SEEDS = [1, 2, 3]


def row(cell, model, seed, value, metric="mse", scale="standardized"):
    return {"cell": cell, "model": model, "metric": metric, "seed": seed, "value": value,
            "metric_id": f"met_{cell}_{model}_{metric}_{seed}", "scale": scale}


def rows():
    found = []
    for cell, shift in (("ETTh1-336-96", 0.0), ("ETTh1-336-192", 0.05)):
        found += [row(cell, "DLinear", seed, 0.375 + shift + 0.001 * seed) for seed in SEEDS]
        found += [row(cell, "PatchTST", seed, 0.370 + shift + 0.002 * seed) for seed in SEEDS]
        found.append(row(cell, "Repeat", None, 1.295 + shift))
    return found


def planned():
    return [{"cell": cell, "model": model, "seed": seed}
            for cell in ("ETTh1-336-96", "ETTh1-336-192")
            for model, seeds in (("DLinear", SEEDS), ("PatchTST", SEEDS), ("Repeat", [None])) for seed in seeds]


class Built(unittest.TestCase):
    def test_mean_spread_and_the_rows_behind_each_number(self):
        table = rt.build(rows(), "mse", planned=planned())
        self.assertEqual(table.cells, ("ETTh1-336-96", "ETTh1-336-192"))
        self.assertEqual(table.models, ("DLinear", "PatchTST", "Repeat"))
        entry = table.entry("ETTh1-336-96", "DLinear")
        self.assertAlmostEqual(entry.value, 0.377)
        self.assertAlmostEqual(entry.std, 0.001)
        self.assertEqual(entry.n, 3)
        self.assertEqual(entry.metric_ids, tuple(f"met_ETTh1-336-96_DLinear_mse_{s}" for s in SEEDS))
        single = table.entry("ETTh1-336-96", "Repeat")
        self.assertEqual((single.n, single.std, single.complete), (1, None, True))

    def test_the_median_is_another_table(self):
        skewed = [*rows(), row("ETTh1-336-96", "DLinear", 4, 9.0)]
        mean = rt.build(skewed, "mse").entry("ETTh1-336-96", "DLinear").value
        median = rt.build(skewed, "mse", aggregate="median_over_seeds").entry("ETTh1-336-96", "DLinear").value
        self.assertGreater(mean, 2.0)
        self.assertAlmostEqual(median, 0.3775)
        self.assertNotEqual(rt.build(skewed, "mse").sha256,
                            rt.build(skewed, "mse", aggregate="median_over_seeds").sha256)

    def test_the_number_of_an_entry_is_the_center_of_its_seeds_that_the_judge_reads(self):
        skewed = [*rows(), row("ETTh1-336-96", "DLinear", 4, 9.0)]
        values = [r["value"] for r in skewed if (r["cell"], r["model"]) == ("ETTh1-336-96", "DLinear")]
        for aggregate in rt.AGGREGATES:
            entry = rt.build(skewed, "mse", aggregate=aggregate).entry("ETTh1-336-96", "DLinear")
            self.assertEqual(entry.value, rt.center(values, aggregate))
        self.assertEqual(rt.center(values), rt.center(values, "mean_over_seeds"))
        with self.assertRaises(rt.TableError):
            rt.center(values, "trimmed_mean")

    def test_the_spread_of_an_entry_is_the_sample_standard_deviation_of_its_seeds(self):
        # numerics-P4: one function for the spread across seeds, with n - 1 (ADR-057).
        values = [0.3919, 0.3739, 0.3742, 0.3794, 0.3718]
        self.assertAlmostEqual(rt.spread(values), 0.0081328, places=7)
        self.assertIsNone(rt.spread([0.4]))
        table = rt.build([row("c", "A", seed, value) for seed, value in enumerate(values, start=1)], "mse")
        self.assertEqual(table.entry("c", "A").std, rt.spread(values))

    def test_the_order_of_the_rows_changes_nothing(self):
        table = rt.build(rows(), "mse", planned=planned())
        again = rt.build(list(reversed(rows())), "mse", planned=planned())
        self.assertEqual(table.sha256, again.sha256)
        self.assertEqual(rt.to_markdown(table), rt.to_markdown(again))
        self.assertEqual(rt.to_latex(table), rt.to_latex(again))


class Refused(unittest.TestCase):
    def test_two_rows_for_one_run_are_not_averaged_in(self):
        twice = [*rows(), {**row("ETTh1-336-96", "DLinear", 1, 0.5), "metric_id": "met_rerun"}]
        with self.assertRaisesRegex(rt.TableError, "two rows of 'mse' for DLinear on ETTh1-336-96, seed 1"):
            rt.build(twice, "mse")

    def test_scales_are_not_mixed(self):
        mixed = [*rows(), row("ETTh1-336-720", "DLinear", 1, 12.0, scale="original")]
        with self.assertRaisesRegex(rt.TableError, "different scales"):
            rt.build(mixed, "mse")

    def test_a_value_that_is_not_a_number(self):
        for value in (float("nan"), float("inf"), None, "0.3", True):
            with self.assertRaisesRegex(rt.TableError, "not a number"):
                rt.build([*rows(), row("ETTh1-336-96", "Linear", 1, value)], "mse")

    def test_a_run_that_was_never_planned(self):
        with self.assertRaisesRegex(rt.TableError, "was not planned"):
            rt.build([*rows(), row("ETTh1-336-96", "DLinear", 99, 0.3)], "mse", planned=planned())

    def test_a_metric_with_no_row_and_an_unknown_aggregate(self):
        with self.assertRaisesRegex(rt.TableError, "no row"):
            rt.build(rows(), "mae")
        with self.assertRaisesRegex(rt.TableError, "unknown aggregate"):
            rt.build(rows(), "mse", aggregate="best_seed")


class Shown(unittest.TestCase):
    def test_rounding_is_half_to_even_on_the_decimal_expansion(self):
        self.assertEqual([rt.shown(v, 3) for v in (0.3765, 0.3775, 0.37749, 1.0, 0.0004)],
                         ["0.376", "0.378", "0.377", "1.000", "0.000"])

    def test_a_value_with_more_digits_than_the_default_context_holds_is_printed_in_full(self):
        """Final review R-0108: a value of 1e25 at three decimals needs 29 digits, so shown raised
        decimal.InvalidOperation under the default context of 28 and no table could be written."""
        self.assertEqual(rt.shown(1e25, 3), "10000000000000000000000000.000")
        large = [row("c", "A", 1, 1e25), row("c", "B", 1, 3e25)]
        self.assertIn("| c | **10000000000000000000000000.000** | 30000000000000000000000000.000 |",
                      rt.to_markdown(rt.build(large, "mse")))

    def test_the_best_of_a_cell_is_marked_and_a_tie_at_the_digits_shown_marks_both(self):
        table = rt.build(rows(), "mse", planned=planned())
        self.assertEqual(rt.best(table, "ETTh1-336-96", 3), ("PatchTST",))
        tied = [row("c", "A", 1, 0.37712), row("c", "A", 2, 0.37712), row("c", "B", 1, 0.37749),
                row("c", "B", 2, 0.37749), row("c", "C", 1, 0.9), row("c", "C", 2, 0.9)]
        self.assertEqual(rt.best(rt.build(tied, "mse"), "c", 3), ("A", "B"))
        self.assertEqual(rt.best(rt.build(tied, "mse"), "c", 5), ("A",))
        self.assertEqual(rt.best(rt.build(tied, "mse", lower_is_better=False), "c", 3), ("C",))

    def test_a_cell_with_seeds_missing_is_marked_and_cannot_be_the_best(self):
        partial = [r for r in rows() if not (r["model"] == "PatchTST" and r["cell"] == "ETTh1-336-96"
                                             and r["seed"] in (2, 3))]
        table = rt.build(partial, "mse", planned=planned())
        entry = table.entry("ETTh1-336-96", "PatchTST")
        self.assertEqual((entry.n, entry.missing_seeds, entry.complete), (1, (2, 3), False))
        self.assertEqual(rt.best(table, "ETTh1-336-96", 3), ("DLinear",))
        text = rt.to_markdown(table)
        self.assertIn("| ETTh1-336-96 | **0.377 +/- 0.001** | 0.372* | 1.295 |", text)
        self.assertIn("* PatchTST on ETTh1-336-96: 1 run(s); seeds 2, 3 did not return", text)

    def test_a_planned_cell_with_no_run_is_printed_as_missing(self):
        without = [r for r in rows() if not (r["model"] == "PatchTST" and r["cell"] == "ETTh1-336-192")]
        table = rt.build(without, "mse", planned=planned())
        self.assertIsNone(table.entry("ETTh1-336-192", "PatchTST"))
        self.assertIn("| ETTh1-336-192 | **0.427 +/- 0.001** | n/a | 1.345 |", rt.to_markdown(table))
        self.assertIn("* no run: PatchTST on ETTh1-336-192", rt.to_markdown(table))
        self.assertIn(" & -- & ", rt.to_latex(table))
        unplanned = rt.build(without, "mse")
        self.assertEqual(unplanned.models, ("DLinear", "PatchTST", "Repeat"))

    def test_latex_marks_the_best_and_names_the_table(self):
        table = rt.build(rows(), "mse", planned=planned())
        text = rt.to_latex(table, with_spread=False)
        self.assertIn(r"ETTh1-336-96 & 0.377 & \textbf{0.374} & 1.295 \\", text)
        self.assertIn(f"% table {table.sha256}", text)
        self.assertIn(r"\toprule", text)

    def test_one_model_alone_is_not_called_the_best(self):
        alone = [row("c", "A", 1, 0.5), row("c", "A", 2, 0.6)]
        self.assertEqual(rt.best(rt.build(alone, "mse"), "c", 3), ())
        self.assertNotIn("**", rt.to_markdown(rt.build(alone, "mse")))


if __name__ == "__main__":
    unittest.main()
