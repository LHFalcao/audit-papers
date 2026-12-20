"""Where the error of a forecast lies: by forecast step, by channel, by period of the forecast origin.

A pure function over a saved prediction table. The numbers are made up and small enough to do by hand:
six origins, two steps, two channels, with the error set by the row's place.
"""
import unittest

import numpy as np
import pandas as pd

from auditpapers import metrics


def table(origins=6, error=lambda origin, step, channel: 1.0):
    rows = [{"t0": 100 + 10 * origin, "step": step, "channel": channel, "y_true": 0.0,
             "y_pred": float(error(origin, step, channel))}
            for origin in range(origins) for step in (1, 2) for channel in ("a", "b")]
    return pd.DataFrame(rows)


class ByStep(unittest.TestCase):
    def test_the_mean_loss_of_each_step_in_order(self):
        found = metrics.error_breakdown(table(error=lambda o, s, c: s), "step")
        self.assertEqual(list(found.index), [1, 2])
        self.assertEqual(list(found), [1.0, 4.0])

    def test_the_absolute_error_when_asked(self):
        found = metrics.error_breakdown(table(error=lambda o, s, c: -s), "step", "absolute_error")
        self.assertEqual(list(found), [1.0, 2.0])


class ByChannel(unittest.TestCase):
    def test_the_mean_loss_of_each_channel(self):
        found = metrics.error_breakdown(table(error=lambda o, s, c: 3.0 if c == "b" else 1.0), "channel")
        self.assertEqual(list(found.index), ["a", "b"])
        self.assertEqual(list(found), [1.0, 9.0])


class ByPeriod(unittest.TestCase):
    def test_the_origins_in_order_are_cut_in_three_and_each_third_has_its_mean_loss(self):
        found = metrics.error_breakdown(table(error=lambda o, s, c: o // 2 + 1), "period")
        self.assertEqual(list(found.index), [1, 2, 3])
        self.assertEqual(list(found), [1.0, 4.0, 9.0])

    def test_the_order_of_the_rows_does_not_matter(self):
        frame = table(error=lambda o, s, c: o // 2 + 1)
        shuffled = frame.sample(frac=1.0, random_state=7).reset_index(drop=True)
        self.assertEqual(list(metrics.error_breakdown(shuffled, "period")), [1.0, 4.0, 9.0])

    def test_a_number_of_origins_that_three_does_not_divide_gives_the_earlier_thirds_one_more(self):
        # seven origins: three, two, two
        found = metrics.error_breakdown(table(origins=7, error=lambda o, s, c: 2.0 if o < 3 else 1.0), "period")
        self.assertEqual(list(found), [4.0, 1.0, 1.0])

    def test_fewer_than_three_origins_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            metrics.error_breakdown(table(origins=2), "period")
        self.assertIn("three", str(caught.exception))


class Together(unittest.TestCase):
    def test_every_breakdown_weighs_back_to_the_metric_of_the_table(self):
        frame = table(error=lambda o, s, c: o + s + (2 if c == "b" else 0))
        whole = metrics.mse(frame["y_true"], frame["y_pred"])
        for by in ("step", "channel"):                # every step and every channel has as many rows
            found = metrics.error_breakdown(frame, by)
            self.assertAlmostEqual(float(found.mean()), whole, places=12, msg=by)

    def test_the_periods_weigh_back_by_the_origins_each_one_has(self):
        # Seven origins are cut in three, two and two: the plain mean of the three periods is not the
        # metric of the table (it was, by chance, with six origins cut evenly), their weighted mean is.
        frame = table(origins=7, error=lambda o, s, c: o + s + (2 if c == "b" else 0))
        whole = metrics.mse(frame["y_true"], frame["y_pred"])
        found = metrics.error_breakdown(frame, "period")
        self.assertAlmostEqual(float(np.average(found, weights=[3, 2, 2])), whole, places=12)
        self.assertNotAlmostEqual(float(found.mean()), whole, places=3)

    def test_an_unknown_breakdown_or_loss_is_refused(self):
        with self.assertRaises(ValueError):
            metrics.error_breakdown(table(), "seed")
        with self.assertRaises(ValueError):
            metrics.error_breakdown(table(), "step", "log_error")

    def test_a_table_without_the_column_is_refused_and_the_column_is_named(self):
        with self.assertRaises(ValueError) as caught:
            metrics.error_breakdown(table().drop(columns=["channel"]), "channel")
        self.assertIn("channel", str(caught.exception))

    def test_a_value_that_is_not_a_number_is_refused(self):
        frame = table()
        frame.loc[0, "y_pred"] = float("nan")
        with self.assertRaises(ValueError):
            metrics.error_breakdown(frame, "step")
