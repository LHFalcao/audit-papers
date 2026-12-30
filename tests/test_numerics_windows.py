"""The proportional split in exact arithmetic (numerics-P7).

The border of validation and test was int(n * (r0 + r1)) in binary floating point: 0.7 + 0.1
is 0.7999999999999999, so with ratios 0.7, 0.1, 0.2 the border fell one row short for 7,712
of the sizes 1 to 60,000 (1,000 rows gave validation (700, 799); 10 rows an empty one). Every
caller uses the default ratios, whose borders must not move: no recorded split changes.
Ratios written as float fractions (1/3, 1/6) must keep the borders they had: reading 1/3 as
the decimal 0.3333333333333333 put every border at a multiple of 3 one row short (numerics-R1).
"""
import unittest
from fractions import Fraction

import numpy as np
from _util import ROOT  # noqa: F401

from auditpapers.data.windows import Split, proportional_split


def _as_it_was(n_rows: int, ratios=(0.6, 0.2, 0.2)) -> Split:
    """The function before numerics-P7, kept here to show the default borders did not move."""
    a = int(n_rows * ratios[0])
    b = int(n_rows * (ratios[0] + ratios[1]))
    return Split((0, a), (a, b), (b, n_rows))


class ProportionalSplit(unittest.TestCase):
    def test_seven_one_two(self):
        self.assertEqual(proportional_split(1000, (0.7, 0.1, 0.2)), Split((0, 700), (700, 800), (800, 1000)))
        self.assertEqual(proportional_split(10, (0.7, 0.1, 0.2)), Split((0, 7), (7, 8), (8, 10)))

    def test_the_borders_are_the_floors_of_the_exact_products(self):
        for ratios in ((0.7, 0.1, 0.2), (0.7, 0.15, 0.15), (0.7, 0.2, 0.1), (0.8, 0.1, 0.1), (0.5, 0.25, 0.25)):
            exact = [Fraction(round(ratio * 100), 100) for ratio in ratios]   # 0.7 read as seventy hundredths
            wrong = []
            for n in range(1, 4_001):
                split = proportional_split(n, ratios)
                if (split.train[1], split.val[1]) != (n * exact[0] // 1, n * (exact[0] + exact[1]) // 1):
                    wrong.append(n)
            self.assertEqual(wrong, [], ratios)

    def test_ratios_written_as_float_fractions_are_read_as_those_fractions(self):
        # 1/3 as a double is 0.333...3, just below one third; read as that decimal, 3 rows would get an
        # empty training range. The function before numerics-P7 gave thirds right, and still must.
        thirds, sixths = (1 / 3, 1 / 3, 1 / 3), (2 / 3, 1 / 6, 1 / 6)
        self.assertEqual(proportional_split(3, thirds), Split((0, 1), (1, 2), (2, 3)))
        self.assertEqual(proportional_split(300, thirds), Split((0, 100), (100, 200), (200, 300)))
        self.assertEqual(proportional_split(6, sixths), Split((0, 4), (4, 5), (5, 6)))
        self.assertEqual(proportional_split(600, sixths), Split((0, 400), (400, 500), (500, 600)))
        # Every size up to 6,000, against borders counted by hand-written fractions, not by the code's reading.
        for ratios, exact in ((thirds, (Fraction(1, 3), Fraction(1, 3))), (sixths, (Fraction(2, 3), Fraction(1, 6))),
                              ((1 / 7, 3 / 7, 3 / 7), (Fraction(1, 7), Fraction(3, 7)))):
            wrong = [n for n in range(1, 6_001)
                     if (proportional_split(n, ratios).train[1], proportional_split(n, ratios).val[1])
                     != (n * exact[0] // 1, n * (exact[0] + exact[1]) // 1)]
            self.assertEqual(wrong, [], ratios)

    def test_a_long_decimal_is_read_as_the_decimal_it_is_written_as(self):
        # No fraction with a denominator up to a million rounds to 0.123456789: it is read as written.
        self.assertEqual(proportional_split(10**9, (0.123456789, 0.5, 0.376543211)).train, (0, 123_456_789))
        self.assertEqual(proportional_split(10**9 - 1, (0.123456789, 0.5, 0.376543211)).train, (0, 123_456_788))

    def test_the_default_ratios_give_the_borders_they_always_gave(self):
        # pilot.py, agentrun.py and remote_smoke.py call it with the default: their splits do not move.
        # Every size up to 30,000 and a fixed sample up to 300,000 (all of 1..300,000 were checked
        # once when the change was made, in 9 seconds: none moved).
        sizes = list(range(1, 30_001)) + list(np.random.default_rng(7).integers(30_001, 300_001, size=3_000))
        moved = [int(n) for n in sizes if proportional_split(int(n)) != _as_it_was(int(n))]
        self.assertEqual(moved, [])

    def test_the_ranges_cover_every_row_once_and_in_order(self):
        for n in (1, 2, 3, 10, 999, 17_420):
            for ratios in ((0.6, 0.2, 0.2), (0.7, 0.1, 0.2), (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))):
                split = proportional_split(n, ratios)
                self.assertEqual((split.train[0], split.train[1], split.val[1], split.test[1]),
                                 (0, split.val[0], split.test[0], n))
                self.assertTrue(0 <= split.train[1] <= split.val[1] <= split.test[1])
        self.assertEqual(proportional_split(3, (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))),
                         Split((0, 1), (1, 2), (2, 3)))


if __name__ == "__main__":
    unittest.main()
