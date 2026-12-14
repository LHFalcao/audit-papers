"""The correction for multiple comparisons a study asks for: holm, bonferroni or none.

SciPy has neither (its `false_discovery_control` controls another rate), so they are written
here and checked against a published example (ADR-042): the worked example of the article
"Holm-Bonferroni method" of the English Wikipedia (read 2026-12-14): four p-values, the
adjusted ones, and which hypotheses are rejected at 0.05.
"""
import math
import unittest

from auditpapers.stats import multiple

PUBLISHED = [0.01, 0.04, 0.03, 0.005]
PUBLISHED_HOLM = [0.03, 0.06, 0.06, 0.02]


class Holm(unittest.TestCase):
    def test_the_published_example(self):
        adjusted = multiple.adjust(PUBLISHED, "holm")
        for got, said in zip(adjusted, PUBLISHED_HOLM, strict=True):
            self.assertAlmostEqual(got, said, places=12)
        self.assertEqual([p < 0.05 for p in adjusted], [True, False, False, True])

    def test_the_step_down_rule_gives_the_same_rejections(self):
        # The rule as the procedure states it: sorted, p(k) <= alpha / (m + 1 - k), stop at the first miss.
        for values in (PUBLISHED, [0.001, 0.02, 0.03, 0.2, 0.9], [0.04], [0.3, 0.3, 0.3], [0.012, 0.012, 0.03]):
            alpha, m = 0.05, len(values)
            order = sorted(range(m), key=lambda i: values[i])
            rejected = set()
            for k, i in enumerate(order, start=1):
                if values[i] > alpha / (m + 1 - k):
                    break
                rejected.add(i)
            adjusted = multiple.adjust(values, "holm")
            self.assertEqual({i for i in range(m) if adjusted[i] <= alpha}, rejected, values)

    def test_adjusted_values_stop_at_one_and_keep_the_order_given(self):
        self.assertEqual(multiple.adjust([0.9, 0.001, 0.6], "holm"), [1.0, 0.003, 1.0])

    def test_it_is_never_stricter_than_bonferroni(self):
        values = [0.2, 0.004, 0.03, 0.011, 0.5]
        for holm, bonferroni in zip(multiple.adjust(values, "holm"), multiple.adjust(values, "bonferroni"), strict=True):
            self.assertLessEqual(holm, bonferroni)


class TheOthers(unittest.TestCase):
    def test_bonferroni_multiplies_by_the_number_of_tests_and_stops_at_one(self):
        adjusted = multiple.adjust([0.01, 0.04, 0.03, 0.005, 0.5], "bonferroni")
        for got, said in zip(adjusted, [0.05, 0.2, 0.15, 0.025, 1.0], strict=True):
            self.assertAlmostEqual(got, said, places=12)

    def test_none_changes_nothing(self):
        self.assertEqual(multiple.adjust(PUBLISHED, "none"), PUBLISHED)

    def test_one_test_is_left_as_it_is(self):
        for correction in multiple.CORRECTIONS:
            self.assertEqual(multiple.adjust([0.03], correction), [0.03])

    def test_no_test_gives_nothing(self):
        self.assertEqual(multiple.adjust([], "holm"), [])


class Refused(unittest.TestCase):
    def test_a_correction_that_is_not_written(self):
        with self.assertRaises(ValueError) as caught:
            multiple.adjust([0.1], "hochberg")
        self.assertIn("hochberg", str(caught.exception))

    def test_a_value_that_is_not_a_probability(self):
        for wrong in (-0.1, 1.2, math.nan, None, "0.1", True):
            with self.assertRaises(ValueError, msg=repr(wrong)):
                multiple.adjust([0.2, wrong], "holm")


if __name__ == "__main__":
    unittest.main()
