"""The self-containment check on a claim: it must read correctly without its source next to it.

A filter for mistakes, not a proof. The texts are made up; the two long ones have the shape of the
claims the study and the agents' experiment write.
"""
import unittest

from auditpapers import claim_lint

REPRODUCTION = ("Studied: MSE = 0.3800 (mean of 3 run(s), std 0.0103) on Series, horizon 96, lookback 336. "
                "Published: 0.375. Tolerance: 5% relative (0.3563 to 0.3938). Result within the tolerance.")
MECHANISM = ("Studied: the split of the input into trend and remainder explains the MSE of 0.3800 (mean of 3 "
             "run(s), std 0.0103) on Series, horizon 96, lookback 336. Without it (Ablated): 0.3802 (mean of 3 "
             "run(s), std 0.0056).")
CELL = {"model": "Studied", "dataset": "Series", "horizon": 96}


def rules(text, **known):
    return [finding.rule for finding in claim_lint.check(text, **known)]


class ReadsOnItsOwn(unittest.TestCase):
    def test_the_claims_the_system_writes_pass(self):
        for text in (REPRODUCTION, MECHANISM):
            self.assertEqual(claim_lint.check(text, **CELL), [], text)

    def test_a_plain_claim_with_nothing_known_about_it_passes(self):
        self.assertEqual(rules("Studied reaches an MSE of 0.38 on Series at horizon 96."), [])

    def test_a_claim_with_no_number_needs_no_metric(self):
        self.assertEqual(rules("Studied was not run on Series."), [])


class SomethingOutsideTheText(unittest.TestCase):
    def test_each_form_is_found(self):
        for text in ("As shown above, Studied reaches an MSE of 0.38.",
                     "Studied reaches an MSE of 0.38, as noted in the previous section.",
                     "Studied reaches an MSE of 0.38 (see Table 2).",
                     "Studied reaches the MSE of Figure 3.",
                     "Studied reaches the MSE in the table below.",
                     "Of Studied and Ablated, the former has the lower MSE.",
                     "Studied beats the aforementioned baseline on MSE."):
            self.assertEqual(rules(text), ["C001"], text)

    def test_the_finding_quotes_what_it_found(self):
        finding = claim_lint.check("Studied reaches an MSE of 0.38 (see Table 2).")[0]
        self.assertIn("Table 2", finding.excerpt)
        self.assertIn("outside the text", finding.message)

    def test_words_that_only_look_like_it_pass(self):
        for text in ("Studied stays above the tolerance of the published MSE.",
                     "Studied has an MSE below 0.40 on Series.",
                     "The results table of the study has Studied at an MSE of 0.38."):
            self.assertEqual(rules(text), [], text)


class APronounWithNothingBefore(unittest.TestCase):
    def test_a_claim_that_opens_with_one_is_found(self):
        for opening in ("It", "This", "These", "They", "Its", "Their", "That", "Those", "Such"):
            text = f"{opening} MSE of 0.38 on Series is within the tolerance."
            self.assertEqual(rules(text), ["C002"], text)

    def test_one_later_in_the_text_passes(self):
        self.assertEqual(rules("Studied reaches an MSE of 0.38 on Series, and it is within the tolerance."), [])

    def test_a_word_that_only_starts_like_one_passes(self):
        self.assertEqual(rules("Italy's series give Studied an MSE of 0.38."), [])


class TheCellIsNamed(unittest.TestCase):
    def test_each_missing_name_is_a_finding_that_says_which(self):
        found = claim_lint.check("The model reaches an MSE of 0.38.", **CELL)
        self.assertEqual([finding.rule for finding in found], ["C003", "C003", "C003"])
        said = " ".join(finding.message for finding in found)
        for word in ("model 'Studied'", "dataset 'Series'", "horizon 96"):
            self.assertIn(word, said)

    def test_the_horizon_is_a_whole_number_of_the_text(self):
        text = "Studied reaches an MSE of 0.3896 on Series with 1960 origins."
        self.assertEqual(rules(text, **CELL), ["C003"])
        self.assertEqual(rules("Studied reaches an MSE of 0.38 on Series at horizon 96.", **CELL), [])

    def test_a_horizon_glued_to_a_letter_is_not_named(self):
        """Final review R-0369: the 1 at the end of a dataset name counted as naming horizon 1."""
        found = claim_lint.check("DLinear reaches an MSE of 0.375 on ETTh1.", model="DLinear", dataset="ETTh1",
                                 horizon=1)
        self.assertEqual([finding.message for finding in found], ["does not name the horizon 1 of its cell"])

    def test_only_what_is_known_is_asked_for(self):
        self.assertEqual(rules("Studied reaches an MSE of 0.38.", model="Studied"), [])
        self.assertEqual(rules("Studied reaches an MSE of 0.38.", dataset="Series"), ["C003"])


class ANumberHasItsMetric(unittest.TestCase):
    def test_a_decimal_or_a_percentage_with_no_metric_named_is_found(self):
        for text in ("Studied reaches 0.38 on Series.", "Studied is 2.5% better than Ablated on Series."):
            self.assertEqual(rules(text), ["C004"], text)

    def test_a_decimal_percentage_is_quoted_with_its_sign(self):
        """Final review R-0367: the finding quoted '2.5% better' as the number 2.5, without its sign."""
        finding = claim_lint.check("Studied is 2.5% better than Ablated on Series.")[0]
        self.assertEqual(finding.excerpt, "2.5%")
        self.assertIn("the number 2.5%", finding.message)

    def test_a_whole_number_is_not_a_measurement(self):
        self.assertEqual(rules("Studied was run with 3 seeds on Series at horizon 96."), [])

    def test_the_metrics_of_the_claim_are_the_names_looked_for_when_given(self):
        text = "Studied reaches an MSE of 0.38 on Series."
        self.assertEqual(rules(text, metrics=["mse"]), [])
        self.assertEqual(rules(text, metrics=["mae"]), ["C004"])
        self.assertIn("mae", claim_lint.check(text, metrics=["mae"])[0].message)


class Together(unittest.TestCase):
    def test_every_finding_is_given_in_the_order_of_the_rules(self):
        text = "This reaches 0.38, as shown above."
        self.assertEqual(rules(text, **CELL), ["C001", "C002", "C003", "C003", "C003", "C004"])

    def test_an_empty_text_is_one_finding(self):
        self.assertEqual(rules("   "), ["C000"])
