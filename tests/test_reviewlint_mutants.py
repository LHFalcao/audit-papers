"""The self-containment check on a claim: forms no test pinned, found by mutating claim_lint (mut-today).

Each test kills a mutant of `claim_lint` that passed every other test (its name is in the comment):
a pattern of C001 tested on its own, the openings of C002, the horizon and the names of C003, the
measurements and metric names of C004. Two of them were bugs of the code, fixed with them: a model
or dataset named only inside a longer name (DLinear for Linear, ETTh12 for ETTh1) was taken as
named (mut-today-P11), and a claim opening with a contraction of a pronoun ("It's", "That's") was
not found (mut-today-P12). The texts are made up.
"""
import unittest

from test_claim_lint import CELL, rules


class EachFormOnItsOwn(unittest.TestCase):
    def test_each_reference_outside_the_text_is_found_by_its_own_pattern(self):  # CL02, CL05, CL06
        for text in ("As discussed, Studied reaches an MSE of 0.38.",            # 'as <verb>' and nothing else
                     "Studied reaches the MSE given above.",                       # '<verb> above/below/earlier'
                     "Studied reaches the MSE listed earlier on Series.",
                     "Studied reaches the MSE reported in the previous section."):  # 'the previous section'
            self.assertEqual(rules(text), ["C001"], text)

    def test_he_she_and_them_open_with_nothing_before_them(self):  # CL09
        for opening in ("He", "She", "Them"):
            self.assertEqual(rules(f"{opening} reports an MSE of 0.38 on Series."), ["C002"], opening)

    def test_spaces_before_the_opening_word_do_not_hide_it(self):  # CL11
        self.assertEqual(rules("  This MSE of 0.38 on Series is within the tolerance."), ["C002"])

    def test_a_contraction_opens_with_a_pronoun_too(self):  # CL10, mut-today-P12
        # "It's" and "That's" lean on what came before exactly as "It" and "That" do.
        for text in ("It's within the tolerance: Studied reaches an MSE of 0.38 on Series.",
                     "That's why Studied reaches an MSE of 0.38 on Series.",
                     "It’s within the tolerance: Studied reaches an MSE of 0.38 on Series."):
            self.assertEqual(rules(text), ["C002"], text)
        self.assertEqual(rules("Italy's series give Studied an MSE of 0.38."), [])


class TheHorizon(unittest.TestCase):
    def test_a_longer_number_or_a_decimal_does_not_name_the_horizon(self):  # CL15, CL16
        for text in ("Studied reaches an MSE of 0.38 on Series with 960 origins.",
                     "Studied reaches an MSE of 96.5 on Series."):
            self.assertEqual(rules(text, **CELL), ["C003"], text)

    def test_the_horizon_at_the_end_of_a_sentence_is_named(self):
        self.assertEqual(rules("Studied reaches an MSE of 0.38 on Series, horizon 96.", **CELL), [])


class TheNames(unittest.TestCase):
    """mut-today-P11: the model and the dataset are named only as whole names, as a metric is."""

    def test_a_model_named_only_inside_another_name_is_not_named(self):
        # C003: the claim's model is Linear; the text names DLinear only.
        self.assertEqual(rules("DLinear reaches an MSE of 0.38 on ETTh1, horizon 96.",
                               model="Linear", dataset="ETTh1", horizon=96, metrics=["mse"]), ["C003"])
        self.assertEqual(rules("NLinear and DLinear reach an MSE of 0.38 on ETTh1, horizon 96.",
                               model="Linear", dataset="ETTh1", horizon=96, metrics=["mse"]), ["C003"])

    def test_a_dataset_named_only_inside_another_name_is_not_named(self):
        self.assertEqual(rules("Studied reaches an MSE of 0.38 on ETTh12, horizon 96.",
                               model="Studied", dataset="ETTh1", horizon=96, metrics=["mse"]), ["C003"])

    def test_a_whole_name_next_to_punctuation_is_named(self):
        for text in ("Linear reaches an MSE of 0.38 on ETTh1, horizon 96.",
                     "The model (Linear) reaches an MSE of 0.38 on ETTh1/96, horizon 96.",
                     "Linear's MSE is 0.38 on ETTh1-96, horizon 96."):
            self.assertEqual(rules(text, model="Linear", dataset="ETTh1", horizon=96, metrics=["mse"]), [], text)
        self.assertEqual(rules("PatchTST-64 reaches an MSE of 0.38 on Series, horizon 96.",
                               model="PatchTST-64", dataset="Series", horizon=96, metrics=["mse"]), [])

    def test_the_names_are_matched_with_their_case_as_before(self):
        self.assertEqual(rules("linear reaches an MSE of 0.38 on ETTh1, horizon 96.",
                               model="Linear", dataset="ETTh1", horizon=96, metrics=["mse"]), ["C003"])


class TheMetric(unittest.TestCase):
    def test_a_whole_percentage_is_a_measurement(self):  # CL17
        self.assertEqual(rules("Studied is 5% better than Ablated on Series."), ["C004"])

    def test_a_metric_inside_another_word_is_not_named(self):  # CL21
        self.assertEqual(rules("Studied reaches an RMSE of 0.38 on Series.", metrics=["mse"]), ["C004"])

    def test_error_and_loss_name_a_metric_when_none_is_known(self):  # CL24
        for text in ("Studied reaches an error of 0.38 on Series.", "Studied reaches a loss of 0.38 on Series."):
            self.assertEqual(rules(text), [], text)


if __name__ == "__main__":
    unittest.main()
