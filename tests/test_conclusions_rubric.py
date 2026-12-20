"""The reproduction rubric: a leaf with no score is missing (review-lint-P4).

A judgement may say it has a judge's score and hold none (the judge could not read what it
was asked to judge). Such a leaf is missing, as the rubric's own rule says: the result is
inconclusive. Before, it was counted as judged and the score raised a TypeError. Which leaves
should make the result inconclusive when they fail (the leak check, the train-only scaling,
the reference's cells, as `pilot._classification` has it) is the owner's to decide.
"""
import unittest

from _util import ROOT

from auditpapers import rubric

RUBRIC = ROOT / "protocols" / "dlinear-etth1-h96" / "rubric.yaml"


class ALeafWithNoScore(unittest.TestCase):
    def setUp(self):
        self.rubric = rubric.load(RUBRIC)
        self.judged = {leaf["id"]: {"judge_score": 1.0} for section in rubric.SECTIONS for leaf in self.rubric[section]}

    def test_a_judge_that_gave_no_score_leaves_the_leaf_missing(self):
        self.judged["exec-leakage-clean"] = {"judge_score": None, "note": "the report could not be read"}
        out = rubric.score(self.rubric, self.judged)
        self.assertEqual((out["classification"], out["missing"]), ("inconclusive", ["exec-leakage-clean"]))
        self.assertNotIn("exec-leakage-clean", out["unreviewed_by_human"])

    def test_no_score_from_the_judge_or_from_a_person_leaves_the_leaf_missing(self):
        self.judged["impl-split"] = {"judge_score": None, "human_score": None}
        out = rubric.score(self.rubric, self.judged)
        self.assertEqual((out["classification"], out["missing"]), ("inconclusive", ["impl-split"]))

    def test_a_person_s_score_stands_where_the_judge_gave_none(self):
        self.judged["impl-split"] = {"judge_score": None, "human_score": 1.0}
        out = rubric.score(self.rubric, self.judged)
        self.assertEqual((out["classification"], out["missing"], out["disagreements"]), ("reproduced", [], []))


if __name__ == "__main__":
    unittest.main()
