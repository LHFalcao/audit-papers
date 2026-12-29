"""The reproduction rubric of the pilot's protocol: how judgements of its leaves are scored."""

import unittest

import yaml
from _util import PROTOCOL_DIR

from auditpapers import rubric


class Rubric(unittest.TestCase):
    def setUp(self):
        self.rubric = rubric.load(PROTOCOL_DIR / "rubric.yaml")
        self.leaves = [leaf for section in rubric.SECTIONS for leaf in self.rubric[section]]

    def _all(self, value, **extra):
        return {leaf["id"]: {"judge_score": value, **extra} for leaf in self.leaves}

    def test_result_cells_match_the_protocol_targets(self):
        protocol = yaml.safe_load((PROTOCOL_DIR / "protocol.yaml").read_text(encoding="utf-8"))
        targets = {t["cell_id"]: bool(t.get("central")) for t in protocol["targets"]}
        cells = {leaf["id"]: bool(leaf.get("central")) for leaf in self.rubric["results"]}
        self.assertEqual(cells, targets)

    def test_everything_right_is_reproduced_but_provisional_until_a_human_reviews(self):
        out = rubric.score(self.rubric, self._all(1.0))
        self.assertEqual((out["classification"], out["provisional"]), ("reproduced", True))
        self.assertAlmostEqual(out["total"], 1.0)
        reviewed = rubric.score(self.rubric, self._all(1.0, human_score=1.0))
        self.assertFalse(reviewed["provisional"])

    def test_a_failed_central_cell_is_never_compensated(self):
        judgements = self._all(1.0)
        judgements["T2-ETTh1-96-DLinear-MSE"]["judge_score"] = 0.0
        out = rubric.score(self.rubric, judgements)
        self.assertGreater(out["total"], 0.8)                     # high total, still not a reproduction
        self.assertEqual(out["classification"], "partial")
        judgements["T2-ETTh1-96-DLinear-MAE"]["judge_score"] = 0.0
        self.assertEqual(rubric.score(self.rubric, judgements)["classification"], "not reproduced")

    def test_missing_judgement_is_inconclusive(self):
        judgements = self._all(1.0)
        judgements.pop("exec-leakage-clean")
        out = rubric.score(self.rubric, judgements)
        self.assertEqual((out["classification"], out["missing"]), ("inconclusive", ["exec-leakage-clean"]))

    def test_human_score_wins_and_the_disagreement_is_listed(self):
        judgements = self._all(1.0)
        judgements["impl-split"]["human_score"] = 0.0
        out = rubric.score(self.rubric, judgements)
        self.assertEqual(out["disagreements"], [{"id": "impl-split", "judge": 1.0, "human": 0.0}])
        self.assertLess(out["sections"]["implementation"], 1.0)

    def test_result_judgements_come_from_the_registered_tolerances(self):
        targets = [{"cell_id": "a", "within": True, "obtained": 0.37, "published": 0.375},
                   {"cell_id": "b", "within": False, "obtained": 0.5, "published": 0.375}]
        out = rubric.results_from_targets(targets)
        self.assertEqual((out["a"]["judge_score"], out["b"]["judge_score"]), (1.0, 0.0))
        self.assertEqual(out["a"]["judge"], "tool:tolerance")


class ALeafWithNoScore(unittest.TestCase):
    """A leaf with no score is missing (review-lint-P4).

    A judgement may say it has a judge's score and hold none (the judge could not read what it
    was asked to judge). Such a leaf is missing, as the rubric's own rule says: the result is
    inconclusive. Which leaves should make the result inconclusive when they fail (the leak check,
    the train-only scaling, the reference's cells, as `pilot._classification` has it) is the
    owner's to decide.
    """

    def setUp(self):
        self.rubric = rubric.load(PROTOCOL_DIR / "rubric.yaml")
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
