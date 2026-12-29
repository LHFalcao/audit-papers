"""Pinning tests (review of 2026-12-14, mut-today-P2): what the tests of hypotheses do that no test pinned."""
import copy
import unittest

from test_hypotheses import study_body
from test_hypotheses_agent import H3, Agent

from auditpapers import hypotheses


class TheAgentModelFirst(Agent):
    def test_an_agent_model_named_first_makes_the_test_exploratory_too(self):  # HY02
        first = copy.deepcopy(H3)
        first["test"]["comparison"] = ["Written", "DLinear"]
        self.made(hypotheses=(first,)).examine()
        rows = self.by_hypothesis()
        for cell in ("synth-24-12", "synth-24-6"):
            self.assertEqual(rows[("H3", cell)]["kind"], "exploratory")
            self.assertIn("Written was written by an agent", rows[("H3", cell)]["deviation"])


class TheMetric(unittest.TestCase):
    def test_a_metric_with_no_loss_per_origin_is_refused(self):  # HY07, HY10
        body = study_body()
        for metric in ("rmse", "smape"):
            body["hypotheses"][0]["test"]["metric"] = metric
            self.assertIn(f"H1 is on the metric '{metric}': a loss per forecast origin is written for mse, mae",
                          hypotheses.problems(body))


if __name__ == "__main__":
    unittest.main()
