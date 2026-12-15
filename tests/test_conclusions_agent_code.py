"""The judge of gate 4 says when the evidence of a claim comes from code written by an agent (ADR-058).

It weakens the claim and never refutes it; a claim on a model of the tree hears nothing of it.
"""
import unittest

from test_conclusions_selfcontained import GOOD_TEXT, Judged
from test_conclusions_study import A, cell

SAID = "was written by an agent"


class ByAnAgent(Judged):
    agent = ("Studied",)

    def _add(self, table, **row):
        if table == "run" and row["config_json"].get("model") in self.agent:
            row["config_json"] = {**row["config_json"], "origin": "agent", "code_sha256": "e" * 64}
        return super()._add(table, **row)


class TheJudge(unittest.TestCase):
    def test_a_claim_on_a_model_written_by_an_agent_is_weak_and_says_whose_code_it_is(self):
        world = ByAnAgent(cell(A))
        assessment, arguments = world.judged(world.written(GOOD_TEXT))
        self.assertEqual(assessment, "weak")
        mine = [a for a in arguments if SAID in a["text"]]
        self.assertEqual([a["level"] for a in mine], ["weakens"])
        self.assertIn("Studied", mine[0]["text"])
        self.assertIn("eeeeeeeeeeee", mine[0]["text"])
        self.assertIn("not confirmatory evidence", mine[0]["text"])

    def test_a_claim_on_a_model_of_the_tree_hears_nothing_of_it(self):
        world = Judged(cell(A))
        self.assertEqual(world.judged(world.written(GOOD_TEXT)), ("supported", []))

    def test_an_ablation_written_by_an_agent_does_not_weaken_the_claim_on_the_studied_model_by_this_rule(self):
        class Other(ByAnAgent):
            agent = ("Ablated",)
        world = Other(cell(A))
        _, arguments = world.judged(world.written(GOOD_TEXT))
        self.assertEqual([a for a in arguments if SAID in a["text"]], [])
