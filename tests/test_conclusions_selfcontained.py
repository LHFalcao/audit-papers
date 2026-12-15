"""The judge of gate 4 reads the self-containment check: a finding weakens the claim, never refutes it.

The judge tells the check what the evidence of the claim says (the model, the dataset, the horizon of
the run, the metrics), so a claim that leaves its own cell unnamed is found. The numbers are made up.
"""
import unittest

from test_conclusions_study import STUDY, A, World, cell

from auditpapers import conclusions

GOOD_TEXT = "Studied: the part removed in Ablated explains the MSE of 0.3781 on Series, horizon 96, lookback 336."


class Judged(World):
    def written(self, text, kind="mechanism", model="Studied", cell_id=A):
        claim = self._add("claim", experiment_id=self.experiment, text=text, kind=kind, cell_id=cell_id)
        for metric in self.metrics.get((model, cell_id, "final"), []):
            self._add("claim_evidence", claim_id=claim, metric_id=metric, relation="supports")
        return claim

    def judged(self, claim, study=STUDY):
        found = conclusions.challenge(self.db, self.project, self.experiment, "run_test", study=study)
        mine = next(v for v in found if v["claim_id"] == claim)
        return mine["assessment"], mine["counterarguments"]


class ReadsOnItsOwn(unittest.TestCase):
    def test_a_claim_that_names_its_cell_and_its_metric_hears_nothing(self):
        world = Judged(cell(A))
        self.assertEqual(world.judged(world.written(GOOD_TEXT)), ("supported", []))


class DoesNot(unittest.TestCase):
    def weak(self, text, rule, said):
        world = Judged(cell(A))
        assessment, arguments = world.judged(world.written(text))
        self.assertEqual(assessment, "weak")
        self.assertEqual([a["level"] for a in arguments], ["weakens"] * len(arguments))
        mine = [a["text"] for a in arguments if f"({rule})" in a["text"]]
        self.assertEqual(len(mine), 1, arguments)
        self.assertIn("does not read on its own", mine[0])
        self.assertIn(said, mine[0])

    def test_a_reference_to_something_outside_the_text(self):
        self.weak(GOOD_TEXT + " See Table 2.", "C001", "Table 2")

    def test_an_opening_pronoun(self):
        self.weak("This is why Studied has an MSE of 0.3781 on Series, horizon 96.", "C002", "'This'")

    def test_the_model_of_the_evidence_is_not_named(self):
        self.weak("The model has an MSE of 0.3781 on Series, horizon 96.", "C003", "model 'Studied'")

    def test_the_dataset_of_the_evidence_is_not_named(self):
        self.weak("Studied has an MSE of 0.3781 at horizon 96.", "C003", "dataset 'Series'")

    def test_the_horizon_of_the_evidence_is_not_named(self):
        self.weak("Studied has an MSE of 0.3781 on Series.", "C003", "horizon 96")

    def test_the_metric_of_the_evidence_is_not_named(self):
        self.weak("Studied reaches 0.3781 on Series, horizon 96.", "C004", "mse")

    def test_each_finding_is_its_own_argument(self):
        world = Judged(cell(A))
        assessment, arguments = world.judged(world.written("The model reaches 0.3781."))
        self.assertEqual(assessment, "weak")
        self.assertEqual(sorted(a["text"].split(")")[0].split("(")[1] for a in arguments),
                         ["C003", "C003", "C003", "C004"])


class NeverRefutes(unittest.TestCase):
    def test_a_claim_refuted_by_its_evidence_stays_refuted_and_hears_the_finding_too(self):
        world = Judged(cell(A, ablated=(0.30,) * 3))
        assessment, arguments = world.judged(world.written("The model reaches 0.3781."))
        self.assertEqual(assessment, "refuted")
        self.assertTrue(any("(C004)" in a["text"] and a["level"] == "weakens" for a in arguments))
        self.assertTrue(any(a["level"] == "refutes" for a in arguments))

    def test_a_claim_with_no_evidence_is_checked_on_its_text_alone(self):
        world = Judged(cell(A))
        assessment, arguments = world.judged(world.written("It reaches 0.3781.", model="Nobody"))
        self.assertEqual(assessment, "refuted")
        rules = sorted(a["text"].split(")")[0].split("(")[1] for a in arguments if "does not read" in a["text"])
        self.assertEqual(rules, ["C002", "C004"])


class WithoutAStudy(unittest.TestCase):
    def test_the_generic_judge_reads_the_check_too(self):
        world = Judged(cell(A))
        claim = world.written("Studied reaches 0.3781 on Series, horizon 96.")
        _, arguments = world.judged(claim, study=None)
        self.assertTrue(any("(C004)" in a["text"] for a in arguments))


class Recorded(unittest.TestCase):
    def test_the_finding_is_in_the_arguments_the_inbox_reads(self):
        world = Judged(cell(A))
        claim = world.written(GOOD_TEXT + " See Table 2.")
        world.judged(claim)
        self.assertIn("(C001)", conclusions.arguments_of(world.db, world.project, claim))
