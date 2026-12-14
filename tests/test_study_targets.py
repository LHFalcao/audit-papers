"""Published values in a study protocol: written by a human, checked against the grid, and what a
reproduction claim of a study is judged against. The numbers are made up.
"""
import copy
import unittest

import _study
from test_conclude import World as Concluding
from test_conclusions_study import GOOD, A, B, World, cell

from auditpapers import contracts, design


def target(cell_id, model="Studied", metric="mse", published=0.375, tolerance=None):
    dataset, lookback, horizon = cell_id.rsplit("-", 2)
    return {"cell": {"dataset": dataset, "lookback": int(lookback), "horizon": int(horizon)}, "model": model,
            "metric": metric, "published": published, "source": "human:owner",
            "tolerance": tolerance or {"kind": "relative", "value": 0.04}}


def study(*targets):
    body = _study.body()
    body["targets"] = [copy.deepcopy(one) for one in targets]
    return body


class TheContract(unittest.TestCase):
    def wrong(self, change):
        body = study(target("synth-24-12", "DLinear"))
        change(body["targets"][0])
        with self.assertRaises(contracts.ContractError):
            contracts.validate("study_protocol", body)

    def test_a_study_may_register_targets_and_may_have_none(self):
        contracts.validate("study_protocol", study(target("synth-24-12", "DLinear")))
        contracts.validate("study_protocol", _study.body())

    def test_a_target_is_confirmed_by_a_human(self):
        self.wrong(lambda one: one.update(source="agent:extractor"))
        self.wrong(lambda one: one.pop("source"))

    def test_a_target_says_its_cell_its_value_and_its_tolerance(self):
        self.wrong(lambda one: one.pop("tolerance"))
        self.wrong(lambda one: one.pop("published"))
        self.wrong(lambda one: one["cell"].pop("horizon"))
        self.wrong(lambda one: one.update(tolerance={"kind": "relative", "value": 0}))
        self.wrong(lambda one: one.update(tolerance={"kind": "loose", "value": 0.1}))
        self.wrong(lambda one: one.update(published="0.375"))
        self.wrong(lambda one: one.update(note="anything else"))


class TheDesign(unittest.TestCase):
    def problems(self, *targets):
        return [problem for problem in design.problems(study(*targets)) if problem.startswith("targets")]

    def test_targets_of_the_grid_are_no_problem(self):
        self.assertEqual(self.problems(target("synth-24-12", "DLinear"), target("synth-24-6", "DLinear"),
                                       target("synth-24-12", "Repeat"), target("synth-24-12", "DLinear", "mae")), [])

    def test_a_target_outside_the_grid_is_named(self):
        self.assertEqual(self.problems(target("synth-24-96", "DLinear")),
                         ["targets[0]: the cell synth-24-96 is not in the grid"])
        self.assertEqual(self.problems(target("synth-24-12", "PatchTST")),
                         ["targets[0]: the model 'PatchTST' is not in the study"])
        self.assertEqual(self.problems(target("synth-24-12", "DLinear", "smape")),
                         ["targets[0]: the metric 'smape' is not one of the study's"])

    def test_two_targets_for_the_same_number_are_named(self):
        self.assertEqual(self.problems(target("synth-24-12", "DLinear"), target("synth-24-6", "DLinear"),
                                       target("synth-24-12", "DLinear", published=0.4)),
                         ["targets[2]: a second target for DLinear, mse on synth-24-12"])


class TheJudge(unittest.TestCase):
    def verdict(self, targets, runs=None):
        world = World(runs or [*cell(A), *cell(B)], targets=targets)
        return world.verdict(world.claim(A, kind="reproduction"))

    def test_within_the_tolerance_of_its_cell_the_reproduction_stands(self):
        self.assertEqual(self.verdict([target(A)]), ("supported", ""))

    def test_outside_it_the_reproduction_is_refuted(self):
        assessment, arguments = self.verdict([target(A, published=0.5)])
        self.assertEqual(assessment, "refuted")
        self.assertIn("outside the registered tolerance", arguments)

    def test_the_target_of_another_cell_model_or_metric_is_not_this_claim_s(self):
        for other in (target(B, published=0.5), target(A, "Ablated", published=0.5),
                      target(A, metric="mae", published=0.5)):
            assessment, arguments = self.verdict([other])
            self.assertEqual(assessment, "weak")
            self.assertIn("no registered target for this claim", arguments)

    def test_among_several_the_claim_finds_its_own(self):
        self.assertEqual(self.verdict([target(B, published=0.5), target(A, "Ablated", published=0.9), target(A)]),
                         ("supported", ""))

    def test_a_reference_that_misses_its_own_target_in_the_cell_refutes_the_reproduction(self):
        missed = target(A, "Naive", published=1.5, tolerance={"kind": "absolute", "value": 0.005})
        assessment, arguments = self.verdict([target(A), missed])
        self.assertEqual(assessment, "refuted")
        self.assertIn("Naive missed its registered tolerance on mse", arguments)
        self.assertIn("this target cannot be interpreted", arguments)

    def test_a_reference_within_its_target_says_nothing(self):
        kept = target(A, "Naive", published=1.295, tolerance={"kind": "absolute", "value": 0.005})
        self.assertEqual(self.verdict([target(A), kept]), ("supported", ""))

    def test_a_reference_that_misses_in_another_cell_says_nothing_here(self):
        missed = target(B, "Naive", published=1.5, tolerance={"kind": "absolute", "value": 0.005})
        self.assertEqual(self.verdict([target(A), missed]), ("supported", ""))

    def test_a_baseline_trained_elsewhere_that_misses_its_target_is_not_the_check_of_the_pipeline(self):
        runs = [*cell(A, strong=(0.30,) * 3), *cell(B)]
        missed = target(A, "Strong", published=0.9, tolerance={"kind": "absolute", "value": 0.005})
        self.assertEqual(self.verdict([target(A), missed], runs), ("supported", ""))

    def test_the_mechanism_claim_does_not_hear_the_target(self):
        world = World([*cell(A), *cell(B)], targets=[target(A, published=0.5)])
        self.assertEqual(world.verdict(world.claim(A)), ("supported", ""))
        self.assertEqual(GOOD[0], 0.3780)


class TheClaim(Concluding):
    def test_the_reproduction_claim_says_the_published_value_and_whether_it_was_obtained(self):
        body = _study.body()
        body["targets"] = [
            target("synth-24-12", "DLinear", published=1.0, tolerance={"kind": "absolute", "value": 100}),
            target("synth-24-12", "DLinear", "mae", published=7.0, tolerance={"kind": "absolute", "value": 100}),
        ]
        self.made(body).concluded()
        claims = self.claims()
        with_target = claims[("synth-24-12", "reproduction")]["text"]
        self.assertIn("Published: 1.0. Tolerance: ±100 (-99 to 101). Result within the tolerance.", with_target)
        self.assertNotIn("No published value", with_target)
        self.assertNotIn("7.0", with_target)
        self.assertIn("No published value is registered for this cell", claims[("synth-24-6", "reproduction")]["text"])
        self.assertNotIn("Published", claims[("synth-24-12", "mechanism")]["text"])

    def test_a_value_outside_the_tolerance_is_said_as_such(self):
        body = _study.body()
        body["targets"] = [target("synth-24-6", "DLinear", published=1000.0,
                                  tolerance={"kind": "relative", "value": 0.01})]
        self.made(body).concluded()
        self.assertIn("Published: 1000.0. Tolerance: ±1% (990 to 1010). Result outside the tolerance.",
                      self.claims()[("synth-24-6", "reproduction")]["text"])


if __name__ == "__main__":
    unittest.main()
