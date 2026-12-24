"""The judge of gate 4 on a study: by cell, and by the role a model has in the study.

A study keeps every cell in one experiment, and stores a baseline trained elsewhere and the naive
reference under the same model role. Told the study's roles, the judge sets a claim against the
reference and the ablation of the claim's own cell, in the final runs only. The numbers are made up.
"""
import unittest

from _util import HUMAN, memory_db, tool

from auditpapers import conclusions, store

A, B = "Series-336-96", "Series-336-720"
STUDY = {"roles": {"Studied": "studied", "Ablated": "ablation", "Strong": "baseline", "Naive": "reference",
                   "OtherAblated": "ablation"},
         "ablation_of": {"Ablated": "Studied", "OtherAblated": "Strong"}}
STORED = {"studied": "paper", "ablation": "ablation", "baseline": "baseline", "reference": "baseline"}
GOOD = (0.3780, 0.3781, 0.3782)


class World:
    """One experiment, two cells. ``runs``: (model, cell, kind, values).

    ``tests``: (cell, first model, second model, rejected, mean difference of the losses, kind) of each
    recorded test of a hypothesis; by default the studied model beats its ablation in every cell it ran in.
    """

    def __init__(self, runs, tests=None, targets=None, stored=None):
        self.stored = stored or {}          # the role a model's row was first recorded with, when not the study's
        self.db, self.prov = memory_db(), tool()
        self.project = store.ensure_project(self.db, "alpha", HUMAN)
        protocol = self._add("protocol", name="p", version="1", sha256="9" * 64, signed=1,
                             body_json={"targets": targets} if targets else {})
        self.experiment = self._add("experiment", name="grid", protocol_id=protocol)
        self.dataset = self._add("dataset", name="Series", kind="real", sha256="d" * 64, license="x", origin="x",
                                 split_json={})
        if tests is None:
            tests = [(cell, "Studied", "Ablated", True, -0.1, "confirmatory")
                     for cell in dict.fromkeys(cell for model, cell, kind, _ in runs if model == "Studied")]
        for cell, first, second, rejected, difference, kind in tests:
            self._add("analysis", experiment_id=self.experiment, kind=kind, test="hypothesis_test",
                      design_json={"study": "s", "hypothesis": "H", "cell": cell, "models": [first, second],
                                   "metric": "mse"},
                      result_json={"reject_h0": rejected, "result": {"mean_difference": difference}},
                      protocol_sha256="9" * 64, deviation=None if kind == "confirmatory" else "a deviation")
        self.models, self.metrics = {}, {}
        for model, cell, kind, values in runs:
            self.metrics.setdefault((model, cell, kind), []).extend(self._runs(model, cell, kind, values))

    def _add(self, table, **row):
        return store.insert(self.db, table, {"project_id": self.project, **row}, self.prov)

    def _runs(self, name, cell, kind, values):
        if name not in self.models:
            self.models[name] = self._add("model", name=name, config_json={},
                                          role=self.stored.get(name, STORED[STUDY["roles"][name]]))
        dataset, lookback, horizon = cell.rsplit("-", 2)
        ids = []
        for seed, value in enumerate(values, start=1):
            run = self._add("run", experiment_id=self.experiment, model_id=self.models[name],
                            dataset_id=self.dataset, status="completed", seed=seed,
                            config_json={"study": "s", "kind": kind, "model": name, "dataset": dataset,
                                         "lookback": int(lookback), "horizon": int(horizon)},
                            config_sha256="c" * 64, code_tree_sha256="t" * 64, code_dirty=0, env_json={},
                            executor="local", started_at="2026-12-14T00:00:00Z")
            artifact = self._add("artifact", run_id=run, kind="predictions", uri=f"{run}.parquet", sha256="a" * 64,
                                 format="parquet", bytes=1)
            ids.append(self._add("metric", run_id=run, predictions_artifact_id=artifact, name="mse", value=value,
                                 scale="original", n_obs=10, formula_ref="f", formula_sha256="f" * 64))
        return ids

    def claim(self, cell, kind="mechanism", model="Studied"):
        claim = self._add("claim", experiment_id=self.experiment, text=f"{kind} of {model} in {cell}", kind=kind, cell_id=cell)
        for metric in self.metrics[(model, cell, "final")]:
            self._add("claim_evidence", claim_id=claim, metric_id=metric, relation="supports")
        return claim

    def verdict(self, claim, study=STUDY):
        found = conclusions.challenge(self.db, self.project, self.experiment, "run_test", study=study)
        mine = next(v for v in found if v["claim_id"] == claim)
        return mine["assessment"], " | ".join(a["text"] for a in mine["counterarguments"])


def cell(name, *, studied=GOOD, ablated=(0.45,) * 3, naive=(1.2944,), strong=None):
    rows = [("Studied", name, "final", studied), ("Ablated", name, "final", ablated)]
    rows += [("Naive", name, "final", naive)] if naive else []
    rows += [("Strong", name, "final", strong)] if strong else []
    return rows


class ByTheRoleInTheStudy(unittest.TestCase):
    def test_a_baseline_trained_elsewhere_is_not_the_naive_reference(self):
        world = World(cell(A, strong=(0.30,) * 3))
        claim = world.claim(A)
        self.assertEqual(world.verdict(claim), ("supported", ""))
        # Not told the study's roles, the judge takes the lower of the two for the naive one.
        assessment, arguments = world.verdict(claim, study=None)
        self.assertEqual(assessment, "refuted")
        self.assertIn("does not beat the naive baseline", arguments)

    def test_without_a_reference_in_the_study_the_claim_is_weak_whatever_the_strong_baseline_does(self):
        world = World(cell(A, naive=None, strong=(0.30,) * 3))
        assessment, arguments = world.verdict(world.claim(A))
        self.assertEqual(assessment, "weak")
        self.assertIn("no naive baseline was run", arguments)

    def test_a_studied_model_first_recorded_under_another_role_is_judged_as_the_studied_one(self):
        """Sweep S-006: a model's row keeps the role of the protocol version that first ran it. The judge read
        that row, so a model studied now and first run as an ablation was heard by no argument at all."""
        for first_role in ("ablation", "baseline"):
            with self.subTest(first_role):
                world = World(cell(A, naive=(0.30,)), stored={"Studied": first_role})
                assessment, arguments = world.verdict(world.claim(A))
                self.assertEqual(assessment, "refuted")
                self.assertIn("does not beat the naive baseline", arguments)
                world = World(cell(A, studied=(0.3780, 0.3781)), stored={"Studied": first_role})
                assessment, arguments = world.verdict(world.claim(A))
                self.assertEqual(assessment, "weak")
                self.assertIn("backed by 2 seed(s)", arguments)

    def test_the_ablation_of_another_model_says_nothing(self):
        # Read together, the two ablations would average below the studied model.
        world = World([*cell(A, ablated=(0.39,) * 3), ("OtherAblated", A, "final", (0.30,) * 3)])
        self.assertEqual(world.verdict(world.claim(A)), ("supported", ""))


class ByCell(unittest.TestCase):
    def test_each_claim_hears_the_ablation_of_its_own_cell(self):
        world = World([*cell(A), *cell(B, ablated=GOOD)])
        stands, falls = world.claim(A), world.claim(B)
        self.assertEqual(world.verdict(stands), ("supported", ""))
        assessment, arguments = world.verdict(falls)
        self.assertEqual(assessment, "refuted")
        self.assertIn("the removed component does not explain the result", arguments)

    def test_each_claim_hears_the_reference_of_its_own_cell(self):
        world = World([*cell(A), *cell(B, naive=(0.30,))])
        self.assertEqual(world.verdict(world.claim(A)), ("supported", ""))
        assessment, arguments = world.verdict(world.claim(B))
        self.assertEqual(assessment, "refuted")
        self.assertIn("does not beat the naive baseline", arguments)

    def test_a_cell_with_no_reference_of_its_own_does_not_borrow_one(self):
        world = World([*cell(A), *cell(B, naive=None)])
        assessment, arguments = world.verdict(world.claim(B))
        self.assertEqual(assessment, "weak")
        self.assertIn("no naive baseline was run", arguments)

    def test_tuning_runs_are_not_read(self):
        world = World([*cell(A), ("Ablated", A, "tuning", GOOD), ("Naive", A, "tuning", (0.30,))])
        self.assertEqual(world.verdict(world.claim(A)), ("supported", ""))

    def test_a_reproduction_claim_is_judged_as_before(self):
        world = World(cell(A, ablated=GOOD))
        assessment, arguments = world.verdict(world.claim(A, kind="reproduction"))
        self.assertEqual(assessment, "weak")
        self.assertIn("no registered target", arguments)
        self.assertNotIn("removed component", arguments)


class TheTestsOfTheCell(unittest.TestCase):
    def verdict(self, tests):
        world = World([*cell(A), *cell(B), ("Strong", A, "final", (0.30,) * 3)], tests=tests)
        return world.verdict(world.claim(A))

    def test_a_test_of_another_cell_says_nothing(self):
        assessment, arguments = self.verdict([(B, "Studied", "Ablated", True, -0.1, "confirmatory")])
        self.assertEqual(assessment, "weak")
        self.assertIn("no confirmatory test of a hypothesis about Studied in this cell", arguments)

    def test_a_test_between_other_models_says_nothing(self):
        assessment, arguments = self.verdict([(A, "Strong", "Ablated", True, -0.1, "confirmatory")])
        self.assertEqual(assessment, "weak")
        self.assertIn("no confirmatory test of a hypothesis about Studied in this cell", arguments)

    def test_a_test_that_did_not_reject_leaves_the_claim_weak(self):
        assessment, arguments = self.verdict([(A, "Studied", "Ablated", False, -0.1, "confirmatory")])
        self.assertEqual(assessment, "weak")
        self.assertIn("no confirmatory test in this cell rejected equal error in favour of Studied", arguments)

    def test_a_rejection_in_favour_of_the_other_model_is_not_one_for_the_claim(self):
        for tests in ([(A, "Strong", "Studied", True, -0.1, "confirmatory")],
                      [(A, "Studied", "Strong", True, 0.1, "confirmatory")]):
            assessment, arguments = self.verdict(tests)
            self.assertEqual(assessment, "weak")
            self.assertIn("rejected equal error in favour of Studied", arguments)

    def test_the_claimed_model_may_be_the_second_of_the_comparison(self):
        self.assertEqual(self.verdict([(A, "Ablated", "Studied", True, 0.1, "confirmatory")]), ("supported", ""))

    def test_an_exploratory_test_is_not_counted(self):
        assessment, arguments = self.verdict([(A, "Studied", "Ablated", True, -0.1, "exploratory")])
        self.assertEqual(assessment, "weak")
        self.assertIn("no confirmatory test of a hypothesis about Studied in this cell", arguments)

    def test_one_test_for_the_claim_is_enough_among_others(self):
        self.assertEqual(self.verdict([(A, "Strong", "Studied", True, -0.1, "confirmatory"),
                                       (A, "Studied", "Ablated", True, -0.1, "confirmatory")]), ("supported", ""))


def target(model, published, metric="mse", tolerance=None, where=A):
    dataset, lookback, horizon = where.rsplit("-", 2)
    return {"cell": {"dataset": dataset, "lookback": int(lookback), "horizon": int(horizon)}, "model": model,
            "metric": metric, "published": published, "source": "human:owner",
            "tolerance": tolerance or {"kind": "relative", "value": 0.04}}


SKEWED = (0.720, 0.395, 0.480)     # mean 0.5317, median 0.4800


class TheAggregateOfTheStudy(unittest.TestCase):
    """The claim's text and the table give the study's aggregate over the seeds: the judge reads the same."""

    def verdict(self, aggregate, *, kind="reproduction", published=0.48, ablated=(0.45,) * 3):
        world = World(cell(A, studied=SKEWED, ablated=ablated), targets=[target("Studied", published)])
        return world.verdict(world.claim(A, kind=kind), study={**STUDY, "aggregate": aggregate})

    def test_a_median_inside_the_tolerance_is_not_refuted_by_the_mean_outside_it(self):
        assessment, arguments = self.verdict("median_over_seeds")
        self.assertNotIn("outside the registered tolerance", arguments)
        self.assertEqual(assessment, "weak")        # the spread of the seeds, only
        self.assertIn("spread across seeds", arguments)

    def test_a_median_outside_the_tolerance_is_refuted_with_the_median_named(self):
        assessment, arguments = self.verdict("median_over_seeds", published=0.532)
        self.assertEqual(assessment, "refuted")
        self.assertIn("outside the registered tolerance: 0.4800 against 0.532", arguments)

    def test_a_study_that_aggregates_by_the_mean_is_judged_on_the_mean(self):
        assessment, arguments = self.verdict("mean_over_seeds")
        self.assertEqual(assessment, "refuted")
        self.assertIn("outside the registered tolerance: 0.5317 against 0.48", arguments)

    def test_the_ablation_is_set_against_the_median_of_the_model(self):
        # 0.50 is more than 1% above the median (0.48) and below the mean (0.5317).
        assessment, arguments = self.verdict("median_over_seeds", kind="mechanism", ablated=(0.50,) * 3)
        self.assertNotIn("removed component", arguments)
        self.assertEqual(assessment, "weak")
        assessment, arguments = self.verdict("mean_over_seeds", kind="mechanism", ablated=(0.50,) * 3)
        self.assertEqual(assessment, "refuted")
        self.assertIn("the ablation Ablated reaches 0.5000 against 0.5317", arguments)

    def test_the_gain_over_the_reference_is_that_of_the_median(self):
        world = World(cell(A, studied=SKEWED, naive=(0.50,), ablated=(0.90,) * 3))
        claim = world.claim(A)
        assessment, arguments = world.verdict(claim, study={**STUDY, "aggregate": "median_over_seeds"})
        self.assertEqual(assessment, "weak")
        self.assertIn("gain of only 4.0% over the naive baseline", arguments)
        assessment, arguments = world.verdict(claim, study={**STUDY, "aggregate": "mean_over_seeds"})
        self.assertEqual(assessment, "refuted")
        self.assertIn("does not beat the naive baseline (0.5317 against 0.5000)", arguments)


TWO = {"roles": {**STUDY["roles"], "Bare": "ablation"}, "ablation_of": {**STUDY["ablation_of"], "Bare": "Studied"}}


class TwoAblations(World):
    """The studied model has a second ablation, 'Bare'."""

    def _runs(self, name, cell, kind, values):
        if name == "Bare" and name not in self.models:
            self.models[name] = self._add("model", name=name, role="ablation", config_json={})
        return super()._runs(name, cell, kind, values)

    def verdict(self, claim, study=TWO):
        return super().verdict(claim, study=study)


class TwoAblationsOfOneModel(unittest.TestCase):
    def test_an_ablation_that_does_as_well_is_not_hidden_by_one_that_does_worse(self):
        world = TwoAblations([*cell(A), ("Bare", A, "final", GOOD)])
        assessment, arguments = world.verdict(world.claim(A))
        self.assertEqual(assessment, "refuted")
        self.assertIn("the ablation Bare reaches 0.3781 against 0.3781", arguments)
        self.assertNotIn("the ablation Ablated reaches", arguments)

    def test_each_ablation_named_is_given_its_own_number(self):
        world = TwoAblations([*cell(A, ablated=(0.3785,) * 3), ("Bare", A, "final", (0.30,) * 3)])
        assessment, arguments = world.verdict(world.claim(A))
        self.assertEqual(assessment, "refuted")
        self.assertIn("the ablation Ablated reaches 0.3785 against 0.3781", arguments)
        self.assertIn("the ablation Bare reaches 0.3000 against 0.3781", arguments)

    def test_two_ablations_that_both_do_worse_leave_the_claim_standing(self):
        world = TwoAblations([*cell(A), ("Bare", A, "final", (0.50,) * 3)])
        self.assertEqual(world.verdict(world.claim(A)), ("supported", ""))

    def test_not_told_the_study_the_judge_still_judges_each_ablation_on_its_own(self):
        world = TwoAblations([*cell(A), ("Bare", A, "final", GOOD)])
        assessment, arguments = world.verdict(world.claim(A), study=None)
        self.assertEqual(assessment, "refuted")
        self.assertIn("the ablation Bare reaches 0.3781 against 0.3781", arguments)


class AReferenceThatDidNotRun(unittest.TestCase):
    """The reference has a target in the claim's cell and no current value there: the check was not made."""

    def verdict(self, targets, **runs):
        world = World(cell(A, **runs), targets=targets)
        return world.verdict(world.claim(A, kind="reproduction"))

    def test_the_reproduction_is_weak_and_says_which_target_was_not_checked(self):
        assessment, arguments = self.verdict([target("Studied", 0.378), target("Naive", 1.2944)], naive=None)
        self.assertEqual(assessment, "weak")
        self.assertIn("Naive has a registered target on mse in this cell and no current value here", arguments)
        self.assertNotIn("outside", arguments)

    def test_a_reference_that_ran_within_its_target_says_nothing(self):
        self.assertEqual(self.verdict([target("Studied", 0.378), target("Naive", 1.2944)]), ("supported", ""))

    def test_a_reference_with_no_target_that_did_not_run_says_nothing_to_the_reproduction(self):
        self.assertEqual(self.verdict([target("Studied", 0.378)], naive=None), ("supported", ""))

    def test_a_reference_of_another_cell_says_nothing_here(self):
        targets = [target("Studied", 0.378), target("Naive", 1.2944, where=B)]
        self.assertEqual(self.verdict(targets, naive=None), ("supported", ""))


class TheSpreadOfTheSeeds(unittest.TestCase):
    """The judge's rule on the spread of the seeds, as it is today: a population standard deviation above
    2% of the mean weakens a claim on the studied model. A study's claim and its table give the sample
    standard deviation; which one the rule reads is the owner's to decide (numerics-P4)."""

    def verdict(self, studied):
        world = World(cell(A, studied=studied, ablated=(1.5,) * 3, naive=(2.0,)))
        return world.verdict(world.claim(A))

    def test_above_two_percent_of_the_mean_the_claim_is_weak(self):
        assessment, arguments = self.verdict((0.975, 1.000, 1.025))     # population 2.04%, sample 2.50%
        self.assertEqual(assessment, "weak")
        self.assertIn("spread across seeds is 2.0% of the mean", arguments)

    def test_at_two_percent_of_the_mean_or_less_nothing_is_said(self):
        self.assertEqual(self.verdict((0.976, 1.000, 1.024)), ("supported", ""))    # population 1.96%, sample 2.40%


class Leaks(unittest.TestCase):
    def test_a_leak_found_in_what_a_claim_is_judged_from_refutes_it_in_the_words_it_was_told(self):
        world = World(cell(A))
        claim, other = world.claim(A), world.claim(A, kind="reproduction")
        said = "the leak check found in this cell: val targets overlap or precede train targets"
        study = {**STUDY, "leaks": {claim: [said]}}
        assessment, arguments = world.verdict(claim, study=study)
        self.assertEqual(assessment, "refuted")
        self.assertIn(said, arguments)
        self.assertNotIn(said, world.verdict(other, study=study)[1])


if __name__ == "__main__":
    unittest.main()
