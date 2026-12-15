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

    def __init__(self, runs, tests=None, targets=None):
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
            self.models[name] = self._add("model", name=name, role=STORED[STUDY["roles"][name]], config_json={})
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


if __name__ == "__main__":
    unittest.main()
