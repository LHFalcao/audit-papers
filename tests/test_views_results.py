"""The results of an experiment: the current metrics of its completed final runs, in one place."""

import itertools
import unittest

from _util import tool, world

from auditpapers import invalidation, results, store
from auditpapers.ids import utcnow

_n = itertools.count(1)

# What a study's grid registers as its protocol: a body that states hypotheses (study_protocol).
STUDY_BODY = {"id": "a-study", "version": "1", "hypotheses": [{"id": "H1"}], "stopping_rule": {"max_runs": 12}}

# The DLinear column of the rehearsal grid (walkthrough P1, P2): three final runs and two
# tuning runs on seed 2021, whose test errors the selection does not look at.
FINAL = ((2021, 0.391857), (2022, 0.373922), (2023, 0.374196))
TUNING = (("tune-lr-0.001", 0.376188), ("tune-lr-0.005", 0.391857))


class Records:
    """One experiment of a project with the rows a metric hangs from, as the runners write them."""

    def __init__(self, db, project, *, kind="real", body=None, experiment="grid"):
        self.db, self.project, self.models = db, project, {}
        self.dataset = store.insert(db, "dataset", {
            "project_id": project, "name": "Series", "kind": kind, "sha256": f"{next(_n):064d}",
            "license": "none", "origin": "tests", "split_json": {}}, tool())
        self.protocol = store.insert(db, "protocol", {
            "project_id": project, "name": "p", "version": "1", "sha256": f"{next(_n):064d}", "signed": True,
            "body_json": body or {}}, tool())
        self.experiment = store.insert(db, "experiment", {
            "project_id": project, "name": experiment, "protocol_id": self.protocol, "branch": None}, tool())

    def model(self, name: str, role: str = "paper") -> str:
        if name not in self.models:
            self.models[name] = store.insert(self.db, "model", {
                "project_id": self.project, "name": name, "role": role, "config_json": {}}, tool())
        return self.models[name]

    def run(self, model: str, seed: int, values: dict, *, key: str | None = None, status: str = "completed",
            role: str = "paper", config: dict | None = None) -> tuple[str, dict]:
        """A run with one metric per entry of `values`. Returns the run id and {metric name: metric id}."""
        run_id = store.insert(self.db, "run", {
            "project_id": self.project, "experiment_id": self.experiment, "model_id": self.model(model, role),
            "dataset_id": self.dataset, "status": status, "seed": seed, "config_json": config or {},
            "config_sha256": "f" * 64, "code_commit": None, "code_tree_sha256": "c" * 64, "code_dirty": 0,
            "env_json": {}, "executor": "local-cpu", "started_at": utcnow(),
            "finished_at": None if status == "running" else utcnow(), "plan_key": key}, tool())
        artifact = store.insert(self.db, "artifact", {
            "project_id": self.project, "run_id": run_id, "kind": "predictions",
            "uri": f"runs/{run_id}/predictions.parquet", "sha256": "a" * 64, "format": "parquet", "bytes": 1},
            tool())
        ids = {name: store.insert(self.db, "metric", {
            "project_id": self.project, "run_id": run_id, "predictions_artifact_id": artifact, "name": name,
            "value": value, "scale": "standardized", "n_obs": 10, "formula_ref": "auditpapers.metrics:mse",
            "formula_sha256": "e" * 64}, tool()) for name, value in values.items()}
        return run_id, ids

    def grid(self) -> dict:
        """The rehearsal's DLinear column: final runs keyed run-..., tuning runs keyed tune-...

        Returns {"final": [metric id, ...], "tuning": [metric id, ...]} of the mse metrics.
        """
        final = [self.run("DLinear", seed, {"mse": value}, key=f"run-{seed}")[1]["mse"] for seed, value in FINAL]
        tuning = [self.run("DLinear", 2021, {"mse": value}, key=key)[1]["mse"] for key, value in TUNING]
        return {"final": final, "tuning": tuning}


class FinalMetrics(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, self.beta = world()
        self.records = Records(self.db, self.alpha)

    def ids(self, **narrow):
        return [row["metric_id"] for row in results.final_metrics(self.db, self.alpha, **narrow)]

    def test_tuning_runs_superseded_values_and_unfinished_runs_are_not_results(self):
        grid = self.records.grid()
        self.records.run("DLinear", 2024, {"mse": 0.1}, key="run-2024", status="failed")
        self.records.run("DLinear", 2025, {"mse": 0.1}, status="running")
        corrected, _ = invalidation.correct_metric(self.db, self.alpha, grid["final"][1], 0.4, "a correction", tool())
        self.assertEqual(self.ids(), [grid["final"][0], corrected, grid["final"][2]])
        self.assertTrue(results.is_tuning("tune-x") and not results.is_tuning("run-x") and not results.is_tuning(None))

    def test_a_run_that_answers_no_plan_is_a_final_run(self):
        _, first = self.records.run("DLinear", 1, {"mse": 0.4, "mae": 0.3})
        _, second = self.records.run("Repeat", 0, {"mse": 1.2}, role="baseline")
        self.assertEqual(self.ids(), [first["mae"], first["mse"], second["mse"]])
        self.assertEqual(self.ids(metric="mse"), [first["mse"], second["mse"]])

    def test_when_two_completed_runs_answer_one_key_the_first_is_the_result(self):
        _, first = self.records.run("DLinear", 1, {"mse": 0.4}, key="run-1")
        self.records.run("DLinear", 1, {"mse": 0.3}, key="run-1")
        self.assertEqual(self.ids(), [first["mse"]])

    def test_a_failed_attempt_before_the_completed_one_does_not_hide_it(self):
        self.records.run("DLinear", 1, {}, key="run-1", status="failed")
        _, retried = self.records.run("DLinear", 1, {"mse": 0.4}, key="run-1")
        self.assertEqual(self.ids(), [retried["mse"]])

    def test_narrowed_to_an_experiment_to_real_data_and_to_the_project(self):
        mine = self.records.run("DLinear", 1, {"mse": 0.4})[1]["mse"]
        other = Records(self.db, self.alpha, kind="synthetic", experiment="other")
        synthetic = other.run("DLinear", 1, {"mse": 0.5})[1]["mse"]
        Records(self.db, self.beta).run("DLinear", 1, {"mse": 0.6})
        self.assertEqual(self.ids(), [mine, synthetic])
        self.assertEqual(self.ids(experiment_id=self.records.experiment), [mine])
        self.assertEqual(self.ids(real_only=True), [mine])

    def test_ordered_by_model_then_seed_and_summarised_by_run(self):
        for seed, value in ((3, 0.3), (1, 0.5), (2, 0.4)):
            self.records.run("DLinear", seed, {"mse": value})
        self.records.run("Linear", 1, {"mse": 0.45}, role="ablation")
        rows = results.final_metrics(self.db, self.alpha)
        self.assertEqual([(row["model"], row["seed"]) for row in rows],
                         [("DLinear", 1), ("DLinear", 2), ("DLinear", 3), ("Linear", 1)])
        dlinear, linear = results.summary(rows)
        self.assertEqual((dlinear["model"], dlinear["metric"], dlinear["runs"]), ("DLinear", "mse", 3))
        self.assertAlmostEqual(dlinear["mean"], 0.4)
        self.assertEqual((dlinear["lowest"], dlinear["highest"]), (0.3, 0.5))
        self.assertEqual((linear["model"], linear["runs"], linear["mean"]), ("Linear", 1, 0.45))
        self.assertEqual(results.summary([]), [])


if __name__ == "__main__":
    unittest.main()
