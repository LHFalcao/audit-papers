"""Recording a checked training return: a run, its prediction table, its metrics.

The return is made here with NumPy: no training, no network. What is under test is that
a deep run enters the database the way a run of the pilot does, that nothing is concluded
from it, and that a return which fails its check is kept as a failed run.
"""
import json
import os
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from _training_world import HORIZON, LOOKBACK, TrainingWorld, github
from _util import DRAFT_PROTOCOL_DIR, ROOT, memory_db, tool

from auditpapers import audit, deeprun, lineage, store, training
from auditpapers.data.ett import ETT_COLUMNS
from auditpapers.executors import kaggle
from auditpapers.executors import manual as manual_executor
from auditpapers.hashing import sha256_file, sha256_json, sha256_tree
from auditpapers.models.naive import repeat_last
from auditpapers.tables import read_table


class Recording(TrainingWorld, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.db = memory_db()

    def record(self, out, **more):
        return deeprun.record(self.db, self.home, out, self.package, dataset_manifest=self.dataset_manifest,
                              protocol_dir=DRAFT_PROTOCOL_DIR, key="job-1", repo_root=ROOT,
                              **{"executor": "manual", **more})

    def count(self, table):
        return self.db.one(f"SELECT COUNT(*) AS n FROM {table}")["n"]

    def test_a_checked_return_becomes_a_completed_run_with_what_trained_it(self):
        out = self.returned()
        found = self.record(out)
        self.assertEqual((found["status"], found["already"]), ("completed", False))
        run = self.db.one("SELECT * FROM run WHERE id = ?", (found["run_id"],))
        self.assertEqual((run["status"], run["executor"], run["seed"]), ("completed", "manual", 7))
        config = json.loads(run["config_json"])
        self.assertEqual(config["job_key"], "job-1")
        self.assertEqual(config["job"], json.loads((self.package / "data" / "job.json").read_text(encoding="utf-8")))
        self.assertEqual(run["config_sha256"], sha256_json(config))
        self.assertEqual(run["code_tree_sha256"], sha256_tree(self.package / "code", patterns=("**/*.py",)))
        self.assertEqual(run["code_tree_sha256"], self.spec.code_sha256)                   # the code that trained
        environment = json.loads(run["env_json"])
        self.assertEqual(environment["trained_on"], {"torch": "x"})
        self.assertIn("numpy", environment["scored_on"])
        model = self.db.one("SELECT name, role, config_json FROM model WHERE id = ?", (run["model_id"],))
        self.assertEqual((model["name"], model["role"]), ("PatchTST", "paper"))
        self.assertEqual(json.loads(model["config_json"])["third_party"]["commit"], "b" * 40)
        dataset = self.db.one("SELECT name, kind FROM dataset WHERE id = ?", (run["dataset_id"],))
        self.assertEqual((dataset["name"], dataset["kind"]), ("Series", "real"))

    def test_the_predictions_are_kept_as_the_projects_table_and_the_returned_files_beside_it(self):
        out = self.returned()
        found = self.record(out)
        artifacts = self.db.query("SELECT kind, uri, sha256, format FROM artifact WHERE run_id = ?", (found["run_id"],))
        table = [a for a in artifacts if a["kind"] == "predictions"]
        self.assertEqual(len(table), 1)
        frame = read_table(self.home / table[0]["uri"])
        self.assertEqual(sha256_file(self.home / table[0]["uri"]), table[0]["sha256"])
        self.assertEqual(len(frame), self.targets.size)
        self.assertEqual(set(frame["channel"]), set(ETT_COLUMNS))
        self.assertTrue(frame["run_id"].eq(found["run_id"]).all())
        np.testing.assert_array_equal(frame["y_true"].to_numpy(), self.targets.reshape(-1).astype(np.float64))
        kept = {Path(a["uri"]).name: a["sha256"] for a in artifacts if a["kind"] == "log"}
        for name in ("predictions.npy", "train_log.json", "environment.json"):
            self.assertEqual(kept[name], sha256_file(out / name))
            self.assertTrue((self.home / "runs" / found["run_id"] / "returned" / name).is_file())
        self.assertIn("manifest.json", kept)

    def test_the_metrics_are_computed_here_from_the_table_and_nothing_is_concluded(self):
        out = self.returned()
        checked = self.check(out)
        found = self.record(out)
        rows = {r["name"]: r for r in self.db.query("SELECT * FROM metric WHERE run_id = ?", (found["run_id"],))}
        self.assertEqual(set(rows), {"mse", "mae"})
        for name, row in rows.items():
            self.assertAlmostEqual(row["value"], checked[name], places=6)
            self.assertEqual(row["value"], found["metrics"][name])
            self.assertEqual((row["n_obs"], row["status"]), (self.targets.size, "current"))
        self.assertEqual(found["leak_findings"], [])
        self.assertEqual(self.count("claim"), 0)
        self.assertEqual(audit.verify(self.db), (True, None))

    def test_the_metrics_recorded_are_the_ones_asked_for(self):
        """Sweep S-009: a return was always given MSE and MAE, whatever the signed study named."""
        found = self.record(self.returned(), metric_names=("rmse", "mse"))
        rows = {r["name"] for r in self.db.query("SELECT name FROM metric WHERE run_id = ?", (found["run_id"],))}
        self.assertEqual((rows, set(found["metrics"])), ({"rmse", "mse"}, {"rmse", "mse"}))

    def test_a_claim_on_those_metrics_would_verify_like_one_of_the_pilot(self):
        found = self.record(self.returned())
        claim = store.insert(self.db, "claim", {"project_id": found["project_id"],
                                                "experiment_id": found["experiment_id"], "text": "t"}, tool())
        for metric_id in found["metric_ids"].values():
            store.insert(self.db, "claim_evidence", {"project_id": found["project_id"], "claim_id": claim,
                                                     "metric_id": metric_id, "relation": "supports"}, tool())
        self.assertEqual(lineage.verify(self.db, claim, project_id=found["project_id"], home=self.home), [])

    def test_the_same_return_is_recorded_once(self):
        out = self.returned()
        first = self.record(out)
        before = {t: self.count(t) for t in ("run", "artifact", "metric", "experiment", "model", "audit_log")}
        again = self.record(out)
        self.assertEqual((again["run_id"], again["already"], again["metrics"]), (first["run_id"], True, first["metrics"]))
        self.assertEqual({t: self.count(t) for t in before}, before)

    def test_a_job_recorded_at_one_place_is_not_recorded_again_under_another_name(self):
        """Sweep S-073: the same return under another --executor became a second run with its own metrics."""
        out = self.returned()
        self.record(out)
        with self.assertRaisesRegex(ValueError, "already recorded as trained at 'manual'"):
            self.record(out, executor="apuana")
        self.assertEqual(self.count("run"), 1)

    def test_a_home_without_the_dataset_records_no_failed_run(self):
        """Sweep S-082: a dataset that is not here was read as a verdict on the return, and spent an attempt."""
        out = self.returned()
        with mock.patch.object(deeprun.training.fetch, "locate", return_value=None), \
                self.assertRaisesRegex(deeprun.ExecutorError, "dataset not found in the bronze layer"):
            self.record(out, plan_key="run-abc")
        self.assertEqual((self.count("run"), self.count("audit_log")), (0, 0))

    def test_a_return_names_the_planned_run_it_answers_and_keeps_that_name(self):
        out = self.returned()
        found = self.record(out, plan_key="run-abc")
        self.assertEqual(self.db.one("SELECT plan_key FROM run WHERE id = ?", (found["run_id"],))["plan_key"],
                         "run-abc")
        self.assertTrue(self.record(out, plan_key="run-abc")["already"])
        self.assertTrue(self.record(out)["already"])
        with self.assertRaisesRegex(ValueError, "plan key never changes"):
            self.record(out, plan_key="run-xyz")
        self.assertEqual(self.count("run"), 1)

    def test_a_failed_return_names_its_planned_run_too_and_one_without_a_plan_names_none(self):
        failed = self.record(self.returned(test_inputs_sha256="0" * 64), plan_key="run-abc")
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(self.db.one("SELECT plan_key FROM run WHERE id = ?", (failed["run_id"],))["plan_key"],
                         "run-abc")
        plain = self.record(self.returned())
        self.assertIsNone(self.db.one("SELECT plan_key FROM run WHERE id = ?", (plain["run_id"],))["plan_key"])

    def test_another_return_of_the_same_job_is_another_run_of_the_same_experiment(self):
        first = self.record(self.returned())
        second = self.record(self.returned(repeat_last(self.inputs, HORIZON) + 0.5))
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertEqual(first["experiment_id"], second["experiment_id"])
        self.assertEqual(self.count("experiment"), 1)

    def test_a_return_that_fails_its_check_is_kept_as_a_failed_run_without_metrics(self):
        broken = repeat_last(self.inputs, HORIZON)
        broken[0, 0, 0] = np.nan
        for make, said in ((lambda: self.returned(test_inputs_sha256="0" * 64), "not the ones cut here"),
                           (lambda: self.returned(broken), "NaN or infinity")):
            with self.subTest(reason=said):
                out = make()                       # both are written to the same folder, one at a time
                found = self.record(out)
                self.assertEqual((found["status"], found["already"]), ("failed", False))
                self.assertIn(said, found["reason"])
                run = self.db.one("SELECT status, finished_at FROM run WHERE id = ?", (found["run_id"],))
                self.assertEqual(run["status"], "failed")
                self.assertTrue(run["finished_at"])
                self.assertEqual(self.db.query("SELECT id FROM metric WHERE run_id = ?", (found["run_id"],)), [])
                kinds = [a["kind"] for a in self.db.query("SELECT kind FROM artifact WHERE run_id = ?",
                                                          (found["run_id"],))]
                self.assertNotIn("predictions", kinds)
                failure = json.loads((self.home / "runs" / found["run_id"] / "failure.json").read_text(encoding="utf-8"))
                self.assertIn(said, failure["reason"])
                again = self.record(out)
                self.assertEqual((again["run_id"], again["already"]), (found["run_id"], True))
        self.assertEqual(self.count("metric"), 0)
        self.assertEqual(audit.verify(self.db), (True, None))

    def test_a_return_that_breaks_while_it_is_scored_keeps_why_in_the_audit_log(self):
        # executors-G6, for a return: the check passed, and the table then failed its contract here.
        with mock.patch.object(deeprun.contracts, "prediction_errors", return_value=["a planted error"]), \
                self.assertRaisesRegex(deeprun.ExecutorError, "a planted error"):
            self.record(self.returned())
        run = self.db.one("SELECT id, status FROM run")
        self.assertEqual(run["status"], "failed")
        details = json.loads(self.db.one("SELECT details_json FROM audit_log WHERE action = 'run:failed' "
                                         "AND subject_id = ?", (run["id"],))["details_json"])
        self.assertIn("ExecutorError: ", details["reason"])
        self.assertIn("a planted error", details["reason"])
        self.assertEqual(audit.verify(self.db), (True, None))

    def test_a_return_that_breaks_at_the_leak_check_leaves_no_metric_behind(self):
        """Sweep S-012: the leak check ran after the metrics were committed."""
        def breaks(*args, **kwargs):
            raise RuntimeError("the leak check broke")

        with mock.patch.object(deeprun.localrun.leakage, "check_predictions", breaks), self.assertRaises(RuntimeError):
            self.record(self.returned())
        self.assertEqual(self.db.one("SELECT status FROM run")["status"], "failed")
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM metric")["n"], 0)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM artifact WHERE kind = 'predictions'")["n"], 0)

    def test_a_return_whose_end_cannot_be_written_keeps_no_metric_either(self):
        """Final review R-0532: the metrics and the 'completed' status were two transactions, so a busy
        database between them left a run 'running' with current metrics."""
        real = deeprun.localrun.end_run

        def busy_at_the_end(db, run_id, status, **more):
            if status == "completed":
                raise RuntimeError("the database is busy")
            return real(db, run_id, status, **more)

        with mock.patch.object(deeprun.localrun, "end_run", busy_at_the_end), \
                self.assertRaisesRegex(RuntimeError, "the database is busy"):
            self.record(self.returned())
        self.assertEqual(self.db.one("SELECT status FROM run")["status"], "failed")
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM metric")["n"], 0)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM artifact WHERE kind = 'predictions'")["n"], 0)

    def test_a_return_with_no_files_is_a_failed_run_too(self):
        empty = self.root / "nothing"
        empty.mkdir()
        found = self.record(empty)
        self.assertEqual(found["status"], "failed")
        self.assertIn("cannot be read", found["reason"])


class Command(TrainingWorld, unittest.TestCase):
    def setUp(self):
        super().setUp()
        # `remote record` checks a return against the package staged beside --package.
        self.package = self.root / "remote" / "patchtst-package" / "job-1"
        spec = training.patchtst_package(
            self.package, self.home, code_manifest=self.code_manifest, dataset_manifest=self.dataset_manifest,
            lookback=LOOKBACK, horizon=HORIZON, gpu=False, download=github)
        self.staged = manual_executor.build_package(spec, "job-1", self.root / "remote")["staged_dir"]

    def reported(self):
        """A return as the job leaves it: its outputs and the report of its bootstrap."""
        out = self.returned()
        manifest = json.loads((self.staged / kaggle.MANIFEST).read_text(encoding="utf-8"))
        outputs = {path.name: sha256_file(path) for path in sorted(out.iterdir()) if path.name != kaggle.RETURN_FILE}
        (out / kaggle.RETURN_FILE).write_text(json.dumps({
            "staged_sha256": kaggle.staged_sha256(manifest["files"]), "exit_code": 0, "outputs": outputs}),
            encoding="utf-8")
        return out

    def invoke(self, home=None):
        from click.testing import CliRunner

        from auditpapers.cli import main
        env = {"AUDITPAPERS_HOME": str(home)} if home else {}
        words = ["remote", "record", str(self.reported()), "--package", str(self.package), "--protocol",
                 str(DRAFT_PROTOCOL_DIR), "--executor", "manual", "--key", "job-1", "--dataset-manifest",
                 str(self.dataset_manifest)]
        runner = CliRunner()
        with mock.patch.dict(os.environ, env):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            if home:
                return runner.invoke(main, words)
            os.environ.pop("AUDITPAPERS_HOME", None)
            # A guard that regressed would fall back to ./var: run in an empty folder of this test.
            here, cwd = os.getcwd(), self.root / "cwd"
            cwd.mkdir(exist_ok=True)
            os.chdir(cwd)
            try:
                result = runner.invoke(main, words)
            finally:
                os.chdir(here)
            self.assertFalse((cwd / "var").exists())
            return result

    def test_the_command_records_in_a_scratch_home_and_says_nothing_is_concluded(self):
        result = self.invoke(self.home)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("completed", result.output)
        self.assertIn("no claim was written", result.output)
        self.assertIn("(recorded before)", self.invoke(self.home).output)
        self.assertTrue((self.home / "auditpapers.sqlite").is_file())

    def test_the_command_refuses_a_place_whose_name_is_not_a_place_name(self):
        from click.testing import CliRunner

        from auditpapers.cli import main
        words = ["remote", "record", str(self.reported()), "--package", str(self.package), "--protocol",
                 str(DRAFT_PROTOCOL_DIR), "--executor", "Manual", "--key", "job-1", "--dataset-manifest",
                 str(self.dataset_manifest)]
        with mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(self.home)}):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            result = CliRunner().invoke(main, words)
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("--executor", result.output)
        self.assertFalse((self.home / "auditpapers.sqlite").is_file())

    def test_the_command_refuses_the_main_home(self):
        result = self.invoke()
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("scratch home", result.output)


if __name__ == "__main__":
    unittest.main()
