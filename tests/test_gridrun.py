"""The grid runner for local models (ADR-054): it makes the planned runs the database lacks.

Every test runs a small study on a generated dataset, in a temporary home and a database
in memory.
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _study
from _runs import a_run
from _util import HUMAN, ROOT, memory_db
from click.testing import CliRunner

from auditpapers import audit, design, grid, gridrun, pilot, store
from auditpapers.cli import main
from auditpapers.db import connect

_CODE_STATE = None


def _breaks(x, horizon):
    raise ValueError("the model broke")


class Runner(unittest.TestCase):
    def setUp(self):
        global _CODE_STATE
        if _CODE_STATE is None:
            _CODE_STATE = pilot.code_state(ROOT)
        patch = mock.patch.object(gridrun, "code_state", lambda repo_root=None: dict(_CODE_STATE))
        patch.start()
        self.addCleanup(patch.stop)
        self._tmp = tempfile.TemporaryDirectory(prefix="auditpapers-test-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.home = self.root / "home"
        self.db = memory_db()

    def study(self, body=None, data=None):
        self.body = body or _study.body()
        return _study.write(self.root / "study", self.body, data)

    def run_grid(self, directory=None, **more):
        return gridrun.run(self.db, self.home, directory or self.root / "study", repo_root=ROOT, **more)

    def count(self, table, where="1 = 1", values=()):
        return self.db.one(f"SELECT COUNT(*) AS n FROM {table} WHERE {where}", values)["n"]

    def state(self):
        return grid.state(self.db, self.body)


class EveryLocalRun(Runner):
    def test_every_planned_run_is_made_once_with_its_key_and_scored_from_its_table(self):
        self.study()
        found = self.run_grid()
        self.assertEqual((found["completed"], found["failed"]), (10, 0))
        self.assertEqual(self.state().counts, {"final": {"completed": 10}})
        planned = [run.key for run in design.runs(self.body)]
        self.assertEqual([row["plan_key"] for row in self.db.query(
            "SELECT plan_key FROM run ORDER BY started_at, created_at, rowid")], planned)
        self.assertEqual([made["key"] for made in found["made"]], planned)
        self.assertEqual(self.count("run", "status = 'completed' AND executor = 'local-cpu'"), 10)
        self.assertEqual(self.count("metric"), 20)
        self.assertEqual(self.count("artifact", "kind = 'predictions'"), 10)
        self.assertEqual(self.count("claim"), 0)
        self.assertEqual(self.count("analysis"), 0)
        self.assertEqual(audit.verify(self.db), (True, None))

    def test_a_run_says_what_it_was_trained_with_and_a_trained_one_keeps_its_validation_loss(self):
        self.study()
        self.run_grid()
        rows = self.db.query("SELECT run.id AS id, run.seed AS seed, run.config_json AS config, model.name AS model "
                             "FROM run JOIN model ON model.id = run.model_id")
        for row in rows:
            config = json.loads(row["config"])
            self.assertEqual((config["model"], config["study"], config["dataset"], config["lookback"]),
                             (row["model"], "small-study", "synth", 24))
            self.assertIn(config["horizon"], (12, 6))
            self.assertEqual(config["kind"], "final")
            self.assertIsNone(config["tuning_point"])
            manifest = json.loads((self.home / "runs" / row["id"] / "manifest.json").read_text(encoding="utf-8"))
            if row["model"] == "Repeat":
                self.assertEqual((config["configuration"], row["seed"], manifest["training"]), ({}, 0, None))
            else:
                self.assertEqual(config["configuration"]["learning_rate"], 0.005)
                self.assertIn("best_val_loss", manifest["training"])
        kernels = {json.loads(row["config"])["configuration"].get("moving_average_kernel")
                   for row in rows if row["model"] == "DLinear"}
        self.assertEqual(kernels, {5})

    def test_the_ablation_is_the_studied_model_without_its_decomposition(self):
        body = _study.body()
        body["models"][0]["configuration"]["moving_average_kernel"] = 1
        self.study(body)
        self.run_grid()
        values = {}
        for row in self.db.query(
                "SELECT model.name AS model, run.seed AS seed, run.config_json AS config, metric.value AS value "
                "FROM metric JOIN run ON run.id = metric.run_id JOIN model ON model.id = run.model_id "
                "WHERE metric.name = 'mse' AND model.name != 'Repeat'"):
            values.setdefault((row["seed"], json.loads(row["config"])["horizon"]), {})[row["model"]] = row["value"]
        self.assertEqual(len(values), 4)
        for pair in values.values():
            self.assertEqual(pair["DLinear"], pair["Linear"])

    def test_a_leak_found_before_the_call_was_cut_is_still_written(self):
        """Sweep S-092: the observation was written after the loop only; the runs made before an interruption
        are not made again, so their finding was written nowhere."""
        from types import SimpleNamespace
        real, made_before = gridrun.localrun.execute, []

        def leaky_then_cut(*args, **kwargs):
            if made_before:
                raise KeyboardInterrupt
            made_before.append(1)
            made = real(*args, **kwargs)
            made["leak_findings"] = [SimpleNamespace(message="a test row was seen in training")]
            return made

        self.study()
        with mock.patch.object(gridrun.localrun, "execute", leaky_then_cut), self.assertRaises(KeyboardInterrupt):
            self.run_grid()
        (seen,) = self.db.query("SELECT text FROM observation")
        self.assertIn("temporal-leakage detector fired", seen["text"])
        self.assertIn("a test row was seen in training", seen["text"])

    def test_a_finding_that_cannot_be_written_does_not_replace_what_ended_the_call(self):
        """Review of the sweep's fixes, R-04: the write was in a `finally`, so its own error was what the
        caller saw in place of the interruption."""
        from types import SimpleNamespace
        real, made_before = gridrun.localrun.execute, []
        insert = gridrun.store.insert

        def leaky_then_cut(*args, **kwargs):
            if made_before:
                raise KeyboardInterrupt
            made_before.append(1)
            made = real(*args, **kwargs)
            made["leak_findings"] = [SimpleNamespace(message="a test row was seen in training")]
            return made

        def no_observation(db, table, *rest, **more):
            if table == "observation":
                raise RuntimeError("the database is busy")
            return insert(db, table, *rest, **more)

        self.study()
        with mock.patch.object(gridrun.localrun, "execute", leaky_then_cut), \
                mock.patch.object(gridrun.store, "insert", no_observation), self.assertRaises(KeyboardInterrupt):
            self.run_grid()

    def test_a_second_call_makes_nothing_and_writes_nothing(self):
        self.study()
        self.run_grid()
        before = self.count("audit_log")
        found = self.run_grid()
        self.assertEqual((found["made"], found["completed"], found["failed"]), ([], 0, 0))
        self.assertEqual(self.count("audit_log"), before)
        self.assertEqual(self.count("run"), 10)

    def test_a_call_that_stops_early_is_taken_up_where_it_stopped(self):
        self.study()
        first = self.run_grid(limit=3)
        self.assertEqual((first["completed"], first["left"]), (3, 7))
        self.assertEqual(self.state().counts, {"final": {"completed": 3, "missing": 7}})
        second = self.run_grid()
        self.assertEqual((second["completed"], second["left"]), (7, 0))
        self.assertEqual(self.count("run"), 10)
        self.assertEqual(self.count("experiment"), 1)
        self.assertEqual(self.db.one("SELECT COUNT(DISTINCT plan_key) AS n FROM run")["n"], 10)

    def test_a_model_trained_elsewhere_is_not_run_here(self):
        body = _study.body()
        body["models"].append({"name": "PatchTST", "role": "baseline", "executor": "kaggle",
                               "origin": {"kind": "third_party",
                                          "manifest": str(ROOT / "third_party" / "patchtst" / "manifest.yaml")},
                               "tuning": {"budget_runs": 0}})
        self.study(body)
        found = self.run_grid()
        self.assertEqual((found["completed"], found["remote"]), (10, 4))
        self.assertEqual(self.state().counts, {"final": {"completed": 10, "missing": 4}})
        self.assertEqual(self.count("model", "name = 'PatchTST'"), 0)


class AFailure(Runner):
    def test_a_run_that_fails_is_tried_once_more_under_the_same_key(self):
        self.study()
        calls = []

        def once(x, horizon):
            calls.append(1)
            if len(calls) == 1:
                raise ValueError("the model broke")
            return gridrun_repeat(x, horizon)

        gridrun_repeat = gridrun.repeat_last
        with mock.patch.object(gridrun, "repeat_last", once):
            found = self.run_grid()
        self.assertEqual((found["completed"], found["failed"]), (10, 0))
        key = next(run.key for run in design.runs(self.body) if run.model == "Repeat")
        self.assertEqual([row["status"] for row in self.db.query(
            "SELECT status FROM run WHERE plan_key = ? ORDER BY started_at, rowid", (key,))], ["failed", "completed"])
        self.assertEqual(self.count("run"), 11)
        self.assertEqual(self.state().counts, {"final": {"completed": 10}})
        attempts = [made for made in found["made"] if made["key"] == key]
        self.assertEqual([made["status"] for made in attempts], ["failed", "completed"])
        self.assertIn("the model broke", attempts[0]["error"])

    def test_a_run_that_fails_twice_is_reported_and_the_others_are_still_made(self):
        self.study()
        with mock.patch.object(gridrun, "repeat_last", _breaks):
            found = self.run_grid()
        self.assertEqual((found["completed"], found["failed"]), (8, 2))
        self.assertEqual(self.state().counts, {"final": {"completed": 8, "failed": 2}})
        self.assertEqual(self.count("run", "status = 'failed'"), 4)
        again = self.run_grid()
        self.assertEqual((again["made"], again["completed"], again["failed"]), ([], 0, 0))
        self.assertEqual(self.count("run"), 12)

    def test_why_each_attempt_failed_is_kept_in_the_database(self):
        # executors-G6: the reason is not only in the returned entry and the terminal's log line.
        self.study()
        with mock.patch.object(gridrun, "repeat_last", _breaks):
            found = self.run_grid()
        failed = [made["run_id"] for made in found["made"] if made["status"] == "failed"]
        self.assertEqual(failed, [None] * 4)            # the entry has no run id: the database is where it is
        rows = self.db.query("SELECT a.details_json AS details FROM audit_log a JOIN run r ON r.id = a.subject_id "
                             "WHERE a.action = 'run:failed' AND r.status = 'failed'")
        self.assertEqual(len(rows), 4)
        self.assertEqual({json.loads(row["details"])["reason"] for row in rows}, {"ValueError: the model broke"})
        self.assertEqual(audit.verify(self.db), (True, None))

    def test_a_run_that_failed_once_in_an_earlier_call_gets_its_one_retry(self):
        self.study()
        key = design.runs(self.body)[0].key
        a_run(self.db, store.ensure_project(self.db, "small-study", HUMAN), status="failed", plan_key=key)
        self.assertEqual(self.state().counts, {"final": {"retry": 1, "missing": 9}})
        with mock.patch.object(gridrun.DLinear, "fit", side_effect=ValueError("the training broke")):
            found = self.run_grid(limit=1)
        self.assertEqual((found["completed"], found["failed"], len(found["made"])), (0, 1, 1))
        self.assertEqual(self.count("run", "plan_key = ?", (key,)), 2)
        self.assertEqual(self.state().counts, {"final": {"failed": 1, "missing": 9}})
        after = self.run_grid()
        self.assertEqual((after["completed"], after["failed"]), (9, 0))
        self.assertEqual(self.count("run", "plan_key = ?", (key,)), 2)

    def test_a_key_whose_only_run_was_cancelled_is_made_again_one_attempt_per_call(self):
        # study-run-G5, as grid.py says it: a cancelled run is not an answer, but it is an attempt.
        self.study()
        key = design.runs(self.body)[0].key
        a_run(self.db, store.ensure_project(self.db, "small-study", HUMAN), status="cancelled", plan_key=key)
        self.assertEqual((self.state().attempted, self.state().counts), (1, {"final": {"missing": 10}}))
        with mock.patch.object(gridrun.DLinear, "fit", side_effect=ValueError("the training broke")):
            found = self.run_grid(limit=1)
        self.assertEqual([made["key"] for made in found["made"]], [key])        # one attempt, not two
        self.assertEqual(self.state().counts, {"final": {"retry": 1, "missing": 9}})
        self.assertEqual(self.run_grid()["completed"], 10)

    def test_a_study_that_says_report_as_failed_is_not_tried_again(self):
        body = _study.body()
        body["stopping_rule"]["on_failed_run"] = "report_as_failed"
        self.study(body)
        with mock.patch.object(gridrun, "repeat_last", _breaks):
            found = self.run_grid()
        self.assertEqual((found["completed"], found["failed"]), (8, 2))
        self.assertEqual(self.count("run", "status = 'failed'"), 2)
        self.assertEqual(self.state().counts, {"final": {"completed": 8, "failed": 2}})
        self.assertEqual(self.run_grid()["made"], [])


class TheStoppingRule(Runner):
    def test_no_new_run_starts_once_the_rule_is_reached(self):
        self.study(_study.body(max_runs=10))
        a_run(self.db, store.ensure_project(self.db, "small-study", HUMAN), plan_key="run-of-an-older-plan")
        found = self.run_grid()
        self.assertEqual((found["completed"], found["stopped"]), (9, 1))
        self.assertEqual(self.state().attempted, 10)
        self.assertEqual(self.run_grid()["made"], [])


class Tuning(Runner):
    """The chosen point: lowest validation loss among the completed tuning runs, recorded once."""

    def selections(self):
        rows = self.db.query("SELECT * FROM analysis WHERE test = 'tuning_selection' ORDER BY created_at, rowid")
        return [{**row, "design": json.loads(row["design_json"]), "result": json.loads(row["result_json"])}
                for row in rows]

    def validation_loss(self, run_id):
        manifest = json.loads((self.home / "runs" / run_id / "manifest.json").read_text(encoding="utf-8"))
        return manifest["training"]["best_val_loss"]

    def final_configs(self, model):
        return [json.loads(row["config"]) for row in self.db.query(
            "SELECT run.config_json AS config FROM run JOIN model ON model.id = run.model_id "
            "WHERE model.name = ? AND run.plan_key LIKE 'run-%' AND run.status = 'completed'", (model,))]

    def test_tuning_runs_are_made_with_their_point(self):
        self.study(_study.body(tuned=True))
        found = self.run_grid(limit=4)
        planned = design.tuning(self.body)
        self.assertEqual(len(planned), 4)
        self.assertEqual((found["completed"], found["left"]), (4, 10))
        self.assertEqual({made["kind"] for made in found["made"]}, {"tuning"})
        for run in planned:
            row = self.db.one("SELECT run.seed AS seed, run.config_json AS config, model.name AS model FROM run "
                              "JOIN model ON model.id = run.model_id WHERE plan_key = ?", (run.key,))
            config = json.loads(row["config"])
            self.assertEqual((row["model"], row["seed"], config["kind"], config["tuning_point"]),
                             (run.model, 1, "tuning", run.point))
            self.assertEqual(config["configuration"]["learning_rate"], run.point["learning_rate"])
            self.assertEqual(config["configuration"]["batch_size"], 32)
            self.assertEqual((config["lookback"], config["horizon"]), (24, 12))
            self.assertIsNone(config["selection"])
        self.assertEqual(self.selections(), [])

    def test_the_point_with_the_lowest_validation_loss_is_chosen_once_and_the_final_runs_use_it(self):
        self.study(_study.body(tuned=True))
        found = self.run_grid()
        self.assertEqual((found["completed"], found["failed"], found["waiting"], found["unchosen"]), (14, 0, 0, 0))
        self.assertEqual(self.state().counts, {"tuning": {"completed": 4}, "final": {"completed": 10}})
        chosen = self.selections()
        self.assertEqual([(row["design"]["model"], row["design"]["unit"]) for row in chosen],
                         [("DLinear", "small-study"), ("Linear", "small-study")])
        for row in chosen:
            self.assertEqual((row["kind"], row["deviation"], row["actor"]), ("confirmatory", None, "tool:gridrun"))
            self.assertIsNone(row["experiment_id"])      # not a test of the experiment: `conclusions` reads those
            candidates = row["design"]["candidates"]
            self.assertEqual([item["index"] for item in candidates], [1, 2])
            self.assertEqual(row["design"]["failed"], [])
            for item in candidates:
                self.assertEqual(item["best_val_loss"], self.validation_loss(item["run_id"]))
            best = min(candidates, key=lambda item: (item["best_val_loss"], item["index"]))
            self.assertEqual(row["result"]["chosen"], best)
            self.assertIn("validation", row["design"]["rule"])
            configs = self.final_configs(row["design"]["model"])
            self.assertEqual(len(configs), 4)
            for config in configs:
                self.assertEqual((config["tuning_point"], config["selection"]), (best["point"], row["id"]))
                self.assertEqual(config["configuration"]["learning_rate"], best["point"]["learning_rate"])
        for config in self.final_configs("Repeat"):
            self.assertEqual((config["tuning_point"], config["selection"]), (None, None))
        before = self.count("audit_log")
        self.assertEqual(self.run_grid()["made"], [])
        self.assertEqual((len(self.selections()), self.count("audit_log")), (2, before))

    def test_the_final_runs_wait_while_a_tuning_run_of_their_model_is_not_finished(self):
        self.study(_study.body(tuned=True))
        running = next(run.key for run in design.tuning(self.body) if run.model == "DLinear")
        a_run(self.db, store.ensure_project(self.db, "small-study", HUMAN), status="running", plan_key=running)
        found = self.run_grid()
        self.assertEqual((found["completed"], found["waiting"]), (3 + 4 + 2, 4))
        self.assertEqual([row["design"]["model"] for row in self.selections()], ["Linear"])
        self.assertEqual(self.final_configs("DLinear"), [])

    def test_a_point_that_failed_is_left_out_and_named(self):
        self.study(_study.body(tuned=True))
        real = gridrun.DLinear.fit

        def fit(model, prepared, **said):
            if said["learning_rate"] == 0.001:
                raise ValueError("the training broke")
            return real(model, prepared, **said)

        with mock.patch.object(gridrun.DLinear, "fit", fit):
            found = self.run_grid(limit=4)
        self.assertEqual((found["completed"], found["failed"]), (2, 2))
        found = self.run_grid()
        self.assertEqual((found["completed"], found["unchosen"]), (10, 0))
        failed = {run.model: run.key for run in design.tuning(self.body) if run.point["learning_rate"] == 0.001}
        for row in self.selections():
            self.assertEqual(row["design"]["failed"], [failed[row["design"]["model"]]])
            self.assertEqual(row["result"]["chosen"]["point"], {"learning_rate": 0.01})
        self.assertEqual({config["configuration"]["learning_rate"] for config in self.final_configs("DLinear")},
                         {0.01})

    def test_with_no_tuning_run_completed_the_final_runs_are_not_made_and_that_is_recorded(self):
        self.study(_study.body(tuned=True))
        with mock.patch.object(gridrun.DLinear, "fit", side_effect=ValueError("the training broke")):
            found = self.run_grid(limit=4)
        self.assertEqual(found["failed"], 4)
        found = self.run_grid()
        self.assertEqual((found["completed"], found["unchosen"], found["waiting"]), (2, 8, 0))
        self.assertEqual([row["result"]["chosen"] for row in self.selections()], [None, None])
        # Not made, and reported as such: the grid is finished (`hypotheses` reads it), not waiting for ever.
        self.assertEqual(self.state().counts, {"tuning": {"failed": 4}, "final": {"completed": 2, "unchosen": 8}})
        again = self.run_grid()
        self.assertEqual((again["made"], again["unchosen"], len(self.selections())), ([], 8, 2))

    def space(self, values):
        body = _study.body(tuned=True)
        for item in body["models"][:2]:
            item["tuning"]["space"] = {"learning_rate": list(values)}
        return body

    def test_a_choice_made_among_other_points_is_not_used(self):
        # Version 1 chooses among 0.01 and 0.001; version 2 of the protocol searches another space.
        self.study(_study.body(tuned=True))
        self.run_grid()
        self.assertEqual(len(self.selections()), 2)
        self.study(self.space([0.05, 0.0005]))
        found = self.run_grid()
        self.assertEqual((found["completed"], found["failed"], found["unchosen"]), (4 + 8, 0, 0))
        chosen = self.selections()[2:]
        self.assertEqual([(row["design"]["model"], row["design"]["unit"]) for row in chosen],
                         [("DLinear", "small-study"), ("Linear", "small-study")])
        keys = {run.key for run in design.tuning(self.body)}
        for row in chosen:
            self.assertEqual({item["key"] for item in row["design"]["candidates"]} | set(row["design"]["failed"]),
                             {run.key for run in design.tuning(self.body) if run.model == row["design"]["model"]})
            self.assertTrue({item["key"] for item in row["design"]["candidates"]} <= keys)
            self.assertIn(row["result"]["chosen"]["point"]["learning_rate"], (0.05, 0.0005))
        finals = {run.key for run in design.runs(self.body) if run.model != "Repeat"}
        for row in self.db.query("SELECT plan_key, config_json FROM run WHERE status = 'completed'"):
            if row["plan_key"] in finals:
                config = json.loads(row["config_json"])
                self.assertIn(config["configuration"]["learning_rate"], (0.05, 0.0005))
                self.assertIn(config["selection"], [item["id"] for item in chosen])

    def test_a_model_left_with_no_point_is_tuned_again_in_a_new_space(self):
        self.study(_study.body(tuned=True))
        with mock.patch.object(gridrun.DLinear, "fit", side_effect=ValueError("the training broke")):
            self.run_grid()
        self.assertEqual(self.state().counts["final"], {"completed": 2, "unchosen": 8})
        self.study(self.space([0.02, 0.002]))
        found = self.run_grid()
        self.assertEqual((found["completed"], found["unchosen"]), (4 + 8, 0))
        self.assertEqual(self.state().counts, {"tuning": {"completed": 4}, "final": {"completed": 10}})

    def test_a_choice_is_never_made_again(self):
        self.study(_study.body(tuned=True))
        self.run_grid(limit=5)                      # the four tuning runs and the first final run
        first = self.selections()
        self.assertEqual(len(first), 1)
        late = design.tuning(self.body)[0].key      # a later run under a tuning key changes nothing
        a_run(self.db, self.db.one("SELECT id FROM project")["id"], plan_key=late)
        self.run_grid()
        self.assertEqual(self.selections()[0], first[0])
        self.assertEqual(len(self.selections()), 2)

    def test_a_manifest_changed_after_the_run_is_not_read(self):
        self.study(_study.body(tuned=True))
        found = self.run_grid(limit=4)
        path = self.home / "runs" / found["made"][0]["run_id"] / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["training"]["best_val_loss"] = 0.0
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(gridrun.GridError, "manifest of run .* is not the file that was recorded"):
            self.run_grid()
        self.assertEqual(self.selections(), [])


class Refused(Runner):
    def refused(self, said, directory=None):
        with self.assertRaisesRegex(gridrun.GridError, said):
            self.run_grid(directory)
        self.assertEqual((self.count("project"), self.count("run"), self.count("audit_log")), (0, 0, 0))
        self.assertFalse(self.home.exists() and any(self.home.rglob("*")))

    def test_a_design_with_problems(self):
        body = _study.body()
        body["hypotheses"][0]["test"]["comparison"] = ["DLinear", "DLinear"]
        self.study(body)
        self.refused("compares a model with itself")

    def test_real_data_without_a_signature(self):
        self.refused("not signed", ROOT / "protocols" / "examples" / "study")

    def test_a_local_model_this_code_does_not_have(self):
        body = _study.body()
        body["models"][2]["name"] = "SeasonalNaive"
        self.study(body)
        self.refused("SeasonalNaive.*is not a model that runs here")

    def test_a_trained_model_with_a_value_missing(self):
        body = _study.body()
        del body["models"][0]["configuration"]["learning_rate"]
        del body["models"][1]["configuration"]["max_epochs"]
        self.study(body)
        self.refused("models.DLinear: configuration lacks learning_rate.*models.Linear: configuration lacks max_epochs")

    def test_a_value_the_model_does_not_take(self):
        body = _study.body()
        body["models"][1]["configuration"]["moving_average_kernel"] = 25
        body["models"][2]["configuration"] = {"period": 24}
        self.study(body)
        self.refused("models.Linear: configuration has moving_average_kernel.*models.Repeat: configuration has period")

    def test_a_tuning_name_that_is_not_in_the_configuration(self):
        body = _study.body(tuned=True)
        for item in body["models"][:2]:
            item["tuning"]["space"] = {"weight_decay": [0.0, 0.1]}
        self.study(body)
        self.refused("models.DLinear: tuning.space names weight_decay, which its configuration does not have")

    def test_metrics_asked_on_the_original_scale(self):
        # conclusions-P9: no code puts predictions back on the original scale; the label would be wrong.
        body = _study.body()
        body["metric_scale"] = "original"
        self.study(body)
        self.refused("metric_scale: 'original' is not computed by this code")

    def test_a_generated_dataset_that_is_not_the_one_of_its_manifest(self):
        data = _study.manifest()
        data["sha256"] = "0" * 64
        self.study(data=data)
        self.refused("synth.*is not the one its manifest pins")


class Command(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="auditpapers-test-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.directory = str(_study.write(self.root / "study"))

    def call(self, *args, home=True):
        env = {"AUDITPAPERS_HOME": str(self.root / "home")} if home else {}
        with mock.patch.dict(os.environ, env):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            if home:
                return CliRunner().invoke(main, ["study", "run", self.directory, *args])
            os.environ.pop("AUDITPAPERS_HOME", None)
            # A guard that regressed would fall back to ./var: run in an empty folder of this test.
            here, cwd = os.getcwd(), self.root / "cwd"
            cwd.mkdir(exist_ok=True)
            os.chdir(cwd)
            try:
                out = CliRunner().invoke(main, ["study", "run", self.directory, *args])
            finally:
                os.chdir(here)
            self.assertFalse((cwd / "var").exists())
            return out

    def test_it_runs_only_in_a_scratch_home(self):
        out = self.call(home=False)
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn("set AUDITPAPERS_HOME to a scratch home", out.output)
        self.assertFalse((self.root / "home").exists())

    def test_it_makes_the_runs_and_says_what_it_did(self):
        out = self.call("--limit", "2")
        self.assertEqual(out.exit_code, 0, out.output)
        self.assertIn("completed 2", out.output)
        self.assertIn("8 run(s) left for another call", out.output)
        self.assertIn("no claim was written", out.output)
        db = connect(f"sqlite:///{(self.root / 'home' / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(db.close)
        self.assertEqual(db.one("SELECT COUNT(*) AS n FROM run WHERE plan_key IS NOT NULL")["n"], 2)
        status = CliRunner().invoke(main, ["study", "status", self.directory],
                                    env={"AUDITPAPERS_HOME": str(self.root / "home")})
        self.assertIn("final: 10 planned  completed 2  missing 8", status.output)

    def test_a_study_that_cannot_run_says_why(self):
        _study.write(self.root / "study", data={**_study.manifest(), "sha256": "0" * 64})
        out = self.call()
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn("is not the one its manifest pins", out.output)


if __name__ == "__main__":
    unittest.main()
