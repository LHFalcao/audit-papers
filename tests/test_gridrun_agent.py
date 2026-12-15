"""A model written by an agent, run in the grid of a study (ADR-058).

The file is run through the harness of ADR-028, one planned run at a time, and recorded like any
local model. Here the harness runs in-process; in real use it is the disposable container. The
model of these tests repeats the last value it saw: it must score exactly what the study's own
reference scores, which shows that the harness and the grid cut the same windows.
"""
import json
import os
from unittest import mock

import _study
from click.testing import CliRunner
from test_gridrun import Runner

from auditpapers import agentjob, agentrun, design, gridrun
from auditpapers.cli import main
from auditpapers.db import connect
from auditpapers.hashing import sha256_bytes


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))

FILE = "models/written.py"
BREAKS = "def make_model(lookback, horizon, channels, seed):\n    raise ValueError('the model broke')\n"
WRONG_SHAPE = '''import numpy as np


class Short:
    def fit(self, x_train, y_train, x_val, y_val):
        return None

    def predict(self, x):
        return np.zeros((len(x), 1, x.shape[2]))


def make_model(lookback, horizon, channels, seed):
    return Short()
'''


class World(Runner):
    def written(self, code=agentjob.EXAMPLE_MODEL, pinned=None, **more):
        body = _study.body()
        body["models"].append({"name": "Written", "role": "baseline", "tuning": {"budget_runs": 0}, **more,
                               "origin": {"kind": "agent", "file": FILE, "sha256": pinned or sha256_text(code),
                                          "written_by": "agent:programmer"}})
        directory = self.study(body)
        path = directory / FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(code.encode("utf-8"))
        return directory

    def run_grid(self, directory=None, runner=agentrun.in_process, **more):
        return super().run_grid(directory, runner=runner, **more)

    def runs(self, model="Written"):
        return [dict(row, config=json.loads(row["config_json"])) for row in self.db.query(
            "SELECT r.* FROM run r JOIN model m ON m.id = r.model_id WHERE m.name = ? ORDER BY r.created_at, r.id",
            (model,))]

    def values(self, model, cell, metric="mse"):
        found = []
        for row in self.db.query(
                "SELECT me.value, r.config_json FROM metric me JOIN run r ON r.id = me.run_id JOIN model m "
                "ON m.id = r.model_id WHERE m.name = ? AND me.name = ? AND r.status = 'completed'", (model, metric)):
            config = json.loads(row["config_json"])
            if f"{config['dataset']}-{config['lookback']}-{config['horizon']}" == cell:
                found.append(row["value"])
        return sorted(found)


class ItRuns(World):
    def test_every_planned_run_of_the_agent_model_is_made_and_scored(self):
        self.written()
        found = self.run_grid()
        self.assertEqual((found["completed"], found["failed"]), (14, 0))
        runs = self.runs()
        self.assertEqual(len(runs), 4)
        self.assertEqual({run["status"] for run in runs}, {"completed"})
        self.assertEqual(sorted(run["plan_key"] for run in runs),
                         sorted(run.key for run in design.runs(self.body) if run.model == "Written"))
        self.assertEqual(self.count("metric", "run_id IN (SELECT id FROM run WHERE model_id IN "
                                              "(SELECT id FROM model WHERE name = 'Written'))"), 8)

    def test_a_model_that_repeats_the_last_value_scores_what_the_reference_scores(self):
        self.written()
        self.run_grid()
        for cell in ("synth-24-12", "synth-24-6"):
            for metric in ("mse", "mae"):
                reference = self.values("Repeat", cell, metric)
                self.assertEqual(len(reference), 1)
                self.assertEqual(self.values("Written", cell, metric), reference * 2, (cell, metric))

    def test_a_run_says_whose_code_it_ran_and_how(self):
        directory = self.written()
        self.run_grid()
        for run in self.runs():
            self.assertEqual(run["config"]["code_sha256"], sha256_text(agentjob.EXAMPLE_MODEL))
            self.assertEqual(run["config"]["origin"], "agent")
            self.assertEqual(run["config"]["configuration"], {})
            self.assertEqual(run["executor"], "local-job")
        self.assertTrue((directory / FILE).is_file())

    def test_what_the_training_said_is_kept_in_the_run_manifest(self):
        self.written()
        self.run_grid()
        run = self.runs()[0]
        manifest = json.loads((self.home / "runs" / run["id"] / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["training"], {"epochs": 0})

    def test_the_job_was_given_the_file_and_the_entry_and_nothing_else(self):
        self.written()
        self.run_grid()
        jobs = sorted((self.home / "jobs" / "study" / self.body["id"]).iterdir())
        self.assertEqual(len(jobs), 4)
        # files only: importing the model may leave Python's own cache folder beside it
        self.assertEqual(sorted(path.name for path in (jobs[0] / "code").iterdir() if path.is_file()),
                         ["model.py", "run_job.py"])
        self.assertEqual((jobs[0] / "code" / "model.py").read_text(encoding="utf-8"), agentjob.EXAMPLE_MODEL)

    def test_a_second_call_makes_nothing(self):
        self.written()
        self.run_grid()
        again = self.run_grid()
        self.assertEqual(again["made"], [])
        self.assertEqual(len(self.runs()), 4)

    def test_the_models_of_the_tree_run_as_before(self):
        self.written()
        self.run_grid()
        self.assertEqual(self.count("run", "status = 'completed' AND executor = 'local-cpu'"), 10)


class Refused(World):
    def refused(self, **more):
        with self.assertRaises(gridrun.GridError) as caught:
            self.run_grid(**more)
        self.assertEqual(self.count("run"), 0)
        return str(caught.exception)

    def test_a_file_that_is_not_the_one_pinned(self):
        self.written(pinned="b" * 64)
        self.assertIn("models.Written: models/written.py is not the file the protocol pins", self.refused())

    def test_a_file_that_is_not_there(self):
        directory = self.written()
        (directory / FILE).unlink()
        self.assertIn("models.Written: models/written.py is not in the study's folder", self.refused())

    def test_no_runner_for_the_job(self):
        self.written()
        said = self.refused(runner=None)
        self.assertIn("Written", said)
        self.assertIn("no runner", said)

    def test_a_study_without_an_agent_model_needs_no_runner(self):
        self.study()
        found = super().run_grid(runner=None)
        self.assertEqual((found["completed"], found["failed"]), (10, 0))


class ItFails(World):
    def test_a_model_that_breaks_is_a_failed_run_that_says_where_and_the_others_go_on(self):
        self.written(code=BREAKS)
        found = self.run_grid()
        self.assertEqual((found["completed"], found["failed"]), (10, 4))
        failed = [made for made in found["made"] if made["model"] == "Written"]
        self.assertTrue(all(made["status"] == "failed" for made in failed))
        self.assertIn("the model broke", failed[0]["error"])
        self.assertIn("model.py", failed[0]["error"])
        self.assertEqual({run["status"] for run in self.runs()}, {"failed"})

    def test_predictions_of_another_shape_are_a_failed_run(self):
        self.written(code=WRONG_SHAPE)
        found = self.run_grid()
        self.assertEqual(found["failed"], 4)
        self.assertIn("returned shape", next(m for m in found["made"] if m["model"] == "Written")["error"])

    def test_a_runner_that_says_it_ran_and_left_no_predictions_is_a_failed_run(self):
        self.written()
        found = self.run_grid(runner=lambda code, data, out: True)
        self.assertEqual(found["failed"], 4)
        self.assertIn("no predictions", next(m for m in found["made"] if m["model"] == "Written")["error"])


class TheCommand(World):
    def test_study_run_gives_the_job_to_the_container_runner(self):
        directory = self.written()
        asked = []

        def runner(**settings):
            asked.append(settings)
            return agentrun.in_process

        with mock.patch.object(agentrun, "docker_runner", runner), \
                mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(self.home)}):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            out = CliRunner().invoke(main, ["study", "run", str(directory)])
        self.assertEqual(out.exit_code, 0, out.output)
        self.assertEqual(len(asked), 1)
        self.assertIn("completed 14", out.output)
        db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(db.close)
        self.assertEqual(db.one("SELECT COUNT(*) AS n FROM run WHERE executor = 'local-docker' "
                                "AND status = 'completed'")["n"], 4)
