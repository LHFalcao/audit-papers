"""A model written by an agent, run in the grid of a study (ADR-058).

The file is run through the harness of ADR-028, one planned run at a time, and recorded like any
local model. Here the harness runs in-process; in real use it is the disposable container. The
model of these tests repeats the last value it saw: it must score exactly what the study's own
reference scores, which shows that the harness and the grid cut the same windows.
"""
import json
import os
import unittest
from unittest import mock

import _study
import numpy as np
from click.testing import CliRunner
from test_gridrun import Runner
from test_harness_stream import FILE as READS_THE_DATA_FOLDER
from test_harness_stream import OVERLAP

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
        found = self.run_grid(runner=lambda code, data, out, talk: True)
        self.assertEqual(found["failed"], 4)
        self.assertIn("no predictions", next(m for m in found["made"] if m["model"] == "Written")["error"])


class ItCannotReadTheAnswers(World):
    """study-run-P9: a file of the study reads no test target through the batch or the data folder."""

    def test_a_model_that_copies_later_windows_of_the_batch_scores_what_the_reference_scores(self):
        self.written(code=OVERLAP)
        found = self.run_grid()
        self.assertEqual((found["completed"], found["failed"]), (14, 0))
        for cell in ("synth-24-12", "synth-24-6"):
            self.assertEqual(self.values("Written", cell), self.values("Repeat", cell) * 2, cell)

    def test_a_model_that_reads_the_data_folder_finds_no_test_row_and_fails(self):
        # `study check`, `study sign` and `study run` refuse such a file (the static check, first test below);
        # here the file is one the check let through, and the harness is what stands.
        directory = self.written(code=READS_THE_DATA_FOLDER)
        self.assertIn("a model reads and writes no file", " ".join(design.agent_file_problems(self.body, directory)))
        with self.assertRaisesRegex(gridrun.GridError, "the static check of code written by an agent"):
            self.run_grid()
        self.assertEqual(self.count("run"), 0)
        with mock.patch("auditpapers.design.check_code", return_value=[]):
            found = self.run_grid()
        self.assertEqual((found["completed"], found["failed"]), (10, 4))
        failed = [made for made in found["made"] if made["model"] == "Written"]
        self.assertTrue(all("KeyError" in made["error"] for made in failed), failed)

    def test_the_data_folder_holds_the_rows_before_the_test_only(self):
        self.written()
        self.run_grid()
        split = _study.manifest()["split"]
        for job in (self.home / "jobs" / "study" / self.body["id"]).iterdir():
            values = np.load(job / "data" / agentjob.VALUES_FILE, allow_pickle=False)
            self.assertEqual(len(values), split["val"][1])
            said = json.loads((job / "data" / agentjob.JOB_FILE).read_text(encoding="utf-8"))
            self.assertNotIn("test", said["split"])


@unittest.skipIf(os.name == "nt", "links and POSIX modes")
class ItTrustsNothingTheJobLeft(World):
    """security-G2 and M1 in the grid: the folder of a job is the owner's alone, and what a job left
    in its folder is neither read nor written through."""

    def test_the_folder_of_every_job_is_the_owner_s_alone(self):
        self.written()
        self.run_grid()
        jobs = list((self.home / "jobs" / "study" / self.body["id"]).iterdir())
        self.assertEqual(len(jobs), 4)
        for job in jobs:
            self.assertEqual(job.stat().st_mode & 0o077, 0, oct(job.stat().st_mode))

    def test_a_note_the_job_left_as_a_link_is_not_read(self):
        crafted = self.root / "crafted.json"
        crafted.write_text(json.dumps({"error": "Planted", "where": "container",
                                       "message": "read through a link"}), encoding="utf-8")

        def runner(code, data, out, talk):
            if not (code / agentjob.MODEL_FILE).exists():      # the probe: this runner can start a job
                return agentrun.in_process(code, data, out, talk)
            os.symlink(crafted, out / agentjob.ERROR_FILE)
            return False

        self.written()
        found = self.run_grid(runner=runner)
        # A job that failed without a word and without a note the host can read is not known to be the
        # model's failure: one attempt, and the other runs of the model wait for another call (study-run-P5).
        self.assertEqual((found["failed"], found["left"]), (1, 3))
        failed = [made for made in found["made"] if made["model"] == "Written"]
        self.assertEqual(len(failed), 1)
        for made in failed:
            self.assertEqual(made["status"], "failed")
            self.assertNotIn("read through a link", made["error"])
            self.assertNotIn("Planted", made["error"])
        self.assertNotIn("read through a link", found["runner"])
        self.assertEqual(json.loads(crafted.read_text(encoding="utf-8"))["error"], "Planted")

    def test_a_runner_that_leaves_such_a_link_for_the_probe_too_spends_no_attempt_and_reads_nothing(self):
        crafted = self.root / "crafted.json"
        crafted.write_text(json.dumps({"error": "Planted", "where": "model",
                                       "message": "read through a link"}), encoding="utf-8")

        def runner(code, data, out, talk):
            os.symlink(crafted, out / agentjob.ERROR_FILE)
            return False

        self.written()
        found = self.run_grid(runner=runner)
        self.assertEqual((found["failed"], found["left"]), (0, 4))
        self.assertEqual([made for made in found["made"] if made["model"] == "Written"], [])
        self.assertNotIn("read through a link", found["runner"])

    def test_a_link_the_job_left_where_the_host_writes_is_not_written_through(self):
        planted = agentjob.EXAMPLE_MODEL.replace(
            '        return {"epochs": 0}',
            "        import os\n"
            "        os.symlink('../made-by-the-host', 'error.json')\n"
            "        os._exit(1)")
        self.written(code=planted)
        # The static check refuses this file in a study; it is run here as one the check let through.
        with mock.patch("auditpapers.design.check_code", return_value=[]):
            found = self.run_grid(runner=agentrun.process_runner(timeout_s=120))
        self.assertEqual(list((self.home / "jobs").rglob("made-by-the-host")), [])
        self.assertEqual(found["failed"], 4)
        failed = [made for made in found["made"] if made["model"] == "Written"]
        self.assertTrue(all("exit code 1" in made["error"] for made in failed), failed)
        # The model ended its own process after the harness said it was loading it: the model's failure.
        self.assertEqual((len(failed), found["runner"]), (8, None))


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
