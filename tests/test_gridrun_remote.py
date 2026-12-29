"""The runs of a study that are trained elsewhere: packaged and listed by the runner, never sent;
a return is recorded under the key of its planned run (ADR-054)."""
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import _study
import numpy as np
import yaml
from _training_world import github
from _util import ROOT, memory_db
from click.testing import CliRunner

from auditpapers import design, grid, gridrun, hypotheses, pilot, protocol, third_party
from auditpapers.cli import main
from auditpapers.data.ett import load_ett
from auditpapers.data.fetch import locate
from auditpapers.data.windows import Split, prepare
from auditpapers.executors import kaggle
from auditpapers.hashing import sha256_file
from auditpapers.jobs import train_patchtst
from auditpapers.models.naive import repeat_last

_CODE_STATE = None


class RemoteStudy(unittest.TestCase):
    def setUp(self):
        global _CODE_STATE
        if _CODE_STATE is None:
            _CODE_STATE = pilot.code_state(ROOT)
        for module in (gridrun, gridrun.deeprun):
            patch = mock.patch.object(module, "code_state", lambda repo_root=None: dict(_CODE_STATE))
            patch.start()
            self.addCleanup(patch.stop)
        self._tmp = tempfile.TemporaryDirectory(prefix="auditpapers-test-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.home = self.root / "home"
        self.db = memory_db()

    def study(self, **more):
        self.directory = _study.remote(self.root, self.home, **more)
        self.body = protocol.load(self.directory, "study_protocol").body
        return self.directory

    def run_grid(self, **more):
        return gridrun.run(self.db, self.home, self.directory, repo_root=ROOT, download=github, **more)

    def state(self):
        return grid.state(self.db, self.body)

    def job(self, key):
        path = self.home / "remote" / "study" / "remote-study" / "packages" / key / "data" / "job.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def returned(self, key, *, best_val_loss=0.5, name=None):
        """What the job of this package leaves when run by hand: its outputs and the report of its bootstrap."""
        staged = self.home / "remote" / "study" / "remote-study" / kaggle.slug(key)
        manifest = json.loads((staged / kaggle.MANIFEST).read_text(encoding="utf-8"))
        data = yaml.safe_load((self.directory / "dataset_manifest.yaml").read_text(encoding="utf-8"))
        _, values = load_ett(locate(self.home, data))
        ready = prepare(values, Split.from_dict({part: data["split"][part] for part in ("train", "val", "test")}),
                        24, 8)
        inputs = ready.inputs(ready.origins("test"))
        out = self.root / (name or f"out-{key}")
        out.mkdir()
        np.save(out / "predictions.npy", repeat_last(inputs, 8).astype(np.float32), allow_pickle=False)
        (out / "train_log.json").write_text(json.dumps({
            "test_inputs_sha256": train_patchtst.array_sha256(inputs), "best_epoch": 2,
            "best_val_loss": best_val_loss, "seconds": 1.0, "parameters": 10,
            "epochs": [{"epoch": 1}, {"epoch": 2}]}), encoding="utf-8")
        (out / "environment.json").write_text(json.dumps({"torch": "x"}), encoding="utf-8")
        (out / kaggle.RETURN_FILE).write_text(json.dumps({
            "staged_sha256": kaggle.staged_sha256(manifest["files"]), "exit_code": 0,
            "outputs": {path.name: sha256_file(path) for path in sorted(out.iterdir())}}), encoding="utf-8")
        return out

    def record(self, key, returned):
        return gridrun.record(self.db, self.home, self.directory, plan_key=key, returned=returned, repo_root=ROOT)

    def keys(self, kind="final"):
        runs = design.runs(self.body) if kind == "final" else design.tuning(self.body)
        return [run.key for run in runs if run.model == "PatchTST"]


class Packaged(RemoteStudy):
    def test_a_run_trained_elsewhere_is_packaged_and_listed_and_nothing_is_recorded_for_it(self):
        self.study()
        found = self.run_grid()
        self.assertEqual((found["completed"], found["remote"]), (1, 0))
        self.assertEqual([item["key"] for item in found["packaged"]], self.keys())
        for item, seed in zip(found["packaged"], (1, 2), strict=True):
            self.assertEqual((item["new"], item["model"], item["cell"], item["seed"], item["executor"], item["kind"]),
                             (True, "PatchTST", "Series-24-8", seed, "manual", "final"))
            with zipfile.ZipFile(item["archive"]) as packed:
                self.assertIn("README.txt", packed.namelist())
            job = self.job(item["key"])
            self.assertEqual((job["seed"], job["lookback"], job["horizon"], job["cell"]["dataset"]),
                             (seed, 24, 8, "Series"))
            self.assertEqual(job["plan"], {"study": "remote-study", "key": item["key"], "kind": "final",
                                           "tuning_point": None, "selection": None,
                                           "protocol_sha256": protocol.load(self.directory, "study_protocol").sha256})
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM run")["n"], 1)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM model WHERE name = 'PatchTST'")["n"], 0)
        self.assertEqual(self.state().counts, {"final": {"completed": 1, "missing": 2}})

    def test_a_package_is_written_once(self):
        self.study()
        first = self.run_grid()["packaged"]
        kept = [(Path(item["archive"]).stat().st_mtime_ns, sha256_file(item["archive"])) for item in first]
        again = self.run_grid()["packaged"]
        self.assertEqual([(item["key"], item["new"]) for item in again], [(key, False) for key in self.keys()])
        self.assertEqual([(Path(item["archive"]).stat().st_mtime_ns, sha256_file(item["archive"])) for item in again],
                         kept)

    def test_the_values_are_those_of_the_pinned_manifest_with_the_study_s_own_in_their_place(self):
        self.study(configuration={"d_model": 4, "learning_rate": 0.01, "train_epochs": 2})
        job = self.job(self.run_grid()["packaged"][0]["key"])
        self.assertEqual((job["model"]["d_model"], job["model"]["n_heads"], job["model"]["pred_len"]), (4, 2, 8))
        self.assertEqual(job["training"], {"epochs": 2, "batch_size": 16, "learning_rate": 0.01, "patience": 3})


class StagedUnderAnotherVersion(RemoteStudy):
    """A return is dated by the version of the protocol its package was staged under, not by the one
    signed when it is recorded (study-run-P2): a package is staged once and reused by key."""

    def amended(self):
        body = yaml.safe_load((self.directory / "protocol.yaml").read_text(encoding="utf-8"))
        body["hypotheses"][0]["test"]["direction"] = "second_better"
        (self.directory / "protocol.yaml").write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
        protocol.sign(self.directory, "human:owner", "study_protocol")
        self.body = protocol.load(self.directory, "study_protocol").body

    def test_a_return_staged_under_v1_and_recorded_under_v2_is_read_as_a_run_of_v1(self):
        self.study()
        first = protocol.load(self.directory, "study_protocol").sha256
        self.run_grid(limit=0)                                     # the packages are staged under v1
        returned = {key: self.returned(key) for key in self.keys()}
        self.amended()                                             # H1 turned round after the returns were read
        again = self.run_grid()
        self.assertEqual([item["new"] for item in again["packaged"]], [False, False])
        for key, out in returned.items():
            self.assertEqual(self.record(key, out)["status"], "completed")
        hypotheses.run(self.db, self.home, self.directory)
        row = self.db.one("SELECT kind, deviation FROM analysis WHERE test = ?", (hypotheses.TEST,))
        self.assertEqual(row["kind"], "exploratory")
        self.assertIn(f"2 of the runs read were made under another version of the protocol (sha256 {first[:12]}...)",
                      row["deviation"])

    def test_a_return_staged_and_recorded_under_the_version_signed_now_is_not(self):
        self.study()
        self.run_grid()
        for key in self.keys():
            self.assertEqual(self.record(key, self.returned(key))["status"], "completed")
        hypotheses.run(self.db, self.home, self.directory)
        row = self.db.one("SELECT kind, deviation FROM analysis WHERE test = ?", (hypotheses.TEST,))
        self.assertEqual((row["kind"], row["deviation"]), ("confirmatory", None))


class NotPackaged(RemoteStudy):
    def refused(self, said):
        with self.assertRaisesRegex(gridrun.GridError, said):
            self.run_grid()
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM audit_log")["n"], 0)
        self.assertFalse((self.home / "remote").exists())

    def test_without_a_signature(self):
        self.study(sign=False)
        self.refused("not signed")

    def test_a_value_the_pinned_configuration_does_not_have(self):
        self.study(configuration={"weight_decay": 0.1, "seq_len": 48})
        self.refused("models.PatchTST: configuration has weight_decay, which is not a value of the pinned "
                     "configuration that can be replaced.*configuration has seq_len")

    def test_another_look_back_than_the_pinned_one(self):
        self.study(lookback=12)
        self.refused("models.PatchTST: the pinned configuration is for a look-back of 24, the study has 12")

    def test_a_model_this_code_cannot_package(self):
        self.study()
        body = yaml.safe_load((self.directory / "protocol.yaml").read_text(encoding="utf-8"))
        body["models"][0]["name"] = "Informer"
        body["hypotheses"][0]["test"]["comparison"] = ["Informer", "Repeat"]
        (self.directory / "protocol.yaml").write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
        protocol.sign(self.directory, "human:owner", "study_protocol")
        self.refused("models.Informer: 'Informer' is not a model this code packages")

    def test_pinned_code_whose_files_differ_from_the_lock(self):
        """Final review R-0084: a file of the pinned code that no longer matched its lock ended `study run` in a
        traceback instead of the sentence that the run cannot be packaged."""
        self.study()
        lock = self.root / "third_party" / "somemodel" / third_party.LOCK
        lock.write_text(json.dumps({"name": "somemodel", "commit": "b" * 40, "archive_sha256": "0" * 64,
                                    "files": {"LICENSE": "0" * 64, "pkg/models/PatchTST.py": "0" * 64}}),
                        encoding="utf-8")
        with self.assertRaisesRegex(gridrun.GridError, "cannot be packaged: files of somemodel differ from the "
                                                       "pinned ones: LICENSE, pkg/models/PatchTST.py"):
            self.run_grid()


class AReturn(RemoteStudy):
    def test_a_return_is_recorded_under_its_key_in_the_experiment_of_the_grid(self):
        self.study()
        self.run_grid()
        key = self.keys()[0]
        found = self.record(key, self.returned(key))
        self.assertEqual((found["status"], found["already"]), ("completed", False))
        row = self.db.one("SELECT run.plan_key AS plan_key, run.executor AS executor, run.seed AS seed, "
                          "experiment.name AS experiment, model.name AS model FROM run "
                          "JOIN experiment ON experiment.id = run.experiment_id "
                          "JOIN model ON model.id = run.model_id WHERE run.id = ?", (found["run_id"],))
        self.assertEqual(dict(row), {"plan_key": key, "executor": "manual", "seed": 1, "experiment": "grid",
                                     "model": "PatchTST"})
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM experiment")["n"], 1)
        self.assertEqual(self.state().counts, {"final": {"completed": 2, "missing": 1}})
        self.assertEqual(set(found["metrics"]), {"mse", "mae"})
        self.assertTrue(self.record(key, self.returned(key, name="again"))["already"])
        after = self.run_grid()
        self.assertEqual([item["key"] for item in after["packaged"]], self.keys()[1:])

    def test_a_return_is_given_the_metrics_the_study_names(self):
        """Sweep S-009: the runs made here get the study's metrics; a run trained elsewhere got MSE and MAE."""
        self.study()
        self.run_grid()
        key = self.keys()[0]
        with mock.patch.object(gridrun.deeprun, "record", wraps=gridrun.deeprun.record) as recorded:
            self.record(key, self.returned(key))
        self.assertEqual(recorded.call_args.kwargs["metric_names"], tuple(self.body["metrics"]))

    def test_what_cannot_be_recorded(self):
        self.study()
        self.run_grid()
        key, other = self.keys()
        out = self.returned(key)
        local = next(run.key for run in design.runs(self.body) if run.model == "Repeat")
        for plan_key, said in (("run-not-of-this-plan", "is not a planned run of this study"),
                               (local, "is made on this machine"),
                               (other, "belongs to another package")):
            with self.subTest(said=said), self.assertRaisesRegex(gridrun.GridError, said):
                self.record(plan_key, out)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM run WHERE plan_key IS NOT NULL")["n"], 1)

    def package(self, key):
        return self.home / "remote" / "study" / "remote-study" / "packages" / key

    def test_a_package_changed_after_it_was_staged_is_not_recorded(self):
        # executors-G5: the run would record the job file and the code hash of this folder, not what was sent.
        self.study()
        self.run_grid()
        key = self.keys()[0]
        out = self.returned(key)
        job = self.job(key)
        job["seed"] = 1234
        (self.package(key) / "data" / "job.json").write_text(json.dumps(job), encoding="utf-8")
        (self.package(key) / "code" / "extra.py").write_text("x = 1\n", encoding="utf-8")
        with self.assertRaisesRegex(gridrun.GridError, "the package of .* is not what was staged and sent: "
                                                       "code/extra.py, data/job.json"):
            self.record(key, out)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM run WHERE plan_key = ?", (key,))["n"], 0)

    def test_a_package_whose_folder_is_gone_is_not_recorded(self):
        self.study()
        self.run_grid()
        key = self.keys()[0]
        out = self.returned(key)
        (self.package(key) / "data" / "job.json").unlink()
        with self.assertRaisesRegex(gridrun.GridError, "is not what was staged and sent: data/job.json"):
            self.record(key, out)

    def test_an_untouched_package_is_recorded_with_the_hash_that_was_staged(self):
        self.study()
        self.run_grid()
        key = self.keys()[0]
        found = self.record(key, self.returned(key))
        staged = json.loads((self.home / "remote" / "study" / "remote-study" / kaggle.slug(key) / kaggle.MANIFEST)
                            .read_text(encoding="utf-8"))
        self.assertEqual(self.db.one("SELECT code_tree_sha256 FROM run WHERE id = ?",
                                     (found["run_id"],))["code_tree_sha256"], staged["code_sha256"])

    def test_a_return_for_a_run_that_was_never_packaged(self):
        self.study()
        with self.assertRaisesRegex(gridrun.GridError, "no package was written here"):
            self.record(self.keys()[0], self.root)


class RemoteTuning(RemoteStudy):
    def test_the_final_runs_are_packaged_with_the_point_chosen_from_the_returned_logs(self):
        self.study(tuned=True)
        first = self.run_grid()
        tuning = self.keys("tuning")
        self.assertEqual(([item["key"] for item in first["packaged"]], first["waiting"]), (tuning, 2))
        self.assertEqual([self.job(key)["training"]["learning_rate"] for key in tuning], [0.001, 0.01])
        self.assertEqual(self.job(tuning[1])["plan"]["tuning_point"], {"learning_rate": 0.01})
        self.record(tuning[0], self.returned(tuning[0], best_val_loss=0.5))
        self.assertEqual(self.run_grid()["waiting"], 2)
        self.record(tuning[1], self.returned(tuning[1], best_val_loss=0.3))
        second = self.run_grid()
        self.assertEqual(([item["key"] for item in second["packaged"]], second["waiting"]), (self.keys(), 0))
        chosen = self.db.one("SELECT id, design_json, result_json FROM analysis WHERE test = 'tuning_selection'")
        self.assertEqual(json.loads(chosen["result_json"])["chosen"]["key"], tuning[1])
        self.assertEqual([item["best_val_loss"] for item in json.loads(chosen["design_json"])["candidates"]],
                         [0.5, 0.3])
        for key in self.keys():
            job = self.job(key)
            self.assertEqual(job["training"]["learning_rate"], 0.01)
            self.assertEqual((job["plan"]["tuning_point"], job["plan"]["selection"]),
                             ({"learning_rate": 0.01}, chosen["id"]))


class Commands(RemoteStudy):
    def call(self, *args):
        env = {"AUDITPAPERS_HOME": str(self.home)}
        with mock.patch.dict(os.environ, env), mock.patch.object(gridrun.third_party, "_http_download", github):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            return CliRunner().invoke(main, ["study", *args])

    def test_run_lists_the_packages_and_record_takes_a_return(self):
        self.study()
        out = self.call("run", str(self.directory))
        self.assertEqual(out.exit_code, 0, out.output)
        key = self.keys()[0]
        self.assertIn(f"package  {key}  final  Series-24-8  PatchTST  seed 1  manual", out.output)
        self.assertIn("2 package(s) to run by hand; nothing was sent", out.output)
        back = self.call("record", str(self.directory), "--plan-key", key, "--returned", str(self.returned(key)))
        self.assertEqual(back.exit_code, 0, back.output)
        self.assertIn("completed", back.output)
        self.assertIn(f"answers the planned run {key}", back.output)
        self.assertIn("no claim was written", back.output)
        status = self.call("status", str(self.directory))
        self.assertIn("final: 3 planned  completed 2  missing 1", status.output)

    def test_record_runs_only_in_a_scratch_home(self):
        self.study()
        with mock.patch.dict(os.environ):
            os.environ.pop("AUDITPAPERS_HOME", None)
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            # A guard that regressed would fall back to ./var: run in an empty folder of this test.
            here, cwd = os.getcwd(), self.root / "cwd"
            cwd.mkdir(exist_ok=True)
            os.chdir(cwd)
            try:
                out = CliRunner().invoke(main, ["study", "record", str(self.directory), "--plan-key", "run-x",
                                                "--returned", str(self.root)])
            finally:
                os.chdir(here)
        self.assertFalse((cwd / "var").exists())
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn("set AUDITPAPERS_HOME to a scratch home", out.output)


if __name__ == "__main__":
    unittest.main()
