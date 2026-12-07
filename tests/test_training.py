"""The training job: what is sent, what the remote script cuts, how the return is checked."""

import json
import subprocess
import sys
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from _util import ROOT, temp_home

from auditpapers import training
from auditpapers.data.ett import ETT_COLUMNS, load_ett
from auditpapers.data.fetch import store_bronze
from auditpapers.data.windows import Split, prepare
from auditpapers.executors.base import ExecutorError
from auditpapers.jobs import train_patchtst
from auditpapers.models.naive import repeat_last

COMMIT = "b" * 40
ROWS, LOOKBACK, HORIZON = 400, 24, 8
SPLIT = {"train": [0, 240], "val": [240, 320], "test": [320, 400]}
REFERENCE = {"seq_len": LOOKBACK, "e_layers": 1, "n_heads": 2, "d_model": 8, "d_ff": 16, "dropout": 0.1,
             "fc_dropout": 0.1, "head_dropout": 0, "patch_len": 8, "stride": 4, "train_epochs": 5,
             "batch_size": 16, "learning_rate": 0.001, "random_seed": 7, "enc_in": 7, "individual": 0,
             "padding_patch": "end", "revin": 1, "affine": 0, "subtract_last": 0, "decomposition": 0,
             "kernel_size": 25, "patience": 3}
CODE = {"name": "somemodel", "purpose": "a baseline",
        "origin": {"repository": "https://github.com/someone/somemodel", "commit": COMMIT},
        "license": {"spdx": "MIT", "file": "LICENSE"},
        "used_files": ["LICENSE", "pkg/models/PatchTST.py"], "import_root": "pkg",
        "reference_configuration": REFERENCE}
FILES = {"LICENSE": "MIT License\n", "pkg/models/PatchTST.py": "class Model: pass\n",
         "pkg/unused.py": "print('not shipped')\n"}


def github(url, target):
    with zipfile.ZipFile(target, "w") as packed:
        for name, text in FILES.items():
            packed.writestr(f"somemodel-{COMMIT}/{name}", text)


class Job(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.home = self.root / "var"
        self.code_manifest = self.root / "third_party" / "somemodel" / "manifest.yaml"
        self.code_manifest.parent.mkdir(parents=True)
        self.code_manifest.write_text(yaml.safe_dump(CODE), encoding="utf-8")
        series = np.random.default_rng(0).normal(size=(ROWS, len(ETT_COLUMNS))).cumsum(axis=0)
        frame = pd.DataFrame(series, columns=ETT_COLUMNS)
        frame.insert(0, "date", pd.date_range("2020-01-01", periods=ROWS, freq="h"))
        source = self.root / "Series.csv"
        frame.to_csv(source, index=False)
        stored, digest = store_bronze(self.home, source)
        self.dataset_manifest = self.root / "dataset_manifest.yaml"
        self.dataset_manifest.write_text(yaml.safe_dump({
            "name": "Series", "origin": {"url": "https://example.org/files/Series.csv"}, "sha256": digest,
            "shape": {"rows": ROWS, "variables": len(ETT_COLUMNS)}, "split": SPLIT}), encoding="utf-8")
        self.package = self.root / "package"
        self.spec = training.patchtst_package(
            self.package, self.home, code_manifest=self.code_manifest, dataset_manifest=self.dataset_manifest,
            lookback=LOOKBACK, horizon=HORIZON, gpu=False, download=github)
        _, values = load_ett(stored)
        prepared = prepare(values, Split.from_dict(SPLIT), LOOKBACK, HORIZON)
        origins = prepared.origins("test")
        self.inputs, self.targets = prepared.inputs(origins), prepared.targets(origins)

    def returned(self, predictions=None, **log):
        out = self.root / "returned"
        out.mkdir(exist_ok=True)
        if predictions is None:
            predictions = repeat_last(self.inputs, HORIZON)
        np.save(out / "predictions.npy", predictions.astype(np.float32), allow_pickle=False)
        said = {"test_inputs_sha256": train_patchtst.array_sha256(self.inputs), "best_epoch": 2,
                "best_val_loss": 0.5, "seconds": 1.0, "parameters": 10,
                "epochs": [{"epoch": 1}, {"epoch": 2}, {"epoch": 3}], **log}
        (out / "train_log.json").write_text(json.dumps(said), encoding="utf-8")
        (out / "environment.json").write_text(json.dumps({"torch": "x"}), encoding="utf-8")
        return out

    def check(self, out):
        return training.patchtst_check(out, self.package, self.home, dataset_manifest=self.dataset_manifest)

    def test_the_package_holds_the_script_our_data_code_the_pinned_model_and_the_published_file(self):
        code = sorted(p.relative_to(self.package / "code").as_posix()
                      for p in (self.package / "code").rglob("*") if p.is_file())
        self.assertEqual(code, ["apdata/__init__.py", "apdata/ett.py", "apdata/windows.py",
                                "somemodel/LICENSE", "somemodel/ORIGIN.json", "somemodel/models/PatchTST.py",
                                "train_patchtst.py"])
        self.assertEqual(sorted(p.name for p in (self.package / "data").iterdir()), ["Series.csv", "job.json"])
        for name in ("windows.py", "ett.py"):
            self.assertEqual((self.package / "code" / "apdata" / name).read_bytes(),
                             (ROOT / "src" / "auditpapers" / "data" / name).read_bytes())
        self.assertEqual((self.spec.entrypoint, self.spec.expected_outputs, self.spec.gpu),
                         ("train_patchtst.py", ("predictions.npy", "train_log.json", "environment.json"), False))

    def test_the_job_file_fixes_the_cell_the_seed_the_model_and_the_training(self):
        job = json.loads((self.package / "data" / "job.json").read_text(encoding="utf-8"))
        self.assertEqual((job["lookback"], job["horizon"], job["seed"], job["split"]),
                         (LOOKBACK, HORIZON, 7, SPLIT))
        self.assertEqual(job["training"], {"epochs": 5, "batch_size": 16, "learning_rate": 0.001, "patience": 3})
        self.assertEqual((job["model"]["pred_len"], job["model"]["seq_len"], job["model"]["patch_len"]),
                         (HORIZON, LOOKBACK, 8))
        self.assertEqual(job["third_party"]["commit"], COMMIT)
        again = training.patchtst_package(
            self.root / "other", self.home, code_manifest=self.code_manifest, download=github,
            dataset_manifest=self.dataset_manifest, lookback=LOOKBACK, horizon=HORIZON, seed=3, epochs=2)
        other = json.loads((self.root / "other" / "data" / "job.json").read_text(encoding="utf-8"))
        self.assertEqual((other["seed"], other["training"]["epochs"], other["gpu"], again.gpu), (3, 2, True, True))

    def test_another_look_back_than_the_authors_configuration_is_refused(self):
        with self.assertRaisesRegex(ExecutorError, "look-back"):
            training.patchtst_package(
                self.root / "other", self.home, code_manifest=self.code_manifest, download=github,
                dataset_manifest=self.dataset_manifest, lookback=LOOKBACK + 1, horizon=HORIZON)

    def test_the_remote_script_stands_alone_and_cuts_the_windows_cut_here(self):
        text = (self.package / "code" / "train_patchtst.py").read_text(encoding="utf-8")
        self.assertNotIn("auditpapers", text.replace("audit.papers", ""))
        program = ("import json, sys\nfrom pathlib import Path\nsys.path.insert(0, sys.argv[1])\n"
                   "import train_patchtst as t\ncode, data = Path(sys.argv[1]), Path(sys.argv[2])\n"
                   "job = json.loads((data / 'job.json').read_text(encoding='utf-8'))\n"
                   "found = t.windows(job, data, code)\n"
                   "print(json.dumps({'sha': found['test_inputs_sha256'], 'keys': sorted(found),\n"
                   "                  'train': found['x_train'].shape, 'target': found['y_train'].shape}))\n")
        done = subprocess.run([sys.executable, "-c", program, str(self.package / "code"),
                               str(self.package / "data")], capture_output=True, text=True, check=False)
        self.assertEqual(done.returncode, 0, done.stderr)
        found = json.loads(done.stdout)
        self.assertEqual(found["sha"], train_patchtst.array_sha256(self.inputs))
        self.assertEqual(found["keys"], ["test_inputs_sha256", "x_test", "x_train", "x_val", "y_train", "y_val"])
        self.assertEqual((found["train"][1:], found["target"][1:]), ([LOOKBACK, 7], [HORIZON, 7]))

    def test_the_remote_script_refuses_a_file_that_is_not_the_published_one(self):
        job = json.loads((self.package / "data" / "job.json").read_text(encoding="utf-8"))
        self.addCleanup(lambda: [sys.modules.pop(name) for name in list(sys.modules)
                                 if name == "apdata" or name.startswith("apdata.")])
        self.addCleanup(lambda: sys.path.remove(str(self.package / "code")))
        with open(self.package / "data" / "Series.csv", "ab") as handle:
            handle.write(b"\n")
        with self.assertRaisesRegex(SystemExit, "not the one"):
            train_patchtst.windows(job, self.package / "data", self.package / "code")

    def test_the_rate_is_kept_for_three_epochs_then_falls_by_a_tenth_at_each(self):
        rates = [train_patchtst.learning_rate(1.0, done) for done in range(1, 6)]
        np.testing.assert_allclose(rates, [1.0, 1.0, 1.0, 0.9, 0.81])

    def test_metrics_are_computed_here_from_the_returned_predictions(self):
        found = self.check(self.returned())
        self.assertEqual(found["windows"], len(self.targets))
        self.assertAlmostEqual(found["mse"], found["repeat_mse"], places=5)
        self.assertEqual((found["epochs_asked"], found["epochs_run"], found["best_epoch"], found["seed"]),
                         (5, 3, 2, 7))
        self.assertGreater(found["mae"], 0.0)

    def test_a_job_that_trained_on_other_windows_is_refused(self):
        with self.assertRaisesRegex(ExecutorError, "not the ones cut here"):
            self.check(self.returned(test_inputs_sha256="0" * 64))

    def test_predictions_of_another_shape_or_not_numbers_are_refused(self):
        with self.assertRaisesRegex(ExecutorError, "shape"):
            self.check(self.returned(repeat_last(self.inputs, HORIZON)[:-1]))
        broken = repeat_last(self.inputs, HORIZON).copy()
        broken[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ExecutorError, "NaN"):
            self.check(self.returned(broken))

    def test_a_return_without_its_files_is_refused(self):
        out = self.returned()
        (out / "train_log.json").unlink()
        with self.assertRaisesRegex(ExecutorError, "cannot be read"):
            self.check(out)


class TheRealManifest(unittest.TestCase):
    def test_the_configuration_of_patchtst_names_every_field_the_job_needs(self):
        manifest = yaml.safe_load((ROOT / "third_party" / "patchtst" / "manifest.yaml").read_text(encoding="utf-8"))
        dataset = yaml.safe_load(
            (ROOT / "protocols" / "dlinear-etth1-h96" / "dataset_manifest.yaml").read_text(encoding="utf-8"))
        job = training.job_description(manifest, dataset, lookback=336, horizon=96, seed=2021, epochs=100, gpu=True)
        self.assertEqual((job["model"]["seq_len"], job["model"]["pred_len"], job["model"]["enc_in"]), (336, 96, 7))
        self.assertEqual(job["training"], {"epochs": 100, "batch_size": 128, "learning_rate": 0.0001,
                                           "patience": 100})
        self.assertEqual(job["split"], {"train": [0, 8640], "val": [8640, 11520], "test": [11520, 14400]})


if __name__ == "__main__":
    unittest.main()
