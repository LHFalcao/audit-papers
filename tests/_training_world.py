"""What the tests of a training job share: the package that is sent and a return for it."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from _util import temp_home

from auditpapers import training
from auditpapers.data.ett import ETT_COLUMNS, load_ett
from auditpapers.data.fetch import store_bronze
from auditpapers.data.windows import Split, prepare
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


class TrainingWorld:
    """A dataset file, a pinned third-party model and a training package, in a temporary home."""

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
