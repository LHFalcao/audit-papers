"""A small study on a generated dataset, written to a folder: what the grid runner is tested on."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from _training_world import CODE, SPLIT
from _training_world import ROWS as FILE_ROWS
from _util import ROOT

from auditpapers import protocol
from auditpapers.data.ett import ETT_COLUMNS
from auditpapers.data.fetch import store_bronze
from auditpapers.data.synthetic import make_series
from auditpapers.data.windows import proportional_split
from auditpapers.hashing import sha256_bytes

EXAMPLE = ROOT / "protocols" / "examples" / "study"
ROWS = 1000
TRAINING = {"learning_rate": 0.005, "batch_size": 32, "max_epochs": 2, "early_stopping_patience": 2,
            "drop_last_train": True}
REASON = "Kept at the configuration written here."


def manifest(rows: int = ROWS) -> dict:
    values = make_series(rows, len(ETT_COLUMNS), seed=0)
    split = proportional_split(rows)
    return {
        "name": "synth", "kind": "synthetic",
        "origin": {"url": f"auditpapers.data.synthetic.make_series(n_rows={rows}, seed=0)",
                   "publisher": "generated"},
        "sha256": sha256_bytes(np.ascontiguousarray(values).tobytes()), "license": "generated",
        "redistributable": True, "shape": {"rows": rows, "variables": len(ETT_COLUMNS)},
        "frequency": "hourly", "columns": list(ETT_COLUMNS),
        "split": {"scheme": "60/20/20 of the rows", **split.to_dict()},
    }


def body(*, tuned: bool = False, max_runs: int = 40) -> dict:
    """Two cells; DLinear, its ablation and a reference; two seeds: ten final runs.

    ``tuned`` gives the two trained models two tuning runs each, once for the study.
    """
    found = yaml.safe_load((EXAMPLE / "protocol.yaml").read_text(encoding="utf-8"))
    found["id"] = "small-study"
    found["datasets"] = [{"name": "synth", "manifest": "dataset_manifest.yaml"}]
    found["task"] = {"kind": "multivariate_forecasting", "lookbacks": [24], "horizons": [12, 6]}
    found["hypotheses"][0]["cells"] = {"horizons": [12, 6]}
    tuning = ({"budget_runs": 2, "per": "study", "selection": "validation",
               "space": {"learning_rate": [0.01, 0.001]}} if tuned else {"budget_runs": 0})
    found["models"] = [
        {"name": "DLinear", "role": "studied", "origin": {"kind": "own", "implementation": "numpy"},
         "configuration": {"moving_average_kernel": 5, **TRAINING}, "tuning": dict(tuning)},
        {"name": "Linear", "role": "ablation", "ablation_of": "DLinear", "removes": "the decomposition",
         "origin": {"kind": "own", "implementation": "numpy"}, "configuration": dict(TRAINING),
         "tuning": dict(tuning)},
        {"name": "Repeat", "role": "reference", "origin": {"kind": "own"}, "tuning": {"budget_runs": 0}},
    ]
    found["seeds"] = [1, 2]
    found["stopping_rule"]["max_runs"] = max_runs
    return found


def write(folder: str | Path, study: dict | None = None, data: dict | None = None) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "protocol.yaml").write_text(yaml.safe_dump(study or body(), sort_keys=False), encoding="utf-8")
    (folder / "dataset_manifest.yaml").write_text(yaml.safe_dump(data or manifest(), sort_keys=False),
                                                  encoding="utf-8")
    return folder


def remote(root: str | Path, home: str | Path, *, tuned: bool = False, configuration: dict | None = None,
           lookback: int = 24, sign: bool = True) -> Path:
    """A signed study on a dataset file, with a model trained elsewhere (by hand) and a local reference.

    The file is in the bronze layer of ``home``; the third-party model is the pinned one
    of the training tests. Two final runs of PatchTST and one of Repeat; with ``tuned``,
    two tuning runs of PatchTST before them.
    """
    root = Path(root)
    code = root / "third_party" / "somemodel" / "manifest.yaml"
    code.parent.mkdir(parents=True, exist_ok=True)
    code.write_text(yaml.safe_dump(CODE), encoding="utf-8")
    series = np.random.default_rng(0).normal(size=(FILE_ROWS, len(ETT_COLUMNS))).cumsum(axis=0)
    frame = pd.DataFrame(series, columns=ETT_COLUMNS)
    frame.insert(0, "date", pd.date_range("2020-01-01", periods=FILE_ROWS, freq="h"))
    source = root / "Series.csv"
    frame.to_csv(source, index=False)
    _, digest = store_bronze(home, source)
    data = {"name": "Series", "kind": "real",
            "origin": {"url": "https://example.org/files/Series.csv", "publisher": "tests"},
            "sha256": digest, "license": "none", "redistributable": False,
            "shape": {"rows": FILE_ROWS, "variables": len(ETT_COLUMNS)}, "frequency": "hourly",
            "columns": list(ETT_COLUMNS), "time_column": "date",
            "split": {"scheme": "written for the tests", **SPLIT}}
    study = body()
    study["id"] = "remote-study"
    study["datasets"] = [{"name": "Series", "manifest": "dataset_manifest.yaml"}]
    study["task"] = {"kind": "multivariate_forecasting", "lookbacks": [lookback], "horizons": [8]}
    study["hypotheses"][0]["cells"] = {"horizons": [8]}
    study["hypotheses"][0]["test"]["comparison"] = ["PatchTST", "Repeat"]
    tuning = ({"budget_runs": 2, "per": "study", "selection": "validation",
               "space": {"learning_rate": [0.001, 0.01]}} if tuned else {"budget_runs": 0})
    patchtst = {"name": "PatchTST", "role": "studied", "executor": "manual",
                "origin": {"kind": "third_party", "manifest": code.as_posix()}, "tuning": tuning}
    if configuration:
        patchtst["configuration"] = configuration
    study["models"] = [patchtst, {"name": "Repeat", "role": "reference", "origin": {"kind": "own"},
                                  "tuning": {"budget_runs": 0}}]
    folder = write(root / "study", study, data)
    if sign:
        protocol.sign(folder, "human:owner", "study_protocol")
    return folder
