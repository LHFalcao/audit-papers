"""A small study on a generated dataset, written to a folder: what the grid runner is tested on."""

from pathlib import Path

import numpy as np
import yaml
from _util import ROOT

from auditpapers.data.ett import ETT_COLUMNS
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
