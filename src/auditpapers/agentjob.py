"""The part of an agent-written experiment that runs inside the disposable container.

    python run_job.py            (a three-line file that calls main() here)

The job is given three folders: the code (the agent's model file), the data (the series
and the job description) and an empty output folder. It prepares the data with the
project's tested code, hands the model its training and validation windows, asks it for
predictions on the test inputs, and writes them. Nothing else.

What the agent's code is given, and what it is not. This is the interface an experiment's
model has to satisfy (ADR-028), the usual one for a benchmark harness: the harness owns
the data and the evaluation, the contribution is a model.

    def make_model(lookback, horizon, channels, seed):
        return <an object with fit and predict>

    model.fit(x_train, y_train, x_val, y_val)     # arrays [n, lookback|horizon, channels]
        -> None, or a small dict about the training (epochs, best validation loss)
    model.predict(x)                              # [n, lookback, channels]
        -> array [n, horizon, channels]

The model never receives the test targets, the unscaled series, the split or a file
path: it cannot evaluate itself, and it cannot prepare the data differently. The
predictions are checked for shape and for finite values here; they are turned into a
table, hashed and scored outside the container, by the code that holds the true values.

This module imports nothing that reads the network or the database.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import traceback
from pathlib import Path

import numpy as np

from .data.windows import Split, prepare

MODEL_FILE = "model.py"
JOB_FILE, VALUES_FILE = "job.json", "values.npy"
INFO_FILE, ERROR_FILE = "info.json", "error.json"
ENTRY = "from auditpapers.agentjob import main\n\nraise SystemExit(main())\n"

# The smallest model that satisfies the interface: it repeats the last value it saw.
# Used to try the job's path end to end without an agent, and as an example of the shape.
EXAMPLE_MODEL = '''"""Repeat the last observed value over the whole horizon."""

import numpy as np


class Repeat:
    def __init__(self, horizon):
        self.horizon = horizon

    def fit(self, x_train, y_train, x_val, y_val):
        return {"epochs": 0}

    def predict(self, x):
        return np.repeat(x[:, -1:, :], self.horizon, axis=1)


def make_model(lookback, horizon, channels, seed):
    return Repeat(horizon)
'''


class JobError(RuntimeError):
    """The model did not satisfy the interface. The text is for the programmer."""


def prediction_file(seed: int) -> str:
    return f"pred-seed{int(seed)}.npy"


def _load_model_module(code_dir: Path):
    path = code_dir / MODEL_FILE
    if not path.is_file():
        raise JobError(f"the experiment has no {MODEL_FILE}")
    spec = importlib.util.spec_from_file_location("agent_model", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(code_dir))          # so that the model may import its own helpers
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(code_dir))
    if not callable(getattr(module, "make_model", None)):
        raise JobError(f"{MODEL_FILE} does not define make_model(lookback, horizon, channels, "
                       f"seed)")
    return module


def _plain(value):
    """Training information as plain JSON, or a refusal to carry it."""
    try:
        return json.loads(json.dumps(value))
    except (TypeError, ValueError) as error:
        raise JobError("fit() may return None or a dict of plain numbers and texts") from error


def run(code_dir: Path, data_dir: Path, out_dir: Path) -> dict:
    """Fit and predict once per seed. Returns what was written to the information file."""
    code_dir, data_dir, out_dir = Path(code_dir), Path(data_dir), Path(out_dir)
    job = json.loads((data_dir / JOB_FILE).read_text(encoding="utf-8"))
    values = np.load(data_dir / VALUES_FILE, allow_pickle=False)
    lookback, horizon = int(job["lookback"]), int(job["horizon"])
    prepared = prepare(values, Split.from_dict(job["split"]), lookback, horizon)
    train, val, test = (prepared.origins(name) for name in ("train", "val", "test"))
    if not len(train) or not len(test):
        raise JobError("the split leaves no training window or no test window")
    x_train, y_train = prepared.inputs(train), prepared.targets(train)
    x_val, y_val = prepared.inputs(val), prepared.targets(val)
    x_test = prepared.inputs(test)
    expected = (len(test), horizon, values.shape[1])
    module = _load_model_module(code_dir)
    info = {"windows": {"train": len(train), "val": len(val), "test": len(test)}, "seeds": {}}
    for seed in job["seeds"]:
        model = module.make_model(lookback=lookback, horizon=horizon, channels=values.shape[1],
                                  seed=int(seed))
        # Copies: a model that changes its inputs in place cannot change the next seed's.
        training = model.fit(x_train.copy(), y_train.copy(), x_val.copy(), y_val.copy())
        predicted = np.asarray(model.predict(x_test.copy()), dtype=np.float64)
        if predicted.shape != expected:
            raise JobError(f"predict() returned shape {predicted.shape}; the test windows "
                           f"need {expected}")
        if not np.isfinite(predicted).all():
            raise JobError("predict() returned values that are not finite numbers")
        np.save(out_dir / prediction_file(seed), predicted, allow_pickle=False)
        info["seeds"][str(int(seed))] = {"training": _plain(training)}
    (out_dir / INFO_FILE).write_text(json.dumps(info, indent=2, sort_keys=True) + "\n",
                                     encoding="utf-8")
    return info


def main(code_dir: str = "/work/code", data_dir: str = "/work/data",
         out_dir: str = "/work/out") -> int:
    """The container's entry point. 0 when every seed was predicted, 1 otherwise."""
    try:
        run(Path(code_dir), Path(data_dir), Path(out_dir))
    except Exception as error:  # noqa: BLE001 - whatever the model does, the job says why
        last = traceback.extract_tb(error.__traceback__)[-1]
        where = f"{Path(last.filename).name}:{last.lineno}"
        Path(out_dir, ERROR_FILE).write_text(json.dumps({
            "error": type(error).__name__, "message": str(error)[:500], "where": where,
            "interface": isinstance(error, JobError)}) + "\n", encoding="utf-8")
        return 1
    return 0
