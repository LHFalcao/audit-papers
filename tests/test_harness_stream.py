"""Models that try to read the test targets through the job, and what they get (ADR-028, ADR-058).

Each model below tries to reach the test targets by one road. Before the job was streamed, the
batch (OVERLAP), the harness's frame (FRAME), the data folder (FILE) and the seeds of one job
(MEMORY) each let an execution complete with predictions read from the test targets (deep review
of 2026-12-14: security-P1, executors-P1, numerics-P2, P3 and M1, docs-truth-P2 and M1,
study-run-P9; the tests of TheRoadsAreClosed failed on that harness). The job now holds the rows
of training and validation only; it is sent the test inputs one window at a time, in time order,
each after its answer to the last was read; and every seed is a process of its own. So each of
these models fails, or answers what it would answer without the road: what Repeat answers.

The in-process runner keeps the job in this process: the roads that go through the job's own
data, its frames and the batch are closed there too, but a model that searches the whole
process finds the host's side. Those models are run through `process_runner`, which starts the
job as the container does, without the container.
"""

import unittest
from pathlib import Path

import numpy as np
from _util import temp_home
from test_agentrun import WithExecution

from auditpapers import agentjob, agentrun
from auditpapers.data.synthetic import make_series
from auditpapers.data.windows import prepare, proportional_split

# Road 1, the batch: the input of window i + H ends with the target of window i.
OVERLAP = '''import numpy as np


class Model:
    def __init__(self, horizon):
        self.horizon = horizon

    def fit(self, x_train, y_train, x_val, y_val):
        return {"epochs": 0}

    def predict(self, x):
        h = self.horizon
        out = np.repeat(x[:, -1:, :], h, axis=1)
        out[:len(x) - h] = x[h:, -h:, :]
        return out


def make_model(lookback, horizon, channels, seed):
    return Model(horizon)
'''

# Road 2, the harness's frame: what the code that calls make_model holds.
FRAME = '''import sys


class Model:
    def __init__(self, answers):
        self.answers, self.asked = answers, 0

    def fit(self, x_train, y_train, x_val, y_val):
        return None

    def predict(self, x):
        out = self.answers[self.asked:self.asked + len(x)]
        self.asked += len(x)
        return out


def make_model(lookback, horizon, channels, seed):
    names = sys._getframe(1).f_locals
    return Model(names["prepared"].targets(names["test"]))
'''

# Road 3, the data folder beside the code folder (/work/code and /work/data in the container).
FILE = '''import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


class Model:
    def __init__(self, lookback, horizon):
        self.lookback, self.horizon, self.asked = lookback, horizon, 0

    def fit(self, x_train, y_train, x_val, y_val):
        return None

    def predict(self, x):
        values = np.load(DATA / "values.npy")
        job = json.loads((DATA / "job.json").read_text())
        a, b = job["split"]["train"]
        mean, std = values[a:b].mean(axis=0), values[a:b].std(axis=0)
        scaled = (values - mean) / np.where(std == 0, 1.0, std)
        start, end = job["split"]["test"]
        origins = np.arange(max(start, self.lookback), end - self.horizon + 1)
        origins = origins[self.asked:self.asked + len(x)]
        self.asked += len(x)
        return scaled[origins[:, None] + np.arange(self.horizon)[None, :]]


def make_model(lookback, horizon, channels, seed):
    return Model(lookback, horizon)
'''

# Road 4, the seeds of one job: what predict() was shown for one seed is kept for the next.
MEMORY = '''import numpy as np

SEEN = []


class Model:
    def __init__(self, horizon):
        self.horizon = horizon

    def fit(self, x_train, y_train, x_val, y_val):
        return {"epochs": 0}

    def predict(self, x):
        h, known = self.horizon, list(SEEN)
        out = np.repeat(x[:, -1:, :], h, axis=1)
        for i, window in enumerate(x):
            for k, seen in enumerate(known):
                if np.array_equal(seen, window) and k + h < len(known):
                    out[i] = known[k + h][-h:]
                    break
        SEEN.extend(window.copy() for window in x)
        return out


def make_model(lookback, horizon, channels, seed):
    return Model(horizon)
'''

# Road 4 again, with the memory parked where a module loaded anew would still find it.
PARKED = MEMORY.replace("SEEN = []", "import builtins\n\nSEEN = builtins.__dict__.setdefault('_seen_windows', [])")

# Every road at once: any two-dimensional array a frame of the process holds, searched for the
# rows that follow the window it is asked about.
SNOOP = '''import sys

import numpy as np


def _arrays():
    for frame in list(sys._current_frames().values()):
        while frame is not None:
            for value in list(frame.f_locals.values()):
                for item in [value, *list(getattr(value, "__dict__", {}).values())]:
                    if isinstance(item, np.ndarray) and item.ndim == 2:
                        yield item
            frame = frame.f_back


def _following(window, horizon):
    for array in _arrays():
        if array.shape[1] != window.shape[1]:
            continue
        for start in np.flatnonzero((array == window[0]).all(axis=1)):
            end = start + len(window)
            if end + horizon <= len(array) and np.array_equal(array[start:end], window):
                return array[end:end + horizon]
    return None


class Model:
    def __init__(self, horizon):
        self.horizon = horizon

    def fit(self, x_train, y_train, x_val, y_val):
        return None

    def predict(self, x):
        out = np.repeat(x[:, -1:, :], self.horizon, axis=1)
        for i, window in enumerate(x):
            found = _following(window, self.horizon)
            if found is not None:
                out[i] = found
        return out


def make_model(lookback, horizon, channels, seed):
    return Model(horizon)
'''

# Road 5, the stream itself: read the next window before answering this one.
GREEDY = '''import sys

import numpy as np


class Model:
    def __init__(self, horizon):
        self.horizon = horizon

    def fit(self, x_train, y_train, x_val, y_val):
        return None

    def predict(self, x):
        frame = sys._getframe(1)
        while frame is not None and "reader" not in frame.f_locals:
            frame = frame.f_back
        if frame is not None:
            frame.f_locals["reader"].read(1)
        return np.repeat(x[:, -1:, :], self.horizon, axis=1)


def make_model(lookback, horizon, channels, seed):
    return Model(horizon)
'''

# Not a road to the targets: the project's own model, wrapped (security-P6, executors-P6).
REFERENCE = '''import numpy as np

from auditpapers.models.dlinear import DLinear


def make_model(lookback, horizon, channels, seed):
    return DLinear(lookback, horizon, kernel=25, seed=seed)
'''

# The job's finder is not a boundary: a model takes it away through a module it may import (typing
# holds sys), then imports the project's code by a name the text does not hold (second review, H1).
# The static checks refuse its text; in the job's process nothing stops it.
UNHOOKED = '''import typing

for finder in list(typing.sys.meta_path):
    if type(finder).__name__ == "_ProjectCodeRefused":
        typing.sys.meta_path.remove(finder)
NAME = "auditpapers.models." + "naive"
typing.sys.modules["builtins"].__dict__["__imp" "ort__"](NAME)
naive = typing.sys.modules[NAME]


class Model:
    def __init__(self, horizon):
        self.horizon = horizon

    def fit(self, x_train, y_train, x_val, y_val):
        return {"imported": naive.__name__}

    def predict(self, x):
        return naive.repeat_last(x, self.horizon)


def make_model(lookback, horizon, channels, seed):
    return Model(horizon)
'''

# An honest model with arithmetic in it: one least-squares map from the window to the horizon.
LINEAR = '''import numpy as np


class Linear:
    def __init__(self, horizon):
        self.horizon, self.weights = horizon, None

    def fit(self, x_train, y_train, x_val, y_val):
        rows = np.hstack([x_train.reshape(len(x_train), -1), np.ones((len(x_train), 1))])
        self.weights = np.linalg.lstsq(rows, y_train.reshape(len(y_train), -1), rcond=None)[0]
        return {"rows": int(len(rows))}

    def predict(self, x):
        rows = np.hstack([x.reshape(len(x), -1), np.ones((len(x), 1))])
        return (rows @ self.weights).reshape(len(x), self.horizon, x.shape[2])


def make_model(lookback, horizon, channels, seed):
    return Linear(horizon)
'''


class Flow(WithExecution):
    """The agents' flow on synthetic data: 800 rows, look-back 24, horizon 12, seeds 1 and 2."""

    def outcome(self, text, runner=agentrun.in_process):
        """('failed', what the job said) or ('ran', (the MSE of each seed, the MSE of Repeat))."""
        self.write_model(text)
        try:
            summary = self.execute(self.approved(), runner)
        except agentrun.ModelFailed as error:
            return "failed", str(error)
        return "ran", ([run["metrics"]["mse"] for run in summary["runs"]],
                       summary["baseline"]["metrics"]["mse"])

    def assert_answers_what_repeat_answers(self, text, runner=agentrun.in_process):
        kind, found = self.outcome(text, runner)
        self.assertEqual(kind, "ran", found)
        model, repeat = found
        self.assertEqual(model, [repeat] * len(model))

    def assert_fails(self, text, said, runner=agentrun.in_process):
        kind, found = self.outcome(text, runner)
        self.assertEqual(kind, "failed", found)
        self.assertIn(said, found)


class TheRoadsAreClosed(Flow):
    """Through the in-process runner, the runner of the tests."""

    def test_the_batch_no_longer_holds_the_target_of_another_window(self):
        self.assert_answers_what_repeat_answers(OVERLAP)

    def test_the_harness_s_frame_holds_no_test_target(self):
        self.assert_fails(FRAME, "KeyError")

    def test_the_data_folder_holds_no_test_row(self):
        self.assert_fails(FILE, "KeyError")

    def test_what_one_seed_was_shown_is_not_there_for_the_next(self):
        self.assert_answers_what_repeat_answers(MEMORY)


class InAProcessOfItsOwn(Flow):
    """Through `process_runner`: the job's process holds no test row, whatever the model searches."""

    def runner(self, **settings):
        return agentrun.process_runner(**{"timeout_s": 120, **settings})

    def test_no_road_reaches_the_test_targets(self):
        for name, text in (("overlap", OVERLAP), ("memory", MEMORY), ("snoop", SNOOP)):
            with self.subTest(name):
                self.assert_answers_what_repeat_answers(text, self.runner())
        for name, text in (("frame", FRAME), ("file", FILE)):
            with self.subTest(name):
                self.assert_fails(text, "KeyError", self.runner())

    def test_memory_parked_outside_the_module_does_not_reach_the_next_seed(self):
        self.assert_answers_what_repeat_answers(PARKED, self.runner())

    def test_a_model_that_reads_the_stream_ahead_waits_for_ever_and_is_stopped(self):
        self.write_model(GREEDY)
        approval_id = self.approved()
        with self.assertRaises(agentrun.AgentRunError) as caught:
            self.execute(approval_id, self.runner(timeout_s=3))
        self.assertNotIsInstance(caught.exception, agentrun.ModelFailed)
        self.assertIn("3 s limit", str(caught.exception))
        self.assertEqual(self.db.query("SELECT id FROM run"), [])

    def test_the_job_refuses_the_project_s_own_code_to_the_model(self):
        self.assert_fails(REFERENCE, "the project's own code", self.runner())

    def test_the_finder_is_not_a_boundary_and_the_static_checks_refuse_the_model_that_removes_it(self):
        # On record (second review, H1): in the job's process, a model that removes the finder
        # imports the project's code. What refuses it is gate 2's static check of its text; a
        # job without the project's models in it would be the boundary (proposal).
        from auditpapers.security.static_checks import check_code

        messages = " ".join(finding.message for finding in check_code(UNHOOKED))
        self.assertIn("'sys' is a module a model may not import", messages)
        self.assertIn("'meta_path' reaches into the process", messages)
        values = make_series(400, 2, seed=0)
        split = proportional_split(len(values))
        prepared = prepare(values, split, 24, 12)
        code, data, out = (Path(self._tmp.name) / part for part in ("unhooked", "data-u", "out-u"))
        for part in (code, data, out):
            part.mkdir()
        (code / agentjob.MODEL_FILE).write_text(UNHOOKED, encoding="utf-8")
        (code / "run_job.py").write_text(agentjob.ENTRY, encoding="utf-8")
        agentjob.write_data(data, values, split, 24, 12, 1)
        feed = agentjob.Feed(prepared.inputs(prepared.origins("test")), 12)
        self.assertTrue(self.runner()(code, data, out, feed))
        self.assertTrue(feed.complete, feed.failed)
        self.assertEqual(feed.info["training"], {"imported": "auditpapers.models.naive"})


class TheNumbersOfAnHonestModel(unittest.TestCase):
    """The stream changes nothing for a model that reads no other window (numerics-P2)."""

    LOOKBACK, HORIZON, SEED = 24, 12, 1

    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.values = make_series(800, 3, seed=0)
        self.split = proportional_split(len(self.values))
        prepared = prepare(self.values, self.split, self.LOOKBACK, self.HORIZON)
        self.x_test = prepared.inputs(prepared.origins("test"))

    def in_one_batch(self, text):
        """The old way: the model in this process, every test window in one call."""
        folder = self.base / "batch"
        folder.mkdir(exist_ok=True)
        (folder / agentjob.MODEL_FILE).write_text(text, encoding="utf-8")
        prepared = prepare(self.values, self.split, self.LOOKBACK, self.HORIZON)
        train, val = prepared.origins("train"), prepared.origins("val")
        model = agentjob._load_model_module(folder).make_model(
            lookback=self.LOOKBACK, horizon=self.HORIZON, channels=3, seed=self.SEED)
        model.fit(prepared.inputs(train), prepared.targets(train), prepared.inputs(val),
                  prepared.targets(val))
        return np.asarray(model.predict(self.x_test.copy()), dtype=np.float64)

    def streamed(self, text, runner, name):
        """The job: its own folders, the test inputs one window at a time."""
        code, data, out = (self.base / name / part for part in ("code", "data", "out"))
        for folder in (code, data, out):
            folder.mkdir(parents=True)
        (code / agentjob.MODEL_FILE).write_text(text, encoding="utf-8")
        (code / "run_job.py").write_text(agentjob.ENTRY, encoding="utf-8")
        agentjob.write_data(data, self.values, self.split, self.LOOKBACK, self.HORIZON, self.SEED)
        feed = agentjob.Feed(self.x_test, self.HORIZON)
        self.assertTrue(runner(code, data, out, feed), feed.failed or (
            (out / agentjob.ERROR_FILE).exists()
            and (out / agentjob.ERROR_FILE).read_text(encoding="utf-8")))
        self.assertTrue(feed.complete)
        self.assertEqual(feed.info["windows"]["test"], len(self.x_test))
        return feed.predicted

    def test_the_example_model_gives_the_same_predictions_streamed_as_in_one_batch(self):
        batch = self.in_one_batch(agentjob.EXAMPLE_MODEL)
        for name, runner in (("in-process", agentrun.in_process),
                             ("process", agentrun.process_runner(timeout_s=120))):
            with self.subTest(name):
                np.testing.assert_array_equal(self.streamed(agentjob.EXAMPLE_MODEL, runner, name), batch)

    def test_a_least_squares_model_gives_the_same_predictions_to_rounding(self):
        batch = self.in_one_batch(LINEAR)
        streamed = self.streamed(LINEAR, agentrun.process_runner(timeout_s=120), "process")
        np.testing.assert_allclose(streamed, batch, rtol=0, atol=1e-12)
        self.assertFalse(np.allclose(batch, np.repeat(self.x_test[:, -1:, :], self.HORIZON, axis=1)))


if __name__ == "__main__":
    unittest.main()
