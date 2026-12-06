"""The job that runs an agent-written model: what the model is given and what is checked."""

import json
import unittest
from pathlib import Path

import numpy as np
from _util import temp_home

from auditpapers import agentjob
from auditpapers.data.synthetic import make_series
from auditpapers.data.windows import prepare, proportional_split

LOOKBACK, HORIZON, CHANNELS = 24, 12, 3

REPEAT = '''
import numpy as np


class Repeat:
    def __init__(self, horizon, seed):
        self.horizon, self.seed = horizon, seed

    def fit(self, x_train, y_train, x_val, y_val):
        return {"epochs": 0, "seen": [list(a.shape) for a in (x_train, y_train, x_val, y_val)]}

    def predict(self, x):
        return np.repeat(x[:, -1:, :], self.horizon, axis=1)


def make_model(lookback, horizon, channels, seed):
    return Repeat(horizon, seed)
'''


class WithJob(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.code, self.data, self.out = base / "code", base / "data", base / "out"
        for folder in (self.code, self.data, self.out):
            folder.mkdir()
        self.values = make_series(600, CHANNELS, seed=0)
        self.split = proportional_split(len(self.values))
        np.save(self.data / agentjob.VALUES_FILE, self.values)
        self.job(seeds=[1, 2])

    def job(self, **changes):
        body = {"split": self.split.to_dict(), "lookback": LOOKBACK, "horizon": HORIZON,
                "seeds": [1], **changes}
        (self.data / agentjob.JOB_FILE).write_text(json.dumps(body), encoding="utf-8")

    def model(self, text):
        (self.code / agentjob.MODEL_FILE).write_text(text, encoding="utf-8")

    def run_job(self):
        return agentjob.main(str(self.code), str(self.data), str(self.out))

    def error(self):
        return json.loads((self.out / agentjob.ERROR_FILE).read_text(encoding="utf-8"))


class Running(WithJob):
    def test_a_model_that_keeps_the_interface_gets_predictions_for_every_seed(self):
        self.model(REPEAT)
        self.assertEqual(self.run_job(), 0)
        prepared = prepare(self.values, self.split, LOOKBACK, HORIZON)
        test = prepared.origins("test")
        for seed in (1, 2):
            predicted = np.load(self.out / agentjob.prediction_file(seed))
            self.assertEqual(predicted.shape, (len(test), HORIZON, CHANNELS))
            np.testing.assert_allclose(predicted[:, 0, :], prepared.inputs(test)[:, -1, :])
        info = json.loads((self.out / agentjob.INFO_FILE).read_text(encoding="utf-8"))
        self.assertEqual(sorted(info["seeds"]), ["1", "2"])
        self.assertEqual(info["windows"]["test"], len(test))
        self.assertFalse((self.out / agentjob.ERROR_FILE).exists())

    def test_the_model_is_given_training_and_validation_windows_and_nothing_of_the_test(self):
        self.model(REPEAT)
        self.run_job()
        info = json.loads((self.out / agentjob.INFO_FILE).read_text(encoding="utf-8"))
        prepared = prepare(self.values, self.split, LOOKBACK, HORIZON)
        n_train, n_val = len(prepared.origins("train")), len(prepared.origins("val"))
        self.assertEqual(info["seeds"]["1"]["training"]["seen"],
                         [[n_train, LOOKBACK, CHANNELS], [n_train, HORIZON, CHANNELS],
                          [n_val, LOOKBACK, CHANNELS], [n_val, HORIZON, CHANNELS]])

    def test_a_model_that_changes_its_inputs_does_not_change_the_next_seed(self):
        self.model(REPEAT.replace("return np.repeat(x[:, -1:, :], self.horizon, axis=1)",
                                  "out = np.repeat(x[:, -1:, :], self.horizon, axis=1)\n"
                                  "        x[:] = 0.0\n        return out"))
        self.assertEqual(self.run_job(), 0)
        first = np.load(self.out / agentjob.prediction_file(1))
        second = np.load(self.out / agentjob.prediction_file(2))
        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.abs(second).sum() > 0)

    def test_a_helper_beside_the_model_can_be_imported(self):
        (self.code / "helper.py").write_text("SCALE = 1.0\n", encoding="utf-8")
        self.model("from helper import SCALE\n" + REPEAT)
        self.assertEqual(self.run_job(), 0)


class Refusing(WithJob):
    def test_what_breaks_the_interface_fails_the_job_and_says_why(self):
        cases = {
            "no make_model": ("X = 1\n", "make_model"),
            "wrong shape": (REPEAT.replace("self.horizon, axis=1)", "self.horizon + 1, axis=1)"),
                            "shape"),
            "not finite": (REPEAT.replace("return np.repeat(", "return np.nan * np.repeat("),
                           "finite"),
            "training info": (REPEAT.replace('{"epochs": 0,', '{"epochs": object(),'), "fit()"),
        }
        for name, (text, expected) in cases.items():
            for path in self.out.iterdir():
                path.unlink()
            self.model(text)
            self.assertEqual(self.run_job(), 1, name)
            found = self.error()
            self.assertIn(expected, found["message"], name)
            self.assertTrue(found["interface"], name)
            self.assertFalse((self.out / agentjob.INFO_FILE).exists(), name)

    def test_a_model_that_raises_fails_the_job_with_the_place_and_not_a_traceback(self):
        self.model(REPEAT.replace('return {"epochs": 0,', 'raise ValueError("bad batch")\n'
                                  '        return {"epochs": 0,'))
        self.assertEqual(self.run_job(), 1)
        found = self.error()
        self.assertEqual((found["error"], found["message"], found["interface"]),
                         ("ValueError", "bad batch", False))
        self.assertTrue(found["where"].startswith("model.py:"))

    def test_a_missing_model_file_or_a_split_with_no_window_is_said(self):
        self.assertEqual(self.run_job(), 1)
        self.assertIn("model.py", self.error()["message"])
        self.model(REPEAT)
        self.job(lookback=500, horizon=500)
        self.assertEqual(self.run_job(), 1)
        self.assertIn("no training window", self.error()["message"])

    def test_the_series_is_never_loaded_as_a_pickle(self):
        np.save(self.data / agentjob.VALUES_FILE, np.array([{"a": 1}], dtype=object),
                allow_pickle=True)
        self.model(REPEAT)
        self.assertEqual(self.run_job(), 1)
        self.assertFalse(self.error()["interface"])

    def test_the_entry_file_is_three_lines_that_call_this_module(self):
        self.assertIn("from auditpapers.agentjob import main", agentjob.ENTRY)
        compile(agentjob.ENTRY, "run_job.py", "exec")


if __name__ == "__main__":
    unittest.main()
