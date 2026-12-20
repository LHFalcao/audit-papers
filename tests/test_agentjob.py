"""The job that runs an agent-written model: what the model is given, how it is asked, what is checked."""

import json
import unittest
from pathlib import Path

import numpy as np
from _util import temp_home

from auditpapers import agentjob, agentrun
from auditpapers.data.synthetic import make_series
from auditpapers.data.windows import Split, prepare, proportional_split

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

# It answers with what it was given: how many windows the call held, how many calls came
# before it, and the last row of the window.
WATCHED = '''
import numpy as np


class Watched:
    def __init__(self, horizon):
        self.horizon, self.calls = horizon, 0

    def fit(self, x_train, y_train, x_val, y_val):
        return {"seen": [list(a.shape) for a in (x_train, y_train, x_val, y_val)]}

    def predict(self, x):
        out = np.repeat(x[:, -1:, :], self.horizon, axis=1)
        out[:, 0, :] = len(x)
        out[:, 1, :] = self.calls
        self.calls += 1
        return out


def make_model(lookback, horizon, channels, seed):
    return Watched(horizon)
'''

# It prints, and reads its standard input, as a careless model would.
TALKATIVE = REPEAT.replace(
    '        return {"epochs": 0,',
    '        import sys\n        print("epoch 1 of 1", flush=True)\n'
    '        sys.stdout.write("W" * 5000)\n        sys.stdin.read()\n        return {"epochs": 0,').replace(
    '        return np.repeat(x[:, -1:, :], self.horizon, axis=1)',
    '        print("predicting", len(x))\n        return np.repeat(x[:, -1:, :], self.horizon, axis=1)')


class WithJob(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.values = make_series(600, CHANNELS, seed=0)
        self.split = proportional_split(len(self.values))
        self.prepared = prepare(self.values, self.split, LOOKBACK, HORIZON)
        self.test = self.prepared.origins("test")
        self.folders(seed=1)

    def folders(self, seed=1, lookback=LOOKBACK, horizon=HORIZON):
        """The three folders of a job, written by the host's code."""
        self.code, self.data, self.out = (self.base / f"seed-{seed}" / part
                                          for part in ("code", "data", "out"))
        for folder in (self.code, self.data, self.out):
            folder.mkdir(parents=True, exist_ok=True)
        (self.code / "run_job.py").write_text(agentjob.ENTRY, encoding="utf-8")
        agentjob.write_data(self.data, self.values, self.split, lookback, horizon, seed)

    def model(self, text):
        (self.code / agentjob.MODEL_FILE).write_text(text, encoding="utf-8")

    def run_job(self, runner=agentrun.in_process):
        """The job, fed every test window. True when it ended well."""
        self.feed = agentjob.Feed(self.prepared.inputs(self.test), HORIZON)
        return runner(self.code, self.data, self.out, self.feed)

    def repeated(self):
        return np.repeat(self.prepared.inputs(self.test)[:, -1:, :], HORIZON, axis=1)

    def error(self):
        """Why the job failed, as the host learns it: what the job said on the stream, or else
        the host's own note."""
        feed = getattr(self, "feed", None)
        if feed is not None and feed.failed is not None:
            return feed.failed
        return self.note()

    def note(self):
        """The host's note of a failed job: written by the host, never by the job."""
        return json.loads((self.out / agentjob.ERROR_FILE).read_text(encoding="utf-8"))

    def info(self):
        """What the job said after the last window, on the stream."""
        return self.feed.info


class Running(WithJob):
    def test_a_model_that_keeps_the_interface_answers_every_test_window(self):
        self.model(REPEAT)
        self.assertTrue(self.run_job())
        self.assertTrue(self.feed.complete)
        np.testing.assert_array_equal(self.feed.predicted, self.repeated())
        info = self.info()
        self.assertEqual(info["seed"], 1)
        self.assertEqual(info["windows"]["test"], len(self.test))
        self.assertEqual(list(self.out.iterdir()), [])              # the job wrote no file for the host

    def test_the_model_is_given_training_and_validation_windows_then_one_test_window_at_a_time(self):
        self.model(WATCHED)
        self.assertTrue(self.run_job())
        n_train, n_val = len(self.prepared.origins("train")), len(self.prepared.origins("val"))
        self.assertEqual(self.info()["training"]["seen"],
                         [[n_train, LOOKBACK, CHANNELS], [n_train, HORIZON, CHANNELS],
                          [n_val, LOOKBACK, CHANNELS], [n_val, HORIZON, CHANNELS]])
        predicted = self.feed.predicted
        np.testing.assert_array_equal(predicted[:, 0, :], 1.0)                      # one window a call
        np.testing.assert_array_equal(predicted[:, 1, 0], np.arange(len(self.test)))  # in time order
        np.testing.assert_array_equal(predicted[:, 2, :], self.prepared.inputs(self.test)[:, -1, :])

    def test_the_job_holds_the_rows_of_training_and_validation_and_nothing_after_them(self):
        np.testing.assert_array_equal(np.load(self.data / agentjob.VALUES_FILE),
                                      self.values[:self.split.val[1]])
        self.assertLessEqual(self.split.val[1], self.test[0])         # no test target among them
        said = json.loads((self.data / agentjob.JOB_FILE).read_text(encoding="utf-8"))
        self.assertEqual(said, {"split": {"train": list(self.split.train), "val": list(self.split.val)},
                                "lookback": LOOKBACK, "horizon": HORIZON, "seed": 1})

    def test_the_job_cuts_the_training_and_validation_windows_the_host_cuts(self):
        rows = agentjob.rows_for_job(self.split)
        mine = prepare(self.values[:rows], Split(self.split.train, self.split.val, (rows, rows)),
                       LOOKBACK, HORIZON)
        for segment in ("train", "val"):
            origins = self.prepared.origins(segment)
            np.testing.assert_array_equal(mine.origins(segment), origins)
            np.testing.assert_array_equal(mine.inputs(origins), self.prepared.inputs(origins))
            np.testing.assert_array_equal(mine.targets(origins), self.prepared.targets(origins))

    def test_a_split_whose_validation_reaches_into_the_test_is_not_written(self):
        with self.assertRaises(ValueError):
            agentjob.write_data(self.data, self.values, Split((0, 300), (300, 500), (400, 600)),
                                LOOKBACK, HORIZON, 1)

    def test_a_model_that_changes_its_inputs_changes_nothing_the_harness_keeps(self):
        text = REPEAT.replace("return np.repeat(x[:, -1:, :], self.horizon, axis=1)",
                              "out = np.repeat(x[:, -1:, :], self.horizon, axis=1)\n"
                              "        x[:] = 0.0\n        return out").replace(
            '        return {"epochs": 0,', '        x_train[:] = 0.0\n        return {"epochs": 0,')
        found = []
        for seed in (1, 2):
            self.folders(seed=seed)
            self.model(text)
            self.assertTrue(self.run_job())
            found.append(self.feed.predicted)
        np.testing.assert_array_equal(found[0], found[1])
        np.testing.assert_array_equal(found[1], self.repeated())

    def test_a_helper_beside_the_model_can_be_imported(self):
        (self.code / "helper.py").write_text("SCALE = 1.0\n", encoding="utf-8")
        self.model("from helper import SCALE\n" + REPEAT)
        self.assertTrue(self.run_job())


class ItsOwnProcess(WithJob):
    """The job as the container starts it: `python run_job.py`, the stream on its stdin and stdout."""

    def runner(self, timeout_s=120):
        return agentrun.process_runner(timeout_s=timeout_s)

    def test_a_process_of_its_own_answers_what_the_job_in_this_process_answers(self):
        self.model(REPEAT)
        self.assertTrue(self.run_job(self.runner()), self.out.iterdir())
        np.testing.assert_array_equal(self.feed.predicted, self.repeated())
        self.assertEqual(self.info()["windows"]["test"], len(self.test))

    def test_what_the_model_prints_or_reads_does_not_touch_the_stream(self):
        self.model(TALKATIVE)
        self.assertTrue(self.run_job(self.runner()))
        np.testing.assert_array_equal(self.feed.predicted, self.repeated())

    def test_the_model_cannot_import_the_project_s_own_code(self):
        self.model("from auditpapers.models.naive import repeat_last\n" + REPEAT)
        self.assertFalse(self.run_job(self.runner()))
        found = self.error()
        self.assertEqual(found["error"], "ImportError")
        self.assertIn("the project's own code", found["message"])
        self.assertEqual(found["where"], "model.py:1")

    def test_a_job_that_outlives_its_limit_is_stopped_and_says_so(self):
        self.model(REPEAT.replace('        return {"epochs": 0,',
                                  '        import time\n        time.sleep(30)\n        return {"epochs": 0,'))
        self.assertFalse(self.run_job(self.runner(timeout_s=2)))
        self.assertIn("2 s limit", self.error()["message"])
        self.assertEqual(self.error()["where"], "container")


class TheStream(WithJob):
    def test_a_host_that_stops_writing_ends_the_job_with_the_reason(self):
        self.model(REPEAT)
        window = self.prepared.inputs(self.test)[0]

        def one_window_then_nothing(to_job, from_job):
            agentjob.write_frame(to_job, agentjob.WINDOW, window)
            # The harness's first word: it is loading the model's file. Then its answer.
            self.assertEqual(agentjob.read_frame(from_job, (agentjob.READY,)), (agentjob.READY, None))
            agentjob.read_frame(from_job, (agentjob.PREDICTION,), (HORIZON, CHANNELS))

        for runner in (agentrun.in_process, agentrun.process_runner(timeout_s=120)):
            with self.subTest(runner):
                for path in self.out.iterdir():
                    path.unlink()
                self.assertFalse(runner(self.code, self.data, self.out, one_window_then_nothing))
                # The host no longer reads the stream: the job's last words reach it on
                # standard error, which the host's note keeps.
                self.assertIn("StreamError", self.note()["message"])
                self.assertIn("the stream ended", self.note()["message"])
                self.assertEqual([path.name for path in self.out.iterdir()], [agentjob.ERROR_FILE])

    def test_the_harness_says_it_is_loading_the_model_before_any_of_the_model_s_code_runs(self):
        # READY comes once, before the first answer, and only when the job and its data were read.
        self.model(REPEAT)
        seen = []

        def listening(to_job, from_job):
            seen.append(agentjob.read_frame(from_job, (agentjob.READY, agentjob.FAILED))[0])
            agentjob.write_frame(to_job, agentjob.END)
            seen.append(agentjob.read_frame(from_job, (agentjob.INFO, agentjob.READY, agentjob.FAILED))[0])

        self.assertTrue(agentrun.in_process(self.code, self.data, self.out, listening))
        self.assertEqual(seen, [agentjob.READY, agentjob.INFO])
        self.assertTrue(self.run_job())
        self.assertTrue(self.feed.started and self.feed.complete)
        # A job that cannot be read says why and never says it was loading a model.
        (self.data / agentjob.JOB_FILE).unlink()
        seen.clear()
        self.assertFalse(agentrun.in_process(self.code, self.data, self.out,
                                             lambda to_job, from_job: seen.append(agentjob.read_frame(
                                                 from_job, (agentjob.READY, agentjob.FAILED))[0])))
        self.assertEqual(seen, [agentjob.FAILED])
        self.assertFalse(self.run_job())
        self.assertFalse(self.feed.started)
        self.assertEqual(self.feed.failed["error"], "FileNotFoundError")

    def test_a_model_that_fails_while_it_is_loaded_is_heard_after_the_harness_s_word(self):
        self.model("raise ValueError('at import')\n")
        self.assertFalse(self.run_job())
        self.assertTrue(self.feed.started)
        self.assertEqual((self.feed.failed["error"], self.feed.failed["where"]), ("ValueError", "model.py:1"))

    def test_a_frame_with_an_unknown_tag_is_refused(self):
        self.model(REPEAT)

        def garbled(to_job, from_job):
            to_job.write(b"Q" + bytes(8 * LOOKBACK * CHANNELS))
            to_job.flush()

        self.assertFalse(agentrun.in_process(self.code, self.data, self.out, garbled))
        self.assertIn("StreamError", self.note()["message"])

    def test_the_job_s_last_word_is_a_json_object_of_bounded_size(self):
        import io

        stream = io.BytesIO()
        agentjob.write_words(stream, agentjob.INFO, {"training": {"epochs": 3}})
        stream.seek(0)
        self.assertEqual(agentjob.read_frame(stream, (agentjob.INFO,)),
                         (agentjob.INFO, {"training": {"epochs": 3}}))
        for bad in (agentjob.FAILED + (10 ** 9).to_bytes(4, "little"),            # too long
                    agentjob.FAILED + (4).to_bytes(4, "little") + b"[1] ",       # not an object
                    agentjob.FAILED + (3).to_bytes(4, "little") + b"\xff\xfe{",  # not JSON
                    agentjob.INFO + (9).to_bytes(4, "little") + b"{}"):          # cut short
            with self.subTest(bad[:8]), self.assertRaises(agentjob.StreamError):
                agentjob.read_frame(io.BytesIO(bad), (agentjob.INFO, agentjob.FAILED))
        with self.assertRaises(agentjob.JobError):
            agentjob.write_words(io.BytesIO(), agentjob.INFO, {"x": "y" * agentjob.WORDS_LIMIT})

    def test_a_model_whose_training_says_too_much_is_refused_before_the_test(self):
        self.model(REPEAT.replace('{"epochs": 0,', '{"epochs": 0, "log": "x" * 100000,'))
        self.assertFalse(self.run_job())
        self.assertEqual(self.feed.answered, 0)
        self.assertIn("fit() returned more than", self.error()["message"])
        self.assertTrue(self.error()["interface"])

    def test_a_frame_holds_its_values_exactly(self):
        import io

        window = self.prepared.inputs(self.test)[3]
        stream = io.BytesIO()
        agentjob.write_frame(stream, agentjob.WINDOW, window)
        agentjob.write_frame(stream, agentjob.END)
        stream.seek(0)
        tag, read = agentjob.read_frame(stream, (agentjob.WINDOW,), window.shape)
        self.assertEqual(tag, agentjob.WINDOW)
        np.testing.assert_array_equal(read, window)
        self.assertEqual(agentjob.read_frame(stream, (agentjob.END,), window.shape), (agentjob.END, None))
        with self.assertRaises(agentjob.StreamError):
            agentjob.read_frame(stream, (agentjob.WINDOW,), window.shape)


class Refusing(WithJob):
    def test_what_breaks_the_interface_fails_the_job_and_says_why(self):
        cases = {
            "no make_model": ("X = 1\n", "make_model"),
            "wrong shape": (REPEAT.replace("self.horizon, axis=1)", "self.horizon + 1, axis=1)"),
                            "shape"),
            "not finite": (REPEAT.replace("return np.repeat(", "return np.nan * np.repeat("),
                           "finite"),
            "training info": (REPEAT.replace('{"epochs": 0,', '{"epochs": object(),'), "fit()"),
            "training not a dict": (REPEAT.replace('        return {"epochs": 0,',
                                                   '        return [0]\n        return {"epochs": 0,'),
                                    "fit()"),
        }
        for name, (text, expected) in cases.items():
            for path in self.out.iterdir():
                path.unlink()
            self.model(text)
            self.assertFalse(self.run_job(), name)
            found = self.error()
            self.assertIn(expected, found["message"], name)
            self.assertTrue(found["interface"], name)
            self.assertIsNone(self.feed.info, name)

    def test_a_model_that_raises_fails_the_job_with_the_place_and_not_a_traceback(self):
        self.model(REPEAT.replace('return {"epochs": 0,', 'raise ValueError("bad batch")\n'
                                  '        return {"epochs": 0,'))
        self.assertFalse(self.run_job())
        found = self.error()
        self.assertEqual((found["error"], found["message"], found["interface"]),
                         ("ValueError", "bad batch", False))
        self.assertTrue(found["where"].startswith("model.py:"))

    def test_a_model_that_ends_the_process_fails_the_job_and_says_where(self):
        self.model(REPEAT.replace('        return {"epochs": 0,', '        raise SystemExit(0)\n        return {"epochs": 0,'))
        for runner in (agentrun.in_process, agentrun.process_runner(timeout_s=120)):
            with self.subTest(runner):
                for path in self.out.iterdir():
                    path.unlink()
                self.assertFalse(self.run_job(runner))
                found = self.error()
                self.assertEqual(found["error"], "SystemExit")
                self.assertTrue(found["where"].startswith("model.py:"), found)

    def test_a_missing_model_file_or_a_split_with_no_window_is_said(self):
        self.assertFalse(self.run_job())
        self.assertIn("model.py", self.error()["message"])
        self.folders(seed=2, lookback=500, horizon=500)
        self.model(REPEAT)
        self.assertFalse(self.run_job())
        self.assertIn("no training window", self.error()["message"])

    def test_the_series_is_never_loaded_as_a_pickle(self):
        np.save(self.data / agentjob.VALUES_FILE, np.array([{"a": 1}], dtype=object),
                allow_pickle=True)
        self.model(REPEAT)
        self.assertFalse(self.run_job())
        self.assertFalse(self.error()["interface"])

    def test_the_entry_file_calls_this_module_with_the_folders_it_is_given(self):
        self.assertIn("from auditpapers.agentjob import main", agentjob.ENTRY)
        self.assertIn("main(*sys.argv[1:4])", agentjob.ENTRY)
        compile(agentjob.ENTRY, "run_job.py", "exec")


if __name__ == "__main__":
    unittest.main()
