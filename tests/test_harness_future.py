"""A change in the series after a test window changes nothing the model answered for that window
(executors-G4).

The project's leak checks (`leakage.run_all`) examine its own preparation of the data; the model
is code an agent wrote, and its code is not examined. Here the model is tried from outside, by
what it does: the series is changed from one row of the test range on, and the job is run again
with the same seed. Every answer for a window whose input ends at or before that row must be the
same to the last bit, whatever the model does with what it is given. The models include those
that try to read ahead (test_harness_stream). Through the stream none of them can: the job holds
no row after the window it is asked about.

The same check, run on the old way of asking (every test window in one call), sees the model
that reads ahead: the check is not empty.
"""

import unittest
from pathlib import Path

import numpy as np
from _util import temp_home
from test_harness_stream import LINEAR, MEMORY, OVERLAP, SNOOP

from auditpapers import agentjob, agentrun
from auditpapers.data.synthetic import make_series
from auditpapers.data.windows import prepare, proportional_split

LOOKBACK, HORIZON, SEED = 24, 12, 1


class TheFutureChanged(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.values = make_series(800, 3, seed=0)
        self.split = proportional_split(len(self.values))
        origins = prepare(self.values, self.split, LOOKBACK, HORIZON).origins("test")
        cut = int(origins[len(origins) // 2])                  # the first row that changes
        self.changed = self.values.copy()
        self.changed[cut:] += np.random.default_rng(7).normal(size=self.changed[cut:].shape)
        # The windows whose input ends at or before the cut: rows origin - lookback to origin - 1.
        self.before = origins <= cut
        self.assertTrue(self.before.any() and not self.before.all())

    def streamed(self, text, values, name):
        """The job of one seed, in a process of its own, on the series ``values``."""
        code, data, out = (self.base / name / part for part in ("code", "data", "out"))
        for folder in (code, data, out):
            folder.mkdir(parents=True)
        (code / agentjob.MODEL_FILE).write_text(text, encoding="utf-8")
        (code / "run_job.py").write_text(agentjob.ENTRY, encoding="utf-8")
        agentjob.write_data(data, values, self.split, LOOKBACK, HORIZON, SEED)
        prepared = prepare(values, self.split, LOOKBACK, HORIZON)
        feed = agentjob.Feed(prepared.inputs(prepared.origins("test")), HORIZON)
        self.assertTrue(agentrun.process_runner(timeout_s=120)(code, data, out, feed), feed.failed)
        self.assertTrue(feed.complete)
        return feed.predicted

    def in_one_batch(self, text, values, name):
        """The old way: the model in this process, every test window in one call."""
        folder = self.base / name
        folder.mkdir()
        (folder / agentjob.MODEL_FILE).write_text(text, encoding="utf-8")
        prepared = prepare(values, self.split, LOOKBACK, HORIZON)
        train, val = prepared.origins("train"), prepared.origins("val")
        model = agentjob._load_model_module(folder).make_model(
            lookback=LOOKBACK, horizon=HORIZON, channels=values.shape[1], seed=SEED)
        model.fit(prepared.inputs(train), prepared.targets(train), prepared.inputs(val),
                  prepared.targets(val))
        return np.asarray(model.predict(prepared.inputs(prepared.origins("test"))), dtype=np.float64)

    def test_no_model_answers_otherwise_for_a_window_when_the_rows_after_it_change(self):
        models = (("example", agentjob.EXAMPLE_MODEL), ("least-squares", LINEAR),
                  ("overlap", OVERLAP), ("memory", MEMORY), ("snoop", SNOOP))
        for name, text in models:
            with self.subTest(name):
                first = self.streamed(text, self.values, f"{name}-as-it-is")
                second = self.streamed(text, self.changed, f"{name}-changed")
                np.testing.assert_array_equal(first[self.before], second[self.before])
                # The change did reach the windows after the cut: the check compares something.
                self.assertFalse(np.array_equal(first[~self.before], second[~self.before]))

    def test_the_check_sees_a_model_that_reads_ahead_when_it_is_given_every_window_at_once(self):
        first = self.in_one_batch(OVERLAP, self.values, "overlap-as-it-is")
        second = self.in_one_batch(OVERLAP, self.changed, "overlap-changed")
        self.assertFalse(np.array_equal(first[self.before], second[self.before]))
        honest = [self.in_one_batch(agentjob.EXAMPLE_MODEL, values, f"example-{i}")
                  for i, values in enumerate((self.values, self.changed))]
        np.testing.assert_array_equal(honest[0][self.before], honest[1][self.before])


if __name__ == "__main__":
    unittest.main()
