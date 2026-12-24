"""The agents' `stats_dm` tool on two runs whose losses differ by a constant (numerics-P6).

Such a pair has no variance to test against. Before the fix, rounding decided whether the
test printed p = 0 or raised an ArithmeticError, which the tool does not catch: the agent
was told the tool had failed and to leave the item for the owner. The test does not apply,
and the answer must say so.
"""
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from _util import HUMAN, memory_db, temp_home

from auditpapers import answers, store
from auditpapers.tools import Session, experiment


def _table(errors: np.ndarray) -> pd.DataFrame:
    """A prediction table of one channel and one step per origin, with the given errors."""
    origins = np.arange(500, 500 + len(errors))
    return pd.DataFrame({"t0": origins, "step": 0, "channel": "OT", "y_true": 0.0, "y_pred": errors})


class ConstantDifference(unittest.TestCase):
    def setUp(self):
        self._home = temp_home()
        self.addCleanup(self._home.cleanup)
        self.db = memory_db()
        self.project = store.ensure_project(self.db, "alpha", HUMAN)
        self.calls = 0

    def ask(self, tables: dict) -> dict:
        def predictions(session, run_id):
            return tables[run_id], f"art_{run_id}", {"horizon": 1}

        session = Session(db=self.db, home=Path(self._home.name), project_id=self.project,
                          role="agent:programmer", session_id="ses_numerics", run_ref="run_numerics")
        self.calls += 1
        with mock.patch.object(experiment, "_predictions", predictions):
            answer = experiment.register().call(session, "stats_dm", {"run_a": "run_a", "run_b": "run_b"},
                                                f"call_{self.calls}")
        self.assertTrue(answers.is_answer(answer), answer)
        return answer

    def test_a_constant_difference_is_refused_as_a_test_that_does_not_apply(self):
        # The same error at every origin: the loss of each origin is the same constant.
        for constant in (1.0, 0.1, 0.3):
            with self.subTest(constant=constant):
                answer = self.ask({"run_a": _table(np.full(60, np.sqrt(constant))), "run_b": _table(np.zeros(60))})
                self.assertEqual(answer["status"], "refused", answer)
                self.assertEqual(answer["summary"], "The test could not be computed.")
                self.assertIn("constant", answer["refusal"]["cause"])
                self.assertIn("does not apply", answer["refusal"]["stop"])
                self.assertNotIn("fault of the tool", answer["refusal"]["stop"])


HERE = {"horizon": 2, "dataset_id": "dat_1"}                        # a run made here
ELSEWHERE = {"job": {"horizon": 2, "cell": {"horizon": 2}}, "job_key": "k", "dataset_id": "dat_1"}


class WhatIsPaired(unittest.TestCase):
    """Sweep S-020 and S-021: the horizon is the one each run recorded, wherever its configuration keeps it,
    and two runs of two datasets are not a pair, whatever their forecast origins."""

    def setUp(self):
        self._home = temp_home()
        self.addCleanup(self._home.cleanup)
        self.db = memory_db()
        self.project = store.ensure_project(self.db, "alpha", HUMAN)
        rng = np.random.default_rng(3)
        self.tables = {"run_a": _table(rng.normal(size=80)), "run_b": _table(rng.normal(size=80))}
        self.calls = 0

    def ask(self, config_a: dict, config_b: dict, **arguments) -> dict:
        configs = {"run_a": config_a, "run_b": config_b}

        def predictions(session, run_id):
            return self.tables[run_id], f"art_{run_id}", configs[run_id]

        session = Session(db=self.db, home=Path(self._home.name), project_id=self.project,
                          role="agent:programmer", session_id="ses_pairs", run_ref="run_pairs")
        self.calls += 1
        with mock.patch.object(experiment, "_predictions", predictions):
            return experiment.register().call(session, "stats_dm", {"run_a": "run_a", "run_b": "run_b", **arguments},
                                              f"call_{self.calls}")


    def test_a_run_trained_elsewhere_is_compared_at_the_horizon_of_its_job_in_either_order(self):
        for first, second in ((HERE, ELSEWHERE), (ELSEWHERE, HERE),
                              (ELSEWHERE, ELSEWHERE)):
            answer = self.ask(first, second)
            self.assertEqual(answer["status"], "ok", answer)
            self.assertEqual(answer["data"]["test"]["h"], 2)

    def test_a_horizon_given_by_the_agent_that_is_not_the_recorded_one_is_refused(self):
        self.assertEqual(self.ask(ELSEWHERE, ELSEWHERE, horizon=2)["status"], "ok")
        for first, second in ((ELSEWHERE, ELSEWHERE), (HERE, ELSEWHERE), (HERE, HERE)):
            answer = self.ask(first, second, horizon=1)
            self.assertEqual(answer["status"], "refused", answer)
            self.assertIn("recorded", answer["refusal"]["cause"])

    def test_runs_of_two_horizons_or_of_none_are_refused(self):
        other = {"job": {"horizon": 4, "cell": {"horizon": 4}}, "dataset_id": "dat_1"}
        self.assertEqual(self.ask(HERE, other)["status"], "refused")
        self.assertEqual(self.ask(other, HERE)["status"], "refused")
        self.assertEqual(self.ask({"dataset_id": "dat_1"}, {"dataset_id": "dat_1"}, horizon=2)["status"], "refused")

    def test_runs_of_two_datasets_are_not_a_pair(self):
        answer = self.ask(HERE, {**HERE, "dataset_id": "dat_2"})
        self.assertEqual(answer["status"], "refused", answer)
        self.assertIn("dataset", answer["summary"])


if __name__ == "__main__":
    unittest.main()
