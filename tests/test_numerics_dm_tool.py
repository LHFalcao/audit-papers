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


if __name__ == "__main__":
    unittest.main()
