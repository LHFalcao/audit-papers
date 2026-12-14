"""One local run, as the pilot makes it: what is left when a run fails, and the plan key."""

import unittest
from unittest import mock

import numpy as np
from _util import DRAFT_PROTOCOL_DIR, ROOT, SMOKE, memory_db, temp_home

from auditpapers import audit, localrun, pilot

_CODE_STATE = None


def _pilot(home, db):
    """The smoke pilot on synthetic data. The source tree is hashed once per test session."""
    global _CODE_STATE
    if _CODE_STATE is None:
        _CODE_STATE = pilot.code_state(ROOT)
    with mock.patch.object(pilot, "code_state", lambda repo_root=None: dict(_CODE_STATE)):
        return pilot.run_pilot(db, DRAFT_PROTOCOL_DIR, home, data="synthetic", overrides=dict(SMOKE),
                               synthetic_rows=1000, repo_root=ROOT)


def _with_a_nan(x, horizon):
    out = np.repeat(x[:, -1:, :], horizon, axis=1).astype(float)
    out[0, 0, 0] = np.nan
    return out


def _breaks(x, horizon):
    raise ValueError("the model broke")


class AFailedRun(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.home = self._tmp.name
        self.db = memory_db()

    def count(self, table):
        return self.db.one(f"SELECT COUNT(*) AS n FROM {table}")["n"]

    def test_a_table_that_fails_its_contract_is_quarantined_and_the_run_is_kept_as_failed(self):
        with mock.patch.object(pilot, "repeat_last", _with_a_nan), \
                self.assertRaisesRegex(pilot.PilotError, "failed their contract and were quarantined"):
            _pilot(self.home, self.db)
        run = self.db.one("SELECT status, finished_at FROM run")
        self.assertEqual(run["status"], "failed")
        self.assertIsNotNone(run["finished_at"])
        self.assertEqual((self.count("run"), self.count("quarantine_item")), (1, 1))
        self.assertEqual((self.count("metric"), self.count("artifact"), self.count("claim")), (0, 0, 0))
        actions = [row["action"] for row in self.db.query("SELECT action FROM audit_log ORDER BY seq")]
        self.assertEqual(actions[-3:], ["insert:run", "insert:quarantine_item", "run:failed"])
        self.assertEqual(audit.verify(self.db), (True, None))

    def test_an_error_of_the_model_goes_on_as_it_is_and_the_run_is_kept_as_failed(self):
        with mock.patch.object(pilot, "repeat_last", _breaks), self.assertRaisesRegex(ValueError, "the model broke"):
            _pilot(self.home, self.db)
        self.assertEqual(self.db.one("SELECT status FROM run")["status"], "failed")
        self.assertEqual((self.count("run"), self.count("quarantine_item"), self.count("metric"),
                          self.count("artifact")), (1, 0, 0, 0))
        self.assertEqual(self.db.one("SELECT action FROM audit_log ORDER BY seq DESC LIMIT 1")["action"],
                         "run:failed")
        self.assertEqual(audit.verify(self.db), (True, None))


class ThePlanKey(unittest.TestCase):
    def test_a_run_carries_the_key_it_is_given_and_a_run_given_none_carries_none(self):
        real = localrun.execute

        def keyed(db, setting, **said):
            return real(db, setting, plan_key="run-abc" if said["model_name"] == "Repeat" else None, **said)

        db = memory_db()
        with temp_home() as home, mock.patch.object(pilot.localrun, "execute", keyed):
            outcome = _pilot(home, db)
        keys = {row["name"]: row["plan_key"] for row in db.query(
            "SELECT model.name AS name, run.plan_key AS plan_key FROM run JOIN model ON model.id = run.model_id")}
        self.assertEqual(keys, {"Repeat": "run-abc", "DLinear": None})
        self.assertEqual(len(outcome.runs), 3)
        self.assertTrue(all(row["status"] == "completed" for row in db.query("SELECT status FROM run")))

    def test_the_pilot_itself_gives_no_key(self):
        db = memory_db()
        with temp_home() as home:
            _pilot(home, db)
        self.assertEqual(db.one("SELECT COUNT(*) AS n FROM run WHERE plan_key IS NOT NULL")["n"], 0)


if __name__ == "__main__":
    unittest.main()
