"""One local run, as the pilot makes it: what is left when a run fails, and the plan key."""

import dataclasses
import json
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from _util import DRAFT_PROTOCOL_DIR, ROOT, SMOKE, memory_db, temp_home

from auditpapers import audit, design, localrun, pilot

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
        # Sweep S-079: the row named the file by its full path, the account's folders included.
        kept = self.db.one("SELECT payload_uri FROM quarantine_item")["payload_uri"]
        self.assertTrue(kept.startswith("quarantine/"), kept)
        self.assertTrue((Path(self.home) / kept).is_file())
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

    def test_a_run_that_fails_after_its_numbers_were_computed_leaves_no_metric_behind(self):
        """Sweep S-012: the metric rows were written before the manifest and the leak check, so a run that
        failed there kept them as current, and readers that do not ask the run's status counted them."""
        def breaks(*args, **kwargs):
            raise RuntimeError("the leak check broke")

        with mock.patch.object(localrun.leakage, "check_predictions", breaks), \
                self.assertRaisesRegex(RuntimeError, "the leak check broke"):
            _pilot(self.home, self.db)
        self.assertEqual(self.db.one("SELECT status FROM run")["status"], "failed")
        self.assertEqual((self.count("run"), self.count("metric"), self.count("artifact")), (1, 0, 0))
        self.assertEqual(audit.verify(self.db), (True, None))

    def test_a_table_changed_while_it_is_read_fails_the_run_and_leaves_no_metric(self):
        """Final review R-0696: the check hashed the file twice before reading it, so a table changed
        during the read was scored all the same."""
        real = localrun.read_table

        def read_then_change(path):
            frame = real(path)
            with open(path, "ab") as handle:
                handle.write(b"changed")
            return frame

        with mock.patch.object(localrun, "read_table", read_then_change), \
                self.assertRaisesRegex(pilot.PilotError, "changed between write and read"):
            _pilot(self.home, self.db)
        self.assertEqual(self.db.one("SELECT status FROM run")["status"], "failed")
        self.assertEqual(self.count("metric"), 0)

    def test_a_run_whose_end_cannot_be_written_keeps_no_metric_either(self):
        """Review of the sweep's fixes, R-05: the metrics and the 'completed' status were two transactions,
        so a busy database between them left a run for ever 'running' with current metrics."""
        real = localrun.end_run

        def busy_at_the_end(db, run_id, status, **more):
            if status == "completed":
                raise RuntimeError("the database is busy")
            return real(db, run_id, status, **more)

        with mock.patch.object(localrun, "end_run", busy_at_the_end), \
                self.assertRaisesRegex(RuntimeError, "the database is busy"):
            _pilot(self.home, self.db)
        self.assertEqual(self.db.one("SELECT status FROM run")["status"], "failed")
        self.assertEqual((self.count("run"), self.count("metric"), self.count("artifact")), (1, 0, 0))

    def failed_because(self):
        row = self.db.one("SELECT subject_id, details_json FROM audit_log WHERE action = 'run:failed'")
        self.assertEqual(row["subject_id"], self.db.one("SELECT id FROM run")["id"])
        return json.loads(row["details_json"]).get("reason")

    def test_why_a_run_failed_is_kept_in_the_database(self):
        # executors-G6: once the terminal is closed, the audit entry of the failed run still says why.
        with mock.patch.object(pilot, "repeat_last", _breaks), self.assertRaises(ValueError):
            _pilot(self.home, self.db)
        self.assertEqual(self.failed_because(), "ValueError: the model broke")
        self.assertEqual(audit.verify(self.db), (True, None))

    def test_an_interrupted_run_says_it_was_interrupted(self):
        with mock.patch.object(pilot, "repeat_last", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            _pilot(self.home, self.db)
        self.assertEqual(self.db.one("SELECT status FROM run")["status"], "failed")
        self.assertEqual(self.failed_because(), "interrupted (KeyboardInterrupt)")

    def test_a_long_reason_is_kept_as_words_not_only_as_a_hash(self):
        # The audit log turns a text longer than it keeps into a hash: the reason is cut to fit, and readable.
        long = "the model broke " + "x" * 600
        with mock.patch.object(pilot, "repeat_last", side_effect=ValueError(long)), self.assertRaises(ValueError):
            _pilot(self.home, self.db)
        said = self.failed_because()
        self.assertIsInstance(said, str)
        self.assertTrue(said.startswith("ValueError: the model broke x"))
        self.assertLessEqual(len(said), localrun.REASON_CHARS)

    def test_a_secret_the_cut_falls_in_is_redacted_before_the_reason_is_cut(self):
        # security/redact.py: cut first, the beginning of a key is no longer a key, and it stays as words.
        key = "sk-ant-" + "MADEUP0123456789" * 2                  # a made-up value of a shape the log redacts
        for kept_of_the_key in (1, 12, len(key) - 1):
            with self.subTest(kept_of_the_key=kept_of_the_key):
                error = ValueError("x" * (localrun.REASON_CHARS - len("ValueError:  ") - kept_of_the_key) + " " + key)
                said = localrun.reason(error)
                self.assertNotIn("sk-", said)
                self.assertNotIn("MADEUP", said)
                self.assertLessEqual(len(said), localrun.REASON_CHARS)
                self.assertEqual(audit._minimize(said), said)    # the audit log keeps it as it is, as words
        # A cut inside the mark of a redaction, after the name of a credential: the log would mark the
        # half again, longer than it keeps as words, and keep a hash. The half mark is dropped.
        name = "pass" + "word="                           # put together here: no line has the shape
        named = "x" * (localrun.REASON_CHARS - len("ValueError:  " + name) - 6) + " " + name + "MadeUpPassw0rd"
        said = localrun.reason(ValueError(named))
        self.assertTrue(said.endswith("x " + name), said[-30:])
        self.assertEqual(audit._minimize(said), said)
        whole = localrun.reason(ValueError("the model broke, key " + key))
        self.assertEqual(whole, "ValueError: the model broke, key [REDACTED:anthropic_key]")

    def test_the_audit_entry_of_a_failed_run_holds_no_part_of_such_a_secret(self):
        key = "sk-ant-" + "MADEUP0123456789" * 2
        long = "x" * (localrun.REASON_CHARS - len("ValueError:  ") - 12) + " " + key
        with mock.patch.object(pilot, "repeat_last", side_effect=ValueError(long)), self.assertRaises(ValueError):
            _pilot(self.home, self.db)
        self.assertTrue(self.failed_because().startswith("ValueError: xxx"))
        logged = self.db.one("SELECT details_json FROM audit_log WHERE action = 'run:failed'")["details_json"]
        self.assertNotIn("sk-", logged)
        self.assertNotIn("MADEUP", logged)


class TheScale(unittest.TestCase):
    def test_a_run_whose_metrics_would_be_labelled_with_another_scale_is_not_made(self):
        # conclusions-P9: the metrics are computed on the standardized table; another label would only
        # relabel those numbers. Nothing is written for such a run.
        real = localrun.execute

        def relabelled(db, setting, **said):
            return real(db, dataclasses.replace(setting, metric_scale="original"), **said)

        db = memory_db()
        with temp_home() as home, mock.patch.object(pilot.localrun, "execute", relabelled), \
                self.assertRaisesRegex(pilot.PilotError, "computed on the standardized series.*'original'"):
            _pilot(home, db)
        self.assertEqual((db.one("SELECT COUNT(*) AS n FROM run")["n"], db.one("SELECT COUNT(*) AS n FROM metric")["n"]),
                         (0, 0))

    def test_the_scale_written_is_the_one_computed_on(self):
        db = memory_db()
        with temp_home() as home:
            _pilot(home, db)
        self.assertEqual({row["scale"] for row in db.query("SELECT scale FROM metric")}, {localrun.SCALE})
        self.assertEqual(design.SCALE, localrun.SCALE)      # the one scale a study may ask for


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
