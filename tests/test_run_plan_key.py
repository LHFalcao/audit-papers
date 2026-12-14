"""ADR-054: a run says which key of the plan it answers; the runs written before do not change.

The migration adds one column. A run written before it has no plan key, keeps every value
it had, and can never be given one afterwards: it was not a run of a plan.
"""
import sqlite3
import unittest
from pathlib import Path

from _runs import a_run
from _util import HUMAN, temp_home, world

from auditpapers import audit, store
from auditpapers.db import SQL_DIR, Database
from auditpapers.hashing import sha256_text_normalized

NEW = ("core/012_run_plan_key.sql", "sqlite/012_run_plan_key_guard.sql")


def database_before(path: Path) -> Database:
    """A database with every migration except the one of the plan key, as the main one is."""
    db = Database(f"sqlite:///{path}")
    db._conn.execute(
        "CREATE TABLE schema_migration (name TEXT PRIMARY KEY, sha256 TEXT NOT NULL, applied_at TEXT NOT NULL)"
    )
    for file in sorted((SQL_DIR / "core").glob("*.sql")) + sorted((SQL_DIR / "sqlite").glob("*.sql")):
        name = f"{file.parent.name}/{file.name}"
        if name in NEW:
            continue
        text = file.read_text(encoding="utf-8")
        db._conn.executescript(text)
        db.execute("INSERT INTO schema_migration (name, sha256, applied_at) VALUES (?, ?, ?)",
                   (name, sha256_text_normalized(text), "2026-12-13T00:00:00Z"))
    return db


def key_of(db, run_id):
    return db.one("SELECT plan_key FROM run WHERE id = ?", (run_id,))["plan_key"]


class PlanKey(unittest.TestCase):
    def test_a_run_names_its_key_of_the_plan_or_none(self):
        db, a, _ = world()
        self.assertEqual(key_of(db, a_run(db, a, plan_key="run-abc")), "run-abc")
        self.assertIsNone(key_of(db, a_run(db, a)))
        with self.assertRaises(sqlite3.IntegrityError):
            a_run(db, a, plan_key="")

    def test_two_runs_may_answer_the_same_key(self):
        # A failed run is tried once more: the second attempt has the key of the first.
        db, a, _ = world()
        first, second = a_run(db, a, plan_key="run-abc", status="failed"), a_run(db, a, plan_key="run-abc")
        self.assertEqual((key_of(db, first), key_of(db, second)), ("run-abc", "run-abc"))

    def test_the_key_is_never_changed_and_the_status_still_is(self):
        db, a, _ = world()
        without, with_key = a_run(db, a, status="running"), a_run(db, a, plan_key="run-abc", status="running")
        for run_id, key in ((without, "run-abc"), (with_key, "run-xyz"), (with_key, None)):
            with self.subTest(run=run_id, key=key), self.assertRaises(sqlite3.DatabaseError):
                db.execute("UPDATE run SET plan_key = ? WHERE id = ?", (key, run_id))
        db.execute("UPDATE run SET status = 'completed' WHERE id = ?", (with_key,))
        self.assertEqual(db.one("SELECT status, plan_key FROM run WHERE id = ?", (with_key,)),
                         {"status": "completed", "plan_key": "run-abc"})

    def test_the_two_dialects_have_the_same_migration(self):
        names = {folder: sorted(file.name for file in (SQL_DIR / folder).glob("012_*.sql"))
                 for folder in ("core", "sqlite", "postgres")}
        self.assertEqual(names, {"core": ["012_run_plan_key.sql"], "sqlite": ["012_run_plan_key_guard.sql"],
                                 "postgres": ["012_run_plan_key_guard.sql"]})
        guard = (SQL_DIR / "postgres" / "012_run_plan_key_guard.sql").read_text(encoding="utf-8")
        self.assertIn("run_plan_key_immutable", guard)
        self.assertIn("BEFORE UPDATE OF plan_key", guard)


class MigrationOverExistingRuns(unittest.TestCase):
    def test_runs_written_before_keep_every_value_and_get_no_plan_key(self):
        with temp_home() as home:
            db = database_before(Path(home) / "before.sqlite")
            project = store.ensure_project(db, "alpha", HUMAN)
            ids = [a_run(db, project), a_run(db, project, status="failed")]
            before = db.query("SELECT * FROM run ORDER BY id")
            self.assertNotIn("plan_key", before[0])
            log_before = db.query("SELECT * FROM audit_log ORDER BY seq")

            self.assertEqual(db.migrate(), list(NEW))

            after = db.query("SELECT * FROM run ORDER BY id")
            self.assertEqual([row.pop("plan_key") for row in after], [None, None])
            self.assertEqual(after, before)
            self.assertEqual(db.query("SELECT * FROM audit_log ORDER BY seq"), log_before)
            self.assertEqual(audit.verify(db), (True, None))
            self.assertEqual(db.one("PRAGMA integrity_check")["integrity_check"], "ok")
            self.assertEqual(db.migrate(), [])
            with self.assertRaises(sqlite3.DatabaseError):
                db.execute("UPDATE run SET plan_key = 'run-abc' WHERE id = ?", (ids[0],))
            self.assertEqual(key_of(db, a_run(db, project, plan_key="run-abc")), "run-abc")
            db.close()


if __name__ == "__main__":
    unittest.main()
