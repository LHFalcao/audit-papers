"""Migrations over a database that holds records, in the order the main one met them (tests-suite-O2).

A database is migrated up to 012 alone, as the main one is before the manuscript, and rows are
written through the code. Applying the rest must keep every row and the audit chain as they
were, put the new guards over the old rows, and refuse a migration that was edited after it
was applied. The same rows must also survive the files applied one release at a time, from
009: 010 and 011, then 012, then 013 on.

STATUS: run on SQLite. The PostgreSQL migrations are not run here.
"""
import shutil
import sqlite3
import unittest
from pathlib import Path
from unittest import mock

from _runs import a_run
from _util import BUNDLE, HUMAN, PROTOCOL_SHA, agent, temp_home, tool
from test_claim_kind import database_before, pending_from

from auditpapers import approvals, audit, store
from auditpapers import db as db_module
from auditpapers.db import SQL_DIR, Database


def snapshot(db) -> dict[str, list[dict]]:
    tables = [row["name"] for row in db.query(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
        "AND name <> 'schema_migration' ORDER BY name")]
    return {table: db.query(f"SELECT * FROM {table} ORDER BY rowid") for table in tables}  # nosec B608


class UpToTheManuscript(unittest.TestCase):
    def setUp(self):
        self.home = temp_home()
        self.addCleanup(self.home.cleanup)
        self.db = database_before(Path(self.home.name) / "main.sqlite", "013")
        self.addCleanup(self.db.close)
        db = self.db
        self.project = store.ensure_project(db, "alpha", HUMAN)
        self.ended = a_run(db, self.project, plan_key="run-abc")
        self.claim = store.insert(db, "claim", {"project_id": self.project, "experiment_id": None,
                                                "text": "Linear wins.", "kind": "reproduction"}, tool())
        store.insert(db, "observation", {"project_id": self.project, "text": "seen", "observed_at": "t"}, tool())
        self.approval = approvals.request(db, project_id=self.project, gate=3, action="run_experiment",
                                          subject_type="experiment", subject_id="exp_x", bundle=BUNDLE,
                                          max_budget_usd=5.0, protocol_sha256=PROTOCOL_SHA,
                                          prov=agent("agent:planner"))
        approvals.decide(db, self.approval, verdict="approved", prov=HUMAN, review_seconds=60, rationale="ok")

    def test_the_rest_applies_in_order_and_keeps_every_row(self):
        self.assertIsNone(self.db.one("SELECT name FROM sqlite_master WHERE name = 'manuscript'"))
        before = snapshot(self.db)
        self.assertEqual(self.db.migrate(), pending_from("013"))
        after = snapshot(self.db)
        for table, rows in before.items():
            with self.subTest(table=table):
                self.assertEqual(after[table], rows)
        for table in set(after) - set(before):
            with self.subTest(new=table):
                self.assertEqual(after[table], [])
        self.assertIn("manuscript", after)
        self.assertEqual(audit.verify(self.db), (True, None))
        self.assertEqual(self.db.one("PRAGMA integrity_check")["integrity_check"], "ok")
        self.assertEqual(self.db.migrate(), [])

    def test_the_new_guards_hold_over_the_old_rows(self):
        self.db.migrate()
        for statement, row_id in (
            ("UPDATE run SET status = 'running' WHERE id = ?", self.ended),
            ("UPDATE approval SET state = 'waiting' WHERE id = ?", self.approval),
            ("UPDATE claim SET text = 'Linear loses.' WHERE id = ?", self.claim),
            ("DELETE FROM run WHERE id = ?", self.ended),
        ):
            with self.subTest(statement=statement), self.assertRaises(sqlite3.IntegrityError):
                self.db.execute(statement, (row_id,))
        self.assertEqual(self.db.one("SELECT status FROM run WHERE id = ?", (self.ended,))["status"], "completed")

    def test_a_migration_edited_after_it_was_applied_is_refused(self):
        sql = Path(self.home.name) / "sql-edited"
        shutil.copytree(SQL_DIR, sql)
        for item in [sql, *sql.rglob("*")]:
            item.chmod(item.stat().st_mode | 0o200)
        edited = sql / "core" / "012_run_plan_key.sql"
        edited.write_text(edited.read_text(encoding="utf-8") + "\n-- edited\n", encoding="utf-8")
        with mock.patch.object(db_module, "SQL_DIR", sql), \
                self.assertRaisesRegex(RuntimeError, "core/012_run_plan_key.sql changed after it was applied"):
            self.db.migrate()
        self.assertIsNone(self.db.one("SELECT name FROM schema_migration WHERE name LIKE '%013%'"))
        self.assertFalse(self.db._conn.in_transaction)
        self.assertEqual(self.db.migrate(), pending_from("013"))


def migrate_below(db: Database, home: Path, stop: str) -> list[str]:
    """Apply the files numbered below ``stop`` that are not applied yet, in migrate's order."""
    sql = home / f"sql-below-{stop}"
    for dialect in ("core", "sqlite"):
        (sql / dialect).mkdir(parents=True, exist_ok=True)
        for file in (SQL_DIR / dialect).glob("*.sql"):
            if file.name[:3] < stop:
                shutil.copyfile(file, sql / dialect / file.name)
    with mock.patch.object(db_module, "SQL_DIR", sql):
        return db.migrate()


class StepByStep(unittest.TestCase):
    # The main database met the migrations as they were released: 010 and 011 together, then
    # 012, then 013 and 014. Each step must apply its own files only and keep every row.
    STEPS = (("010", "012"), ("012", "013"), ("013", "999"))

    def test_each_release_applies_its_own_files_over_the_rows_written_before(self):
        with temp_home() as home:
            home = Path(home)
            db = database_before(home / "main.sqlite", "010")
            self.addCleanup(db.close)
            project = store.ensure_project(db, "alpha", HUMAN)
            store.insert(db, "claim", {"project_id": project, "experiment_id": None, "text": "t"}, tool())
            store.insert(db, "observation", {"project_id": project, "text": "seen", "observed_at": "t"}, tool())
            approval = approvals.request(db, project_id=project, gate=3, action="run_experiment",
                                         subject_type="experiment", subject_id="exp_x", bundle=BUNDLE,
                                         max_budget_usd=5.0, protocol_sha256=PROTOCOL_SHA,
                                         prov=agent("agent:planner"))
            approvals.decide(db, approval, verdict="approved", prov=HUMAN, review_seconds=60, rationale="ok")
            for first, stop in self.STEPS:
                with self.subTest(step=f"{first} to below {stop}"):
                    before = snapshot(db)
                    expected = [name for name in pending_from(first) if name.split("/")[1][:3] < stop]
                    self.assertTrue(expected)
                    self.assertEqual(migrate_below(db, home, stop), expected)
                    after = snapshot(db)
                    for table, rows in before.items():
                        if table == "claim":       # 010 and 011 add kind and cell_id, both empty
                            rows = [dict(row, **{c: None for c in after[table][0].keys() - row.keys()})
                                    for row in rows]
                        self.assertEqual(after[table], rows, table)
                    self.assertEqual(audit.verify(db), (True, None))
                    self.assertEqual(db.one("PRAGMA integrity_check")["integrity_check"], "ok")
            self.assertEqual(db.migrate(), [])
            self.assertEqual(db.one("SELECT state FROM approval WHERE id = ?", (approval,))["state"], "approved")


class TheHelper(unittest.TestCase):
    def test_the_database_before_holds_no_later_migration(self):
        with temp_home() as home:
            db = database_before(Path(home) / "b.sqlite", "010")
            try:
                names = {row["name"] for row in db.query("SELECT name FROM schema_migration")}
                self.assertEqual(names & set(pending_from("010")), set())
                self.assertIn("sqlite/008_lead_guards.sql", names)
                self.assertIsNone(db.one("SELECT name FROM sqlite_master WHERE name = 'claim_kind_immutable'"))
            finally:
                db.close()
        self.assertIsInstance(db, Database)


if __name__ == "__main__":
    unittest.main()
