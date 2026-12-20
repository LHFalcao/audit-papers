"""SQLite's REPLACE meets the delete guards (h1-schema-P4).

REPLACE, and INSERT OR REPLACE, resolve a conflict by deleting the row in the way. SQLite fires
the DELETE triggers of that implied delete only when ``recursive_triggers`` is on, and the
setting belongs to the connection. Without it, one statement rewrites an approved decision, a
metric or the audit log behind every append-only guard, and ``audit verify`` stays intact.
"""
import re
import sqlite3
import unittest
from pathlib import Path

from _util import BUNDLE, HUMAN, PROTOCOL_SHA, agent, memory_db, temp_home, tool, world

from auditpapers import approvals, audit, lessons, store
from auditpapers.db import Database


def delete_guards(db) -> dict[str, str]:
    """Each table with a BEFORE DELETE trigger, and the message that trigger raises."""
    guards = {}
    for row in db.query("SELECT tbl_name, sql FROM sqlite_master WHERE type = 'trigger'"):
        head, _, body = row["sql"].partition("BEGIN")
        if re.search(r"\bBEFORE\s+DELETE\s+ON\b", head, re.IGNORECASE):
            guards[row["tbl_name"]] = re.search(r"RAISE\(ABORT,\s*'([^']*)'\)", body).group(1)
    return guards


def dummy_value(declared: str):
    declared = (declared or "").upper()
    return 1 if any(word in declared for word in ("INT", "REAL", "NUM")) else "x"


class Replace(unittest.TestCase):
    def test_every_connection_fires_the_delete_guards_of_a_replace(self):
        with temp_home() as home:
            for url in ("sqlite:///:memory:", f"sqlite:///{Path(home) / 'a.sqlite'}"):
                db = Database(url)
                with self.subTest(url=url):
                    self.assertEqual(db.one("PRAGMA recursive_triggers")["recursive_triggers"], 1)
                    self.assertEqual(db.one("PRAGMA foreign_keys")["foreign_keys"], 1)
                db.close()

    def test_every_table_with_a_delete_guard_refuses_a_replace(self):
        # One row per guarded table, written around every other rule: only the delete guard is
        # under test here, so the triggers that check what a row may hold are set aside.
        db = memory_db()
        guards = delete_guards(db)
        self.assertGreater(len(guards), 40)
        for row in db.query("SELECT name, sql FROM sqlite_master WHERE type = 'trigger'"):
            if not re.search(r"\bBEFORE\s+DELETE\s+ON\b", row["sql"].partition("BEGIN")[0], re.IGNORECASE):
                db.execute(f"DROP TRIGGER {row['name']}")
        db.execute("PRAGMA foreign_keys = OFF")
        db.execute("PRAGMA ignore_check_constraints = ON")
        for table in guards:
            columns = [c for c in db.query(f"PRAGMA table_info({table})") if c["notnull"] or c["pk"]]
            names = ", ".join(c["name"] for c in columns)
            db.execute(f"INSERT INTO {table} ({names}) VALUES ({', '.join('?' for _ in columns)})",
                       [dummy_value(c["type"]) for c in columns])
        for table, message in sorted(guards.items()):
            with self.subTest(table=table):
                with self.assertRaisesRegex(sqlite3.IntegrityError, re.escape(message)):
                    db.execute(f"REPLACE INTO {table} SELECT * FROM {table}")
                self.assertEqual(db.one(f"SELECT COUNT(*) AS n FROM {table}")["n"], 1)
        db.close()


class TheCasesOfTheReview(unittest.TestCase):
    """What one statement did before: each is refused now, and the record is as it was."""

    def setUp(self):
        self.db, self.alpha, _ = world()

    def ask(self, bundle=BUNDLE):
        return approvals.request(self.db, project_id=self.alpha, gate=3, action="run_experiment",
                                 subject_type="experiment", subject_id="exp_x", bundle=bundle, max_budget_usd=5.0,
                                 protocol_sha256=PROTOCOL_SHA, prov=agent("agent:planner"))

    def test_a_rejection_is_not_turned_into_an_approval(self):
        approval_id = self.ask()
        decision_id = approvals.decide(self.db, approval_id, verdict="rejected", prov=HUMAN, review_seconds=5.0)
        row = self.db.one("SELECT * FROM decision WHERE id = ?", (decision_id,))
        columns = ", ".join(row)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "decision is append-only"):
            self.db.execute(f"REPLACE INTO decision ({columns}) VALUES ({', '.join('?' for _ in row)})",
                            [*({**row, "verdict": "approved"}).values()])
        self.assertEqual(self.db.one("SELECT verdict FROM decision WHERE id = ?", (decision_id,))["verdict"],
                         "rejected")
        self.assertEqual(audit.verify(self.db), (True, None))

    def test_an_upsert_does_not_erase_an_approval_through_its_key(self):
        approved = self.ask()
        approvals.decide(self.db, approved, verdict="approved", prov=HUMAN, review_seconds=5.0)
        row = self.db.one("SELECT * FROM approval WHERE id = ?", (approved,))
        fresh = {**row, "id": "apr_fresh", "state": "waiting", "decided_by": None, "decided_at": None,
                 "review_seconds": None, "state_reason": None}
        with self.assertRaisesRegex(sqlite3.IntegrityError, "approval cannot be deleted"):
            self.db.execute(f"INSERT OR REPLACE INTO approval ({', '.join(fresh)}) "
                            f"VALUES ({', '.join('?' for _ in fresh)})", list(fresh.values()))
        self.assertEqual(approvals.get(self.db, approved)["state"], "approved")
        self.assertIsNone(self.db.one("SELECT id FROM approval WHERE id = 'apr_fresh'"))

    def test_a_tombstone_and_the_log_are_not_rewritten(self):
        evidence = [{"type": "claim", "id": store.insert(self.db, "claim", {"project_id": self.alpha, "text": "c"},
                                                         tool())}]
        lesson_id = lessons.propose(self.db, scope="project", project_id=self.alpha, text="Fit the scaler on all rows.",
                                    conditions="always", evidence=evidence, prov=tool(name="tool:lessons"))
        lessons.decide(self.db, lesson_id, "rejected", HUMAN, "leaks the test set")
        stone = self.db.one("SELECT * FROM lesson_tombstone WHERE lesson_id = ?", (lesson_id,))
        with self.assertRaisesRegex(sqlite3.IntegrityError, "lesson_tombstone is append-only"):
            self.db.execute("REPLACE INTO lesson_tombstone (fingerprint, scope_key, lesson_id, tokens_json, actor, "
                            "source, run_ref, created_at) VALUES (?, ?, ?, '[]', ?, ?, ?, ?)",
                            (stone["fingerprint"], stone["scope_key"], lesson_id, stone["actor"], stone["source"],
                             stone["run_ref"], stone["created_at"]))
        first = self.db.one("SELECT * FROM audit_log ORDER BY seq LIMIT 1")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "audit_log is append-only"):
            self.db.execute(f"REPLACE INTO audit_log ({', '.join(first)}) VALUES ({', '.join('?' for _ in first)})",
                            [*({**first, "action": "nothing happened"}).values()])
        with self.assertRaises(lessons.RejectedLesson):
            lessons.propose(self.db, scope="project", project_id=self.alpha, text="Fit the scaler on all rows.",
                            conditions="always", evidence=evidence, prov=tool(name="tool:lessons"))
        self.assertEqual(audit.verify(self.db), (True, None))


if __name__ == "__main__":
    unittest.main()
