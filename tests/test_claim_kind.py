"""ADR-038: a claim says what kind it is, and the claims written before do not change.

The migration adds one column. A claim written before it has no kind, keeps every value
it had, and can never be given a kind afterwards: the owner approved those claims as
they are.
"""
import sqlite3
import unittest
from pathlib import Path

from _util import HUMAN, temp_home, tool, world

from auditpapers import audit, store
from auditpapers.db import SQL_DIR, Database
from auditpapers.hashing import sha256_text_normalized

NEW = ("core/010_claim_kind.sql", "sqlite/010_claim_kind_guard.sql")


def database_before(path: Path) -> Database:
    """A database with every migration except the ones of ADR-038, as the main one was."""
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
                   (name, sha256_text_normalized(text), "2026-12-07T00:00:00Z"))
    return db


def claim(db, project, **more) -> str:
    return store.insert(db, "claim", {"project_id": project, "experiment_id": None, "text": "t", **more}, tool())


class ClaimKind(unittest.TestCase):
    def test_a_claim_without_a_kind_is_still_written(self):
        db, a, _ = world()
        self.assertIsNone(db.one("SELECT kind FROM claim WHERE id = ?", (claim(db, a),))["kind"])

    def test_the_two_kinds_are_accepted_and_nothing_else(self):
        db, a, _ = world()
        for kind in ("reproduction", "mechanism"):
            row = db.one("SELECT kind FROM claim WHERE id = ?", (claim(db, a, kind=kind),))
            self.assertEqual(row["kind"], kind)
        for kind in ("", "Reproduction", "ablation"):
            with self.subTest(kind=kind), self.assertRaises(sqlite3.IntegrityError):
                claim(db, a, kind=kind)

    def test_the_kind_is_never_changed_and_the_assessment_still_is(self):
        db, a, _ = world()
        without, with_kind = claim(db, a), claim(db, a, kind="reproduction")
        for claim_id, kind in ((without, "mechanism"), (with_kind, "mechanism"), (with_kind, None)):
            with self.subTest(claim=claim_id, kind=kind), self.assertRaises(sqlite3.DatabaseError):
                db.execute("UPDATE claim SET kind = ? WHERE id = ?", (kind, claim_id))
        db.execute("UPDATE claim SET assessment = 'weak' WHERE id = ?", (with_kind,))
        self.assertEqual(db.one("SELECT assessment, kind FROM claim WHERE id = ?", (with_kind,)),
                         {"assessment": "weak", "kind": "reproduction"})


class MigrationOverExistingClaims(unittest.TestCase):
    def test_claims_written_before_keep_every_value_and_get_no_kind(self):
        with temp_home() as home:
            db = database_before(Path(home) / "before.sqlite")
            project = store.ensure_project(db, "alpha", HUMAN)
            ids = [claim(db, project), claim(db, project)]
            db.execute("UPDATE claim SET assessment = 'weak' WHERE id = ?", (ids[1],))
            before = db.query("SELECT * FROM claim ORDER BY id")
            self.assertNotIn("kind", before[0])
            log_before = db.query("SELECT * FROM audit_log ORDER BY seq")

            self.assertEqual(db.migrate(), list(NEW))

            after = db.query("SELECT * FROM claim ORDER BY id")
            self.assertEqual([row.pop("kind") for row in after], [None, None])
            self.assertEqual(after, before)
            self.assertEqual(db.query("SELECT * FROM audit_log ORDER BY seq"), log_before)
            self.assertEqual(audit.verify(db), (True, None))
            self.assertEqual(db.one("PRAGMA integrity_check")["integrity_check"], "ok")
            self.assertEqual(db.migrate(), [])
            with self.assertRaises(sqlite3.DatabaseError):
                db.execute("UPDATE claim SET kind = 'reproduction' WHERE id = ?", (ids[0],))
            db.close()


if __name__ == "__main__":
    unittest.main()
