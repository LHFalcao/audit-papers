"""ADR-038: a claim says what kind it is and which cell it answers; the claims written
before do not change.

Each migration adds one column. A claim written before them has no kind and no cell, keeps
every value it had, and can never be given either afterwards: the owner approved those
claims as they are.
"""
import shutil
import sqlite3
import unittest
from pathlib import Path
from unittest import mock

from _util import HUMAN, temp_home, tool, world

from auditpapers import audit, store
from auditpapers import db as db_module
from auditpapers.db import SQL_DIR, Database

NEW = ("core/010_claim_kind.sql", "core/011_claim_cell.sql",
       "sqlite/010_claim_kind_guard.sql", "sqlite/011_claim_cell_guard.sql")


def pending_from(first: str) -> list[str]:
    """The migrations numbered from ``first`` on, in the order ``Database.migrate`` applies them."""
    files = sorted((SQL_DIR / "core").glob("*.sql")) + sorted((SQL_DIR / "sqlite").glob("*.sql"))
    return [f"{file.parent.name}/{file.name}" for file in files if file.name[:3] >= first]


def database_before(path: Path, first: str = "010") -> Database:
    """A database as the main one was before migration ``first``: the files numbered below it,
    applied by ``Database.migrate`` in its own order, and none of the later ones (tests-suite-P11).
    """
    sql = path.parent / f"sql-before-{first}"
    for dialect in ("core", "sqlite"):
        (sql / dialect).mkdir(parents=True, exist_ok=True)
        for file in (SQL_DIR / dialect).glob("*.sql"):
            if file.name[:3] < first:
                shutil.copyfile(file, sql / dialect / file.name)
    db = Database(f"sqlite:///{path}")
    with mock.patch.object(db_module, "SQL_DIR", sql):
        applied = db.migrate()
    assert not set(applied) & set(pending_from(first)), applied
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


class ClaimCell(unittest.TestCase):
    def test_a_claim_names_its_cell_or_none(self):
        db, a, _ = world()
        row = db.one("SELECT cell_id FROM claim WHERE id = ?", (claim(db, a, cell_id="T2-ETTh1-96-DLinear-MSE"),))
        self.assertEqual(row["cell_id"], "T2-ETTh1-96-DLinear-MSE")
        self.assertIsNone(db.one("SELECT cell_id FROM claim WHERE id = ?", (claim(db, a),))["cell_id"])
        with self.assertRaises(sqlite3.IntegrityError):
            claim(db, a, cell_id="")

    def test_the_cell_is_never_changed(self):
        db, a, _ = world()
        without, with_cell = claim(db, a), claim(db, a, cell_id="c1")
        for claim_id, cell in ((without, "c1"), (with_cell, "c2"), (with_cell, None)):
            with self.subTest(claim=claim_id, cell=cell), self.assertRaises(sqlite3.DatabaseError):
                db.execute("UPDATE claim SET cell_id = ? WHERE id = ?", (cell, claim_id))


class MigrationOverExistingClaims(unittest.TestCase):
    def test_claims_written_before_keep_every_value_and_get_no_kind_and_no_cell(self):
        with temp_home() as home:
            db = database_before(Path(home) / "before.sqlite")
            project = store.ensure_project(db, "alpha", HUMAN)
            ids = [claim(db, project), claim(db, project)]
            db.execute("UPDATE claim SET assessment = 'weak' WHERE id = ?", (ids[1],))
            before = db.query("SELECT * FROM claim ORDER BY id")
            self.assertNotIn("kind", before[0])
            log_before = db.query("SELECT * FROM audit_log ORDER BY seq")

            self.assertIsNone(db.one("SELECT name FROM sqlite_master WHERE name = 'manuscript'"))
            applied = db.migrate()
            # One jump from 009: core 010 onwards, then sqlite 010 onwards, in migrate's order.
            # The step-wise history (010 and 011, then 012, then 013 on) is in test_coretests_history.
            self.assertEqual(applied, pending_from("010"))
            self.assertEqual([name for name in applied if name in NEW], list(NEW))

            after = db.query("SELECT * FROM claim ORDER BY id")
            self.assertEqual([(row.pop("kind"), row.pop("cell_id")) for row in after], [(None, None)] * 2)
            self.assertEqual(after, before)
            self.assertEqual(db.query("SELECT * FROM audit_log ORDER BY seq"), log_before)
            self.assertEqual(audit.verify(db), (True, None))
            self.assertEqual(db.one("PRAGMA integrity_check")["integrity_check"], "ok")
            self.assertEqual(db.migrate(), [])
            self.assertEqual(len(db.query("SELECT name FROM schema_migration")),
                             len(list((SQL_DIR / "core").glob("*.sql"))) + len(list((SQL_DIR / "sqlite").glob("*.sql"))))
            for column in ("kind = 'reproduction'", "cell_id = 'c1'"):
                with self.subTest(column=column), self.assertRaises(sqlite3.DatabaseError):
                    db.execute(f"UPDATE claim SET {column} WHERE id = ?", (ids[0],))
            db.close()


if __name__ == "__main__":
    unittest.main()
