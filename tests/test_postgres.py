"""Exercise the production guards in a disposable schema of an explicit test database.

STATUS: the PostgreSQL test runs only with AUDITPAPERS_TEST_DB_URL; without it, it is skipped,
as it is in the continuous integration, which starts no server. It was run once against a real
server, PostgreSQL 17 in a disposable container on 2026-12-20, and passed; it is not run again
on its own when a migration changes. It checks that every trigger the PostgreSQL migration files
create exists after ``migrate`` (tests-suite-G2), then tries a list of statements; the guards of
the newer tables are checked as present, not yet as firing. The reading of the trigger names
from the files runs everywhere. The charter record of migration 015 has a test of its own here:
a charter is signed in a schema, then its guards are tried.
"""

import math
import os
import re
import unittest
from uuid import uuid4

from _util import temp_home
from test_pilot import _run

from auditpapers.db import SQL_DIR, Database

_TRIGGER = re.compile(r"\bCREATE\s+(?:OR\s+REPLACE\s+)?TRIGGER\s+(\w+)", re.IGNORECASE)


def postgres_triggers() -> dict[str, str]:
    """Every trigger the PostgreSQL migrations create, and the file that creates it.

    No file drops a trigger for good: 003 drops metric_immutable and creates it again from its
    own definition, inside a DO block.
    """
    names: dict[str, str] = {}
    for path in sorted((SQL_DIR / "core").glob("*.sql")) + sorted((SQL_DIR / "postgres").glob("*.sql")):
        text = re.sub(r"--[^\n]*", "", path.read_text(encoding="utf-8"))
        for name in _TRIGGER.findall(text):
            names.setdefault(name, f"{path.parent.name}/{path.name}")
    return names


class PostgresTriggerNames(unittest.TestCase):
    def test_the_names_are_read_from_every_file_of_guards(self):
        files = set(postgres_triggers().values())
        for name in ("002_guards", "004_claim_evidence", "005_literature_guards", "007_agent_call_guards",
                     "008_lead_guards", "013_manuscript_guards", "014_state_guards", "015_charter_guards"):
            with self.subTest(file=name):
                self.assertIn(f"postgres/{name}.sql", files)
        self.assertIn("audit_log_append_only", postgres_triggers())
        self.assertEqual(postgres_triggers()["metric_immutable"], "postgres/002_guards.sql")


@unittest.skipUnless(os.environ.get("AUDITPAPERS_TEST_DB_URL"), "no PostgreSQL test URL")
class PostgresStorage(unittest.TestCase):
    def test_migrations_guards_and_metric_precision(self):
        from psycopg.errors import RaiseException
        from psycopg.sql import SQL, Identifier

        db = Database(os.environ["AUDITPAPERS_TEST_DB_URL"])
        self.addCleanup(db.close)
        self.assertEqual(db.dialect, "postgres")
        schema_name = "audit_test_" + uuid4().hex
        schema = Identifier(schema_name)
        db._conn.execute(SQL("CREATE SCHEMA {}").format(schema))
        self.addCleanup(db._conn.execute, SQL("DROP SCHEMA {} CASCADE").format(schema))
        db._conn.execute(SQL("SET search_path TO {}").format(schema))
        self.assertTrue(db.migrate())
        self.assertEqual(db.migrate(), [])
        # tests-suite-G2: every trigger of the migration files is in the database, the newer ones too.
        present = {row["tgname"] for row in db.query(
            "SELECT t.tgname FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid "
            "JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = ? AND NOT t.tgisinternal",
            (schema_name,))}
        missing = {name: file for name, file in postgres_triggers().items() if name not in present}
        self.assertEqual(missing, {})
        with temp_home() as tmp:
            _, result = _run(tmp, db=db)
            run = result.runs[0]
            metric = db.one("SELECT value FROM metric WHERE id = ?", (run["metric_ids"]["mse"],))
            self.assertEqual(metric["value"], run["metrics"]["mse"])
            self.assertTrue(math.isfinite(metric["value"]))
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        from auditpapers import audit

        # Keep the first insert uncommitted long enough for competing writers to read the head.
        db.execute("CREATE FUNCTION delay_append() RETURNS trigger AS $$ "
                   "BEGIN PERFORM pg_sleep(0.12); RETURN NEW; END; $$ LANGUAGE plpgsql")
        db.execute("CREATE TRIGGER delay_append BEFORE INSERT ON audit_log "
                   "FOR EACH ROW EXECUTE FUNCTION delay_append()")
        ready = Barrier(4)
        def append_entry(number):
            writer = Database(os.environ["AUDITPAPERS_TEST_DB_URL"])
            try:
                writer._conn.execute(SQL("SET search_path TO {}").format(schema))
                ready.wait(timeout=10)
                return audit.append(writer, actor="tool:test", action="sample", subject_type="run",
                                    subject_id=str(number))
            finally:
                writer.close()
        with ThreadPoolExecutor(max_workers=4) as workers:
            self.assertEqual(len(set(workers.map(append_entry, range(4)))), 4)
        self.assertEqual(audit.verify(db), (True, None))

        for statement in (
            "UPDATE metric SET value = value",
            "DELETE FROM metric",
            "UPDATE artifact SET sha256 = sha256",
            "UPDATE claim SET text = text",
            "UPDATE claim SET kind = kind",
            "UPDATE claim SET cell_id = cell_id",
            "UPDATE run SET config_json = config_json",
            "UPDATE run SET plan_key = plan_key",
            # migration 014: one-way states and the tables that were left open
            "UPDATE run SET actor = actor",
            "UPDATE run SET status = 'running' WHERE status <> 'running'",
            "DELETE FROM run",
            "UPDATE analysis SET kind = kind",
            "DELETE FROM analysis",
            "DELETE FROM dependency",
            "UPDATE dataset SET sha256 = sha256",
            "UPDATE protocol SET signed = signed",
            "UPDATE experiment SET name = name",
            "UPDATE model SET role = role",
            # migration 014: no row names a row of another project; level 4 of a citation is a judgment
            ("INSERT INTO metric (id, project_id, run_id, predictions_artifact_id, name, value, scale, n_obs, "
             "formula_ref, formula_sha256, actor, source, created_at) SELECT 'met_scope', 'prj_elsewhere', run_id, "
             "predictions_artifact_id, name, value, scale, n_obs, formula_ref, formula_sha256, actor, source, "
             "created_at FROM metric LIMIT 1"),
            ("INSERT INTO citation_check (id, project_id, claim_passage_id, level, outcome, method, details_json, "
             "actor, source, created_at) VALUES ('chk_level', 'prj_elsewhere', 'cps_x', 4, 'pass', "
             "'exact-substring', '{}', 'tool:citations', 'tests', '2026-12-15T00:00:00.000Z')"),
            "DELETE FROM audit_log",
            "UPDATE audit_log SET action = action",
        ):
            with self.subTest(statement=statement), self.assertRaises(RaiseException):
                db.execute(statement)

    def test_a_signed_charter_is_a_row_that_stays_as_it_was_signed(self):
        """Migration 015 on PostgreSQL: the same acts as tests/test_article_charter.py tries on SQLite."""
        from pathlib import Path

        import yaml
        from psycopg.errors import RaiseException
        from psycopg.sql import SQL, Identifier
        from test_charter import complete

        from auditpapers import charter, signing
        from auditpapers.provenance import Provenance

        db = Database(os.environ["AUDITPAPERS_TEST_DB_URL"])
        self.addCleanup(db.close)
        schema = Identifier("audit_test_" + uuid4().hex)
        db._conn.execute(SQL("CREATE SCHEMA {}").format(schema))
        self.addCleanup(db._conn.execute, SQL("DROP SCHEMA {} CASCADE").format(schema))
        db._conn.execute(SQL("SET search_path TO {}").format(schema))
        db.migrate()
        owner = Provenance("human:owner", "tests")
        with temp_home() as tmp:
            folder = Path(tmp) / "charter"
            folder.mkdir()
            (folder / charter.FILE_NAME).write_text(yaml.safe_dump(complete()), encoding="utf-8")
            shown = charter.load(folder)
            out = signing.sign(db, folder, owner, shown_sha256=shown.sha256, contract="charter")
            self.assertEqual((out["already"], out["charter_recorded"]), (False, True))
            again = signing.sign(db, folder, owner, shown_sha256=shown.sha256, contract="charter")
            self.assertEqual((again["already"], again["decision_recorded"], again["charter_recorded"]),
                             (True, True, False))
        (row,) = db.query("SELECT * FROM charter")
        self.assertEqual((row["sha256"], row["decision_id"]), (shown.sha256, out["decision_id"]))
        found = charter.in_force(db, out["project_id"])
        self.assertEqual((found["article_type"], found["body"], found["signed_by"]),
                         ("reproduction", shown.body, "human:owner"))
        copy = ("INSERT INTO charter (id, project_id, name, version, sha256, article_type, body_json, decision_id, "
                "actor, source, created_at) SELECT 'chr_copy', {project}, {name}, version, repeat('b', 64), "
                "article_type, body_json, decision_id, actor, source, created_at FROM charter LIMIT 1")
        for statement in (
            "UPDATE charter SET article_type = article_type",
            "UPDATE charter SET body_json = body_json",
            "DELETE FROM charter",
            "TRUNCATE charter",
            copy.format(project="project_id", name="name"),          # not the hash its decision signed
            copy.format(project="project_id", name="'another'"),     # not the name its decision signed
        ):
            with self.subTest(statement=statement), self.assertRaises(RaiseException):
                db.execute(statement)
        self.assertEqual(len(db.query("SELECT id FROM charter")), 1)
