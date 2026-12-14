"""Exercise the production guards in a disposable schema of an explicit test database."""

import math
import os
import unittest
from uuid import uuid4

from _util import temp_home
from test_pilot import _run

from auditpapers.db import Database


@unittest.skipUnless(os.environ.get("AUDITPAPERS_TEST_DB_URL"), "no PostgreSQL test URL")
class PostgresStorage(unittest.TestCase):
    def test_migrations_guards_and_metric_precision(self):
        from psycopg.errors import RaiseException
        from psycopg.sql import SQL, Identifier

        db = Database(os.environ["AUDITPAPERS_TEST_DB_URL"])
        self.addCleanup(db.close)
        self.assertEqual(db.dialect, "postgres")
        schema = Identifier("audit_test_" + uuid4().hex)
        db._conn.execute(SQL("CREATE SCHEMA {}").format(schema))
        self.addCleanup(db._conn.execute, SQL("DROP SCHEMA {} CASCADE").format(schema))
        db._conn.execute(SQL("SET search_path TO {}").format(schema))
        self.assertTrue(db.migrate())
        self.assertEqual(db.migrate(), [])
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
            "DELETE FROM audit_log",
            "UPDATE audit_log SET action = action",
        ):
            with self.subTest(statement=statement), self.assertRaises(RaiseException):
                db.execute(statement)
