import shutil
import sqlite3
import unittest
from pathlib import Path
from unittest import mock

from _util import HUMAN, agent, memory_db, temp_home, tool, world

from auditpapers import audit, hashing, ids, store
from auditpapers import db as db_module
from auditpapers.db import Database, connect
from auditpapers.provenance import PermissionDenied, Provenance, ProvenanceError
from auditpapers.security.redact import redact


class Hashing(unittest.TestCase):
    def test_canonical_json_ignores_key_order(self):
        self.assertEqual(hashing.sha256_json({"a": 1, "b": [1, 2]}), hashing.sha256_json({"b": [1, 2], "a": 1}))

    def test_canonical_json_distinguishes_values(self):
        self.assertNotEqual(hashing.sha256_json({"a": 1}), hashing.sha256_json({"a": 2}))

    def test_nan_is_refused(self):
        with self.assertRaises(ValueError):
            hashing.sha256_json({"a": float("nan")})

    def test_line_endings_do_not_change_text_hash(self):
        self.assertEqual(hashing.sha256_text_normalized("a\r\nb\r\n"), hashing.sha256_text_normalized("a\nb\n"))

    def test_tree_hash_changes_with_content(self):
        with temp_home() as tmp:
            (Path(tmp) / "a.py").write_text("x = 1\n")
            before = hashing.sha256_tree(tmp)
            (Path(tmp) / "a.py").write_text("x = 2\n")
            self.assertNotEqual(before, hashing.sha256_tree(tmp))

    def test_known_sha256(self):
        self.assertEqual(hashing.sha256_bytes(b"abc"),
                         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


class Ids(unittest.TestCase):
    def test_ids_are_unique_and_prefixed(self):
        made = {ids.new_id("run") for _ in range(500)}
        self.assertEqual(len(made), 500)
        self.assertTrue(all(i.startswith("run_") for i in made))

    def test_month(self):
        self.assertEqual(ids.month_of("2026-11-23T10:00:00.000Z"), "2026-11")


class IdOrder(unittest.TestCase):
    def test_ids_made_in_the_same_millisecond_keep_creation_order(self):
        made = [ids.new_id("tst") for _ in range(5000)]
        self.assertEqual(made, sorted(made))
        self.assertEqual(len(set(made)), len(made))

    def test_creation_order_survives_identical_timestamps(self):
        db, alpha, _ = world()
        first = store.insert(db, "observation", {"project_id": alpha, "text": "a", "observed_at": "t"}, tool(name="tool:memory"))
        second = store.insert(db, "observation", {"project_id": alpha, "text": "b", "observed_at": "t"}, tool(name="tool:memory"))
        rows = db.query("SELECT id FROM observation WHERE project_id = ? ORDER BY created_at, id", (alpha,))
        self.assertEqual([r["id"] for r in rows], [first, second])


class ProvenanceRules(unittest.TestCase):
    def test_write_without_run_reference_is_refused(self):
        db, a, _ = world()
        with self.assertRaises(ProvenanceError):
            store.insert(db, "observation", {"project_id": a, "text": "x", "observed_at": "t"},
                         Provenance("tool:pilot", "tests"))

    def test_write_without_source_is_refused(self):
        db, a, _ = world()
        with self.assertRaises(ProvenanceError):
            store.insert(db, "observation", {"project_id": a, "text": "x", "observed_at": "t"},
                         Provenance("agent:planner", " ", run_ref="r"))

    def test_malformed_actor_is_refused(self):
        with self.assertRaises(ProvenanceError):
            Provenance("somebody", "tests", run_ref="r").validate()

    def test_every_row_carries_provenance(self):
        db, a, _ = world()
        row_id = store.insert(db, "observation", {"project_id": a, "text": "x", "observed_at": "t"}, tool("run_7"))
        row = db.one("SELECT actor, source, run_ref, created_at FROM observation WHERE id = ?", (row_id,))
        self.assertEqual((row["actor"], row["source"], row["run_ref"]), ("tool:pilot", "tests", "run_7"))
        self.assertTrue(row["created_at"])


class LeastPrivilege(unittest.TestCase):
    def test_agent_cannot_write_decisions_or_budgets(self):
        db, a, _ = world()
        with self.assertRaises(PermissionDenied):
            store.insert(db, "decision", {"project_id": a, "subject_type": "claim", "subject_id": "c",
                                          "verdict": "approved"}, agent("agent:reviewer"))
        with self.assertRaises(PermissionDenied):
            store.insert(db, "budget", {"scope": "global", "billing": "api", "limit_usd": 9}, agent())

    def test_agent_cannot_write_evidence(self):
        db, a, _ = world()
        with self.assertRaises(PermissionDenied):
            store.insert(db, "metric", {"project_id": a}, agent("agent:programmer"))

    def test_unknown_agent_role_is_denied_by_default(self):
        db, a, _ = world()
        with self.assertRaises(PermissionDenied):
            store.insert(db, "observation", {"project_id": a, "text": "x", "observed_at": "t"}, agent("agent:intruder"))

    def test_reviewer_cannot_read_observations(self):
        db, a, _ = world()
        with self.assertRaises(PermissionDenied):
            store.select(db, "observation", project_id=a, actor="agent:reviewer")

    def test_the_store_itself_refuses_a_read_the_role_may_not_make(self):
        # tests-suite-P7: get checks the reader as select does, whoever calls it.
        db, a, _ = world()
        note = store.insert(db, "observation", {"project_id": a, "text": "x", "observed_at": "t"}, tool())
        with self.assertRaises(PermissionDenied):
            store.get(db, "observation", note, project_id=a, actor="agent:reviewer")
        with self.assertRaises(PermissionDenied):
            store.get(db, "observation", note, project_id=a, actor="agent:intruder")
        self.assertEqual(store.get(db, "observation", note, project_id=a, actor="human:owner")["id"], note)

    def test_a_read_by_a_string_that_is_not_an_actor_is_refused(self):
        """Final review R-0782: a read took any string whose part before ':' was 'human' or 'tool' for that kind of actor."""
        db, a, _ = world()
        note = store.insert(db, "observation", {"project_id": a, "text": "x", "observed_at": "t"}, tool())
        for actor in ("human", "tool", "human:", HUMAN.actor + "\n", None):
            with self.subTest(actor=actor):
                with self.assertRaises(PermissionDenied):
                    store.get(db, "observation", note, project_id=a, actor=actor)
                with self.assertRaises(PermissionDenied):
                    store.select(db, "observation", project_id=a, actor=actor)
        for actor in ("human:owner", "tool:lessons"):
            with self.subTest(actor=actor):
                self.assertEqual(store.get(db, "observation", note, project_id=a, actor=actor)["id"], note)
                self.assertEqual(len(store.select(db, "observation", project_id=a, actor=actor)), 1)

    def test_reads_never_cross_projects(self):
        db, a, b = world()
        note = store.insert(db, "observation", {"project_id": b, "text": "beta", "observed_at": "t"}, tool())
        self.assertIsNone(store.get(db, "observation", note, project_id=a, actor="human:owner"))
        self.assertEqual(store.select(db, "observation", project_id=a, actor="human:owner"), [])
        with self.assertRaises(ValueError):
            store.select(db, "observation", project_id="", actor="human:owner")


class TheAuditEntryOfAnInsert(unittest.TestCase):
    """tests-suite-P5: store.insert writes the row and its audit entry in one transaction."""

    def test_a_row_whose_audit_entry_fails_is_not_written(self):
        db, a, _ = world()

        def counts():
            return (db.one("SELECT COUNT(*) AS n FROM observation")["n"],
                    db.one("SELECT COUNT(*) AS n FROM audit_log")["n"])
        before = counts()
        with mock.patch.object(store.audit, "append", side_effect=RuntimeError("audit down")), \
                self.assertRaisesRegex(RuntimeError, "audit down"):
            store.insert(db, "observation", {"project_id": a, "text": "lost", "observed_at": "t"}, tool())
        self.assertEqual(counts(), before)
        self.assertFalse(db._conn.in_transaction)
        self.assertEqual(audit.verify(db), (True, None))

    def test_the_entry_names_the_project_and_the_hash_of_the_row(self):
        db, a, _ = world()
        row_id = store.insert(db, "observation", {"project_id": a, "text": "kept", "observed_at": "t"},
                              tool("run_9"))
        entry = audit.tail(db, 1)[0]
        row = {k: v for k, v in db.one("SELECT * FROM observation WHERE id = ?", (row_id,)).items()
               if v is not None}
        self.assertEqual((entry["subject_type"], entry["subject_id"], entry["project_id"]),
                         ("observation", row_id, a))
        self.assertEqual(entry["details"], {"row_sha256": hashing.sha256_json(row), "source": "tests",
                                            "run_ref": "run_9"})
        project = db.one("SELECT project_id FROM audit_log WHERE subject_type = 'project' AND subject_id = ?",
                         (a,))
        self.assertEqual(project["project_id"], a)


class WindowsNotification(unittest.TestCase):
    def test_message_reaches_child_as_data(self):
        from unittest.mock import patch

        from auditpapers import notify

        message = "Approval ready (synthetic check)"
        with patch("platform.system", return_value="Windows"), patch("shutil.which", return_value="powershell"), patch("subprocess.Popen") as launch:
            self.assertTrue(notify.notify(message))
        self.assertNotIn(message, launch.call_args.args[0])
        self.assertIn(message, launch.call_args.kwargs["env"].values())

    def test_a_message_the_launcher_refuses_as_a_value_is_no_notification_and_no_error(self):
        """Final review R-0756: a NUL byte in the message made the launch raise ValueError, from a function that says it never raises."""
        from unittest.mock import patch

        from auditpapers import notify

        with patch("platform.system", return_value="Linux"), patch("shutil.which", return_value="notify-send"), \
                patch("subprocess.Popen", side_effect=ValueError("embedded null byte")):
            self.assertFalse(notify.notify("a\x00b"))


class AuditLog(unittest.TestCase):
    def test_a_text_up_to_the_limit_is_kept_as_words_and_a_longer_one_as_its_hash(self):
        # executors-G6: the limit has a public name, for the code that cuts a reason to fit under it.
        db = memory_db()
        fits, longer = "a" * audit.MAX_STRING, "a" * (audit.MAX_STRING + 1)
        audit.append(db, actor="tool:pilot", action="test", subject_type="run", subject_id="r",
                     details={"fits": fits, "longer": longer})
        details = audit.tail(db, 1)[0]["details"]
        self.assertEqual(details["fits"], fits)
        self.assertEqual(details["longer"]["chars"], audit.MAX_STRING + 1)
        self.assertEqual(audit.MAX_STRING, 160)

    def test_structured_credentials_are_removed_and_counts_preserved(self):
        db, _, _ = world()
        details = {"config": {"api_key": "fixture value", "tokens_in": 12}}
        audit.append(db, actor="tool:pilot", action="test", subject_type="run", subject_id="r", details=details)
        config = audit.tail(db, 1)[0]["details"]["config"]
        self.assertNotEqual(config["api_key"], details["config"]["api_key"])
        self.assertEqual(config["tokens_in"], 12)


    def test_every_insert_is_logged_and_chain_verifies(self):
        db, a, _ = world()
        before = db.one("SELECT COUNT(*) AS n FROM audit_log")["n"]
        store.insert(db, "observation", {"project_id": a, "text": "x", "observed_at": "t"}, tool())
        self.assertEqual(db.one("SELECT COUNT(*) AS n FROM audit_log")["n"], before + 1)
        self.assertEqual(audit.verify(db), (True, None))

    def test_log_rejects_update_and_delete(self):
        db, _, _ = world()
        for statement in ("UPDATE audit_log SET actor = 'x'", "DELETE FROM audit_log"):
            with self.assertRaises(sqlite3.DatabaseError):
                db.execute(statement)

    def test_tampering_is_detected(self):
        with temp_home() as tmp:
            url = f"sqlite:///{tmp}/t.sqlite"
            db = connect(url)
            store.ensure_project(db, "alpha", HUMAN)
            store.ensure_project(db, "beta", HUMAN)
            db.close()
            raw = sqlite3.connect(f"{tmp}/t.sqlite")     # an attacker with file access removes the guard
            raw.execute("DROP TRIGGER audit_log_no_update")
            raw.execute("UPDATE audit_log SET actor = 'human:forged' WHERE seq = 1")
            raw.commit()
            raw.close()
            check = Database(url)
            try:
                ok, broken = audit.verify(check)
            finally:
                check.close()       # Windows cannot delete the temporary directory while the file is open
            self.assertFalse(ok)
            self.assertEqual(broken, 1)

    def test_a_change_to_any_column_of_an_entry_is_detected_at_that_entry(self):
        # tests-suite-P4: every column the chain commits to, one at a time; the details carry the
        # row hash, the source and the run reference of each write.
        changes = {
            "seq": "seq = seq + 2",
            "ts": "ts = '2000-01-01T00:00:00.000Z'",
            "actor": "actor = 'human:forged'",
            "action": "action = 'insert:forged'",
            "subject_type": "subject_type = 'forged'",
            "subject_id": "subject_id = 'forged'",
            "project_id": "project_id = 'prj_forged'",
            "details_json": "details_json = replace(details_json, 'tests', 'forged')",
            "prev_hash": "prev_hash = '" + "f" * 64 + "'",
            "entry_hash": "entry_hash = '" + "f" * 64 + "'",
        }
        for column, change in changes.items():
            with self.subTest(column=column):
                db = self.logged()
                last = db.one("SELECT MAX(seq) AS n FROM audit_log")["n"]
                db.execute("DROP TRIGGER audit_log_no_update")
                self.assertEqual(db.execute(f"UPDATE audit_log SET {change} WHERE seq = ?", (last,)), 1)
                tampered = last + 2 if column == "seq" else last
                self.assertEqual(audit.verify(db), (False, tampered))
                db.close()

    def test_a_change_to_the_details_of_an_entry_in_the_middle_is_detected(self):
        db = self.logged()
        middle = db.one("SELECT MAX(seq) AS n FROM audit_log")["n"] - 1
        details = db.one("SELECT details_json FROM audit_log WHERE seq = ?", (middle,))["details_json"]
        self.assertIn('"source":"tests"', details)
        db.execute("DROP TRIGGER audit_log_no_update")
        db.execute("UPDATE audit_log SET details_json = ? WHERE seq = ?",
                   (details.replace('"source":"tests"', '"source":"forged"'), middle))
        self.assertEqual(audit.verify(db), (False, middle))

    def logged(self, n=3):
        db, a, _ = world()
        for i in range(n):
            store.insert(db, "observation", {"project_id": a, "text": f"x{i}", "observed_at": "t"}, tool())
        return db

    def test_the_head_names_the_entries_and_the_hash_of_the_last_one(self):
        db = self.logged()
        last = db.one("SELECT seq, entry_hash FROM audit_log ORDER BY seq DESC LIMIT 1")
        head = audit.head(db)
        self.assertEqual(head, {"entries": db.one("SELECT COUNT(*) AS n FROM audit_log")["n"],
                                "last_seq": last["seq"], "head": last["entry_hash"]})
        self.assertEqual(audit.head(db), head)          # reading it writes nothing
        self.assertEqual(audit.head(memory_db()), {"entries": 0, "last_seq": 0, "head": audit.GENESIS})

    def test_a_log_cut_at_the_end_verifies_and_only_a_head_kept_elsewhere_shows_it(self):
        # P-11 holds for an entry removed or edited in the middle; the chain has no anchor of its own.
        db = self.logged()
        kept = audit.head(db)
        db.execute("DROP TRIGGER audit_log_no_delete")     # someone with the file removes the guard
        db.execute("DELETE FROM audit_log WHERE seq = ?", (kept["last_seq"],))
        self.assertEqual(audit.verify(db), (True, None))
        self.assertEqual(audit.head(db)["entries"], kept["entries"] - 1)
        self.assertNotEqual(audit.head(db)["head"], kept["head"])
        db.execute("DELETE FROM audit_log")
        self.assertEqual(audit.verify(db), (True, None))
        self.assertEqual(audit.head(db), {"entries": 0, "last_seq": 0, "head": audit.GENESIS})

    def test_a_log_chained_again_after_an_edit_verifies_and_only_a_head_kept_elsewhere_shows_it(self):
        db = self.logged()
        kept = audit.head(db)
        db.execute("DROP TRIGGER audit_log_no_update")
        previous = audit.GENESIS
        for row in db.query("SELECT * FROM audit_log ORDER BY seq"):
            actor = "human:forged" if row["seq"] == 2 else row["actor"]
            body = {"seq": row["seq"], "ts": row["ts"], "actor": actor, "action": row["action"],
                    "subject_type": row["subject_type"], "subject_id": row["subject_id"],
                    "project_id": row["project_id"], "details_json": row["details_json"]}
            entry = audit._entry_hash(previous, body)
            db.execute("UPDATE audit_log SET actor = ?, prev_hash = ?, entry_hash = ? WHERE seq = ?",
                       (actor, previous, entry, row["seq"]))
            previous = entry
        self.assertEqual(audit.verify(db), (True, None))
        self.assertEqual(audit.head(db)["entries"], kept["entries"])
        self.assertNotEqual(audit.head(db)["head"], kept["head"])

    def test_log_holds_hashes_not_secrets_or_long_content(self):
        db, a, _ = world()
        audit.append(db, actor="tool:pilot", action="x", subject_type="t", subject_id="i", project_id=a,
                     details={"key": "sk-abcdefghijklmnopqrstuvwx", "blob": "z" * 5000})
        stored = db.one("SELECT details_json FROM audit_log ORDER BY seq DESC LIMIT 1")["details_json"]
        self.assertNotIn("sk-abcdefghijklmnop", stored)
        self.assertNotIn("z" * 200, stored)
        self.assertIn("sha256", stored)

    def test_a_list_longer_than_twenty_is_logged_as_its_count_and_hash(self):
        db = memory_db()
        short, long = [f"item {i}" for i in range(20)], [f"item {i}" for i in range(25)]
        audit.append(db, actor="tool:pilot", action="x", subject_type="t", subject_id="i",
                     details={"short": short, "long": long})
        details = audit.tail(db, 1)[0]["details"]
        self.assertEqual(details["short"], short)
        self.assertEqual(details["long"], {"items": 25, "sha256": hashing.sha256_bytes(
            hashing.canonical_json(long).encode())})
        self.assertNotIn("item 24", db.one("SELECT details_json FROM audit_log")["details_json"])


class Redaction(unittest.TestCase):
    def test_common_secret_shapes(self):
        for sample in ("token ghp_" + "a" * 36, "AKIAABCDEFGHIJKLMNOP", "API_KEY = 'abcdef123456'",
                       "Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345", "contact: someone@example.org"):
            clean, fired = redact(sample)
            self.assertTrue(fired, sample)
            self.assertIn("REDACTED", clean)

    def test_plain_text_is_untouched(self):
        self.assertEqual(redact("mse 0.375 on ETTh1")[1], [])


class Migrations(unittest.TestCase):
    def test_migrate_is_idempotent(self):
        db = memory_db()
        self.assertEqual(db.migrate(), [])

    def test_evidence_tables_are_immutable(self):
        db, a, _ = world()
        art = store.insert(db, "artifact", {"project_id": a, "run_id": None, "kind": "report", "uri": "u",
                                            "sha256": "a" * 64, "format": "md", "bytes": 1}, tool())
        with self.assertRaises(sqlite3.DatabaseError):
            db.execute("UPDATE artifact SET sha256 = ? WHERE id = ?", ("b" * 64, art))
        with self.assertRaises(sqlite3.DatabaseError):
            db.execute("DELETE FROM artifact WHERE id = ?", (art,))
        db.execute("UPDATE artifact SET stale = 1, stale_reason = 'x' WHERE id = ?", (art,))  # the only allowed change

    def test_a_migration_that_fails_leaves_nothing_behind_and_applies_once_fixed(self):
        # core-P7: the file and its row in schema_migration are one transaction.
        with temp_home() as tmp:
            sql = Path(tmp) / "sql"
            shutil.copytree(db_module.SQL_DIR, sql)
            for item in [sql, *sql.rglob("*")]:
                item.chmod(item.stat().st_mode | 0o200)
            scratch = sql / "sqlite" / "999_scratch.sql"
            scratch.write_text("CREATE TABLE step_one (x INTEGER);\nINSERT INTO no_such_table VALUES (1);\n",
                               encoding="utf-8")
            with mock.patch.object(db_module, "SQL_DIR", sql):
                db = Database("sqlite:///:memory:")
                with self.assertRaises(sqlite3.OperationalError):
                    db.migrate()
                self.assertFalse(db._conn.in_transaction)
                self.assertIsNone(db.one("SELECT name FROM sqlite_master WHERE name = 'step_one'"))
                self.assertIsNone(db.one("SELECT name FROM schema_migration WHERE name = 'sqlite/999_scratch.sql'"))
                self.assertIsNotNone(db.one("SELECT name FROM schema_migration WHERE name = 'core/001_core.sql'"))
                scratch.write_text("CREATE TABLE step_one (x INTEGER);\nCREATE TABLE step_two (x INTEGER);\n",
                                   encoding="utf-8")
                self.assertEqual(db.migrate(), ["sqlite/999_scratch.sql"])
                self.assertEqual(db.migrate(), [])
                self.assertIsNotNone(db.one("SELECT name FROM sqlite_master WHERE name = 'step_two'"))
                db.close()


class Transactions(unittest.TestCase):
    def test_a_commit_that_fails_leaves_no_transaction_open(self):
        # core-P8: another program holds a read transaction on the file past the busy timeout.
        with temp_home() as tmp:
            path = Path(tmp) / "t.sqlite"
            db = connect(f"sqlite:///{path.as_posix()}")
            project = store.ensure_project(db, "alpha", HUMAN)
            db.execute("PRAGMA busy_timeout = 50")
            reader = sqlite3.connect(path, isolation_level=None)
            try:
                reader.execute("BEGIN")
                reader.execute("SELECT COUNT(*) FROM project").fetchall()
                with self.assertRaises(sqlite3.OperationalError):
                    store.insert(db, "observation", {"project_id": project, "text": "lost", "observed_at": "t"},
                                 tool())
                self.assertEqual(db._depth, 0)
                self.assertFalse(db._conn.in_transaction)
                reader.execute("ROLLBACK")
                store.insert(db, "observation", {"project_id": project, "text": "kept", "observed_at": "t"}, tool())
            finally:
                reader.close()
                db.close()
            check = Database(f"sqlite:///{path.as_posix()}")
            try:
                texts = [row["text"] for row in check.query("SELECT text FROM observation")]
                self.assertEqual(audit.verify(check), (True, None))
            finally:
                check.close()
            self.assertEqual(texts, ["kept"])

    def test_the_error_of_the_body_is_raised_when_the_transaction_ended_already(self):
        """Final review R-0071: the ROLLBACK of a transaction SQLite had already ended raised its own error in place of the body's."""
        db = memory_db()
        project = store.ensure_project(db, "alpha", HUMAN)
        with self.assertRaises(ValueError), db.tx():
            db._conn.execute("ROLLBACK")   # as SQLite does by itself on a full disk or an I/O error
            raise ValueError("the body's own error")
        self.assertEqual(db._depth, 0)
        self.assertFalse(db._conn.in_transaction)
        store.insert(db, "observation", {"project_id": project, "text": "kept", "observed_at": "t"}, tool())
        db.close()


if __name__ == "__main__":
    unittest.main()
