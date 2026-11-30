import sqlite3
import unittest
from pathlib import Path

from _util import HUMAN, agent, memory_db, temp_home, tool, world

from auditpapers import audit, hashing, ids, store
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

    def test_reads_never_cross_projects(self):
        db, a, b = world()
        note = store.insert(db, "observation", {"project_id": b, "text": "beta", "observed_at": "t"}, tool())
        self.assertIsNone(store.get(db, "observation", note, project_id=a, actor="human:owner"))
        self.assertEqual(store.select(db, "observation", project_id=a, actor="human:owner"), [])
        with self.assertRaises(ValueError):
            store.select(db, "observation", project_id="", actor="human:owner")


class WindowsNotification(unittest.TestCase):
    def test_message_reaches_child_as_data(self):
        from unittest.mock import patch

        from auditpapers import notify

        message = "Approval ready (synthetic check)"
        with patch("platform.system", return_value="Windows"), patch("shutil.which", return_value="powershell"), patch("subprocess.Popen") as launch:
            self.assertTrue(notify.notify(message))
        self.assertNotIn(message, launch.call_args.args[0])
        self.assertIn(message, launch.call_args.kwargs["env"].values())


class AuditLog(unittest.TestCase):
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

    def test_log_holds_hashes_not_secrets_or_long_content(self):
        db, a, _ = world()
        audit.append(db, actor="tool:pilot", action="x", subject_type="t", subject_id="i", project_id=a,
                     details={"key": "sk-abcdefghijklmnopqrstuvwx", "blob": "z" * 5000})
        stored = db.one("SELECT details_json FROM audit_log ORDER BY seq DESC LIMIT 1")["details_json"]
        self.assertNotIn("sk-abcdefghijklmnop", stored)
        self.assertNotIn("z" * 200, stored)
        self.assertIn("sha256", stored)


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


if __name__ == "__main__":
    unittest.main()
