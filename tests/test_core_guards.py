"""Migration 014: the rules the code keeps, kept by the database too.

A row is born in its first state and only a human decision moves it (core-P1); state columns
move one way (core-P6); the tables that decide how evidence is read are append-only, and a
submission or a queue item keeps what it was made for (core-P5). Each case is tried twice
where it matters: through `store.insert` or the module that owns the table, and with a raw
statement, which is what a bug or a raw connection would send.
"""
import re
import sqlite3
import unittest
from pathlib import Path
from uuid import uuid4

from _runs import a_run
from _util import BUNDLE, HUMAN, PROTOCOL_SHA, agent, temp_home, tool, world

from auditpapers import approvals, audit, execution, invalidation, ledger, lessons, queue, store
from auditpapers.db import SQL_DIR, Database
from auditpapers.executors.base import FakeExecutor, JobSpec
from auditpapers.hashing import sha256_text_normalized
from auditpapers.ids import new_id, utcnow
from auditpapers.provenance import PermissionDenied

EXEC = tool(name="tool:executor")
SPEC = JobSpec(run_id="run_test", code_dir=".", entrypoint="train.py", code_sha256=BUNDLE["code"],
               expected_outputs=("predictions.csv",))
NEW = tuple(f"sqlite/{path.name}" for path in sorted((SQL_DIR / "sqlite").glob("014_*.sql")))
# Two rules answer a move of an approval: its state machine, and the decision a verdict needs.
MOVE = "not allowed|decision on record"


def raw_insert(db, table, row):
    """What a bug or a raw connection would send: no store, no provenance check."""
    columns, marks = ", ".join(row), ", ".join("?" for _ in row)
    db.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", list(row.values()))


def stamp(actor="tool:pilot"):
    return {"actor": actor, "source": "tests", "run_ref": "run_test", "created_at": utcnow()}


def approval_row(project, **more):
    return {"id": new_id("apr"), "project_id": project, "gate": 3, "action": "run_experiment",
            "subject_type": "experiment", "subject_id": "exp_x", "bundle_json": "{}", "bundle_sha256": "b" * 64,
            "max_budget_usd": 5.0, "estimated_cost_usd": 0.0, "protocol_sha256": PROTOCOL_SHA,
            "requested_by": "agent:planner", "state": "waiting", "idempotency_key": uuid4().hex,
            **stamp("agent:planner"), **more}


def lesson_row(project, **more):
    return {"id": new_id("les"), "scope": "project", "project_id": project, "text": "Check the split.",
            "conditions": "always", "evidence_json": "[]", "version": 1, "status": "proposed",
            "fingerprint": uuid4().hex, **stamp(), **more}


def ask(db, project, *, gate=3, bundle=BUNDLE):
    return approvals.request(db, project_id=project, gate=gate, action="run_experiment", subject_type="experiment",
                             subject_id="exp_x", bundle=bundle, max_budget_usd=5.0,
                             protocol_sha256=PROTOCOL_SHA, prov=agent("agent:planner"))


def approve(db, approval_id):
    return approvals.decide(db, approval_id, verdict="approved", prov=HUMAN, review_seconds=60.0, rationale="ok")


def state(db, approval_id):
    return db.one("SELECT state FROM approval WHERE id = ?", (approval_id,))["state"]


def count(db, table):
    return db.one(f"SELECT COUNT(*) AS n FROM {table}")["n"]


class BornState(unittest.TestCase):
    """core-P1: an approval is born waiting, a lesson proposed, an agent's claim not yet judged."""

    def setUp(self):
        self.db, self.alpha, _ = world()

    def test_an_approval_is_born_waiting_whoever_writes_it(self):
        before = (count(self.db, "approval"), count(self.db, "audit_log"))
        for prov in (agent("agent:planner"), agent("agent:programmer"), tool(name="tool:flow"), HUMAN):
            for outcome in ({"state": "approved", "decided_by": "human:owner", "decided_at": utcnow()},
                            {"state": "executing"},
                            {"state": "waiting", "decided_by": "human:owner"},
                            {"state": "waiting", "review_seconds": 30.0}):
                row = {"project_id": self.alpha, "gate": 3, "action": "run_experiment", "subject_type": "experiment",
                       "subject_id": "exp_x", "bundle_json": {}, "bundle_sha256": "b" * 64, "max_budget_usd": 5.0,
                       "protocol_sha256": PROTOCOL_SHA, "requested_by": prov.actor,
                       "idempotency_key": uuid4().hex, **outcome}
                with self.subTest(actor=prov.actor, outcome=outcome), self.assertRaises(PermissionDenied):
                    store.insert(self.db, "approval", row, prov)
        self.assertEqual((count(self.db, "approval"), count(self.db, "audit_log")), before)
        self.assertEqual(state(self.db, ask(self.db, self.alpha)), "waiting")

    def test_the_database_refuses_an_approval_born_decided(self):
        raw_insert(self.db, "approval", approval_row(self.alpha))       # the row is valid when it is born waiting
        for outcome in ({"state": "approved", "decided_by": "human:owner", "decided_at": utcnow()},
                        {"state": "completed"},
                        {"decided_by": "human:owner"},
                        {"decided_at": utcnow()},
                        {"review_seconds": 1.0}):
            with self.subTest(outcome=outcome), self.assertRaisesRegex(sqlite3.IntegrityError, "born waiting"):
                raw_insert(self.db, "approval", approval_row(self.alpha, **outcome))
        self.assertEqual(count(self.db, "approval"), 1)

    def test_a_lesson_is_born_proposed(self):
        for outcome in ({"status": "approved"}, {"status": "rejected"},
                        {"status": "proposed", "decided_by": "human:owner"}):
            row = {"scope": "project", "project_id": self.alpha, "text": "Check the split.", "conditions": "always",
                   "evidence_json": [], "fingerprint": uuid4().hex, **outcome}
            with self.subTest(outcome=outcome), self.assertRaises(PermissionDenied):
                store.insert(self.db, "lesson", row, tool(name="tool:lessons"))
        raw_insert(self.db, "lesson", lesson_row(self.alpha))
        for outcome in ({"status": "approved"}, {"decided_by": "human:owner"}, {"decided_at": utcnow()}):
            with self.subTest(raw=outcome), self.assertRaisesRegex(sqlite3.IntegrityError, "born proposed"):
                raw_insert(self.db, "lesson", lesson_row(self.alpha, **outcome))
        self.assertEqual(lessons.applicable(self.db, self.alpha, "agent:planner"), [])

    def test_a_claim_written_by_an_agent_is_born_not_yet_judged(self):
        for role in ("agent:reviewer", "agent:synthesizer", "agent:librarian"):
            for assessment in ("supported", "weak", "refuted"):
                with self.subTest(role=role, assessment=assessment), self.assertRaises(PermissionDenied):
                    store.insert(self.db, "claim", {"project_id": self.alpha, "text": "Linear wins.",
                                                    "assessment": assessment}, agent(role))
        proposed = store.insert(self.db, "claim", {"project_id": self.alpha, "text": "Linear wins."},
                                agent("agent:reviewer"))
        self.assertEqual(self.db.one("SELECT assessment FROM claim WHERE id = ?", (proposed,))["assessment"],
                         "proposed")
        claim = {"project_id": self.alpha, "experiment_id": None, "text": "Linear wins.", "assessment": "supported"}
        with self.assertRaisesRegex(sqlite3.IntegrityError, "born proposed"):
            raw_insert(self.db, "claim", {"id": new_id("clm"), **claim, **stamp("agent:reviewer")})
        # The rule is about agents: the judge's reading is written by tools, and tests record judged claims.
        store.insert(self.db, "claim", claim, tool())
        raw_insert(self.db, "claim", {"id": new_id("clm"), **claim, **stamp("tool:pilot")})


class DecisionOnRecord(unittest.TestCase):
    """core-P1 and core-P6: 'approved' means a human decision is on record for this exact bundle."""

    def setUp(self):
        self.db, self.alpha, _ = world()

    def forge(self, approval_id):
        self.db.execute("UPDATE approval SET state = 'approved', decided_by = 'human:owner', decided_at = ? "
                        "WHERE id = ?", (utcnow(), approval_id))

    def authorize(self, approval_id):
        return approvals.authorize_execution(self.db, approval_id, bundle=BUNDLE, cost_usd=1.0,
                                             protocol_sha256=PROTOCOL_SHA, prov=EXEC)

    def test_the_database_refuses_an_approval_without_its_decision(self):
        approval_id = ask(self.db, self.alpha)
        for verdict in ("approved", "rejected"):
            with self.subTest(verdict=verdict), self.assertRaisesRegex(sqlite3.IntegrityError, "decision on record"):
                self.db.execute("UPDATE approval SET state = ?, decided_by = 'human:owner' WHERE id = ?",
                                (verdict, approval_id))
        self.assertEqual(state(self.db, approval_id), "waiting")

    def test_execution_needs_the_human_decision_on_record(self):
        # Without the database rule (an older database, or a dropped trigger) the code still checks.
        self.db.execute("DROP TRIGGER IF EXISTS approval_decided_on_record")
        approval_id = ask(self.db, self.alpha)
        self.forge(approval_id)
        with self.assertRaisesRegex(approvals.ApprovalError, "decision"):
            self.authorize(approval_id)
        self.assertEqual(state(self.db, approval_id), "approved")
        events = [row["to_state"] for row in self.db.query(
            "SELECT to_state FROM approval_event WHERE approval_id = ?", (approval_id,))]
        self.assertNotIn("executing", events)

    def test_the_decision_must_be_for_this_approval_this_bundle_and_this_verdict(self):
        self.db.execute("DROP TRIGGER IF EXISTS approval_decided_on_record")
        approval_id = ask(self.db, self.alpha)
        self.forge(approval_id)
        row = approvals.get(self.db, approval_id)

        def decision(**more):
            store.insert(self.db, "decision", {"project_id": self.alpha, "subject_type": "experiment",
                                               "subject_id": "exp_x", "subject_sha256": row["bundle_sha256"],
                                               "verdict": "approved", "approval_id": approval_id, **more}, HUMAN)

        for wrong in ({"subject_sha256": "e" * 64}, {"verdict": "rejected"}, {"approval_id": "apr_other"}):
            decision(**wrong)
            with self.subTest(wrong=wrong), self.assertRaises(approvals.ApprovalError):
                self.authorize(approval_id)
        decision()
        self.authorize(approval_id)
        self.assertEqual(state(self.db, approval_id), "executing")

    def test_the_regular_path_is_unchanged(self):
        approval_id = ask(self.db, self.alpha)
        decision_id = approve(self.db, approval_id)
        found = self.db.one("SELECT approval_id, verdict, subject_sha256 FROM decision WHERE id = ?", (decision_id,))
        self.assertEqual(found, {"approval_id": approval_id, "verdict": "approved",
                                 "subject_sha256": approvals.bundle_sha256(BUNDLE)})
        self.authorize(approval_id)
        self.assertEqual(state(self.db, approval_id), "executing")
        rejected = ask(self.db, self.alpha, bundle={**BUNDLE, "config": "0" * 64})
        approvals.decide(self.db, rejected, verdict="rejected", prov=HUMAN, review_seconds=5.0)
        self.assertEqual(state(self.db, rejected), "rejected")
        self.assertEqual(audit.verify(self.db), (True, None))


class OneWay(unittest.TestCase):
    """core-P6: state columns move only the way the code moves them."""

    def setUp(self):
        self.db, self.alpha, _ = world()

    def refused(self, sql, params=(), message=None):
        with self.assertRaisesRegex(sqlite3.IntegrityError, message or ""):
            self.db.execute(sql, params)

    def test_an_approval_moves_only_along_its_state_machine(self):
        waiting = ask(self.db, self.alpha)
        for to in ("executing", "completed", "failed"):
            with self.subTest(frm="waiting", to=to):
                self.refused("UPDATE approval SET state = ? WHERE id = ?", (to, waiting), MOVE)
        approved = ask(self.db, self.alpha, bundle={**BUNDLE, "data": "0" * 64})
        approve(self.db, approved)
        for to in ("waiting", "rejected", "completed", "failed"):
            with self.subTest(frm="approved", to=to):
                self.refused("UPDATE approval SET state = ? WHERE id = ?", (to, approved), MOVE)
        approvals.transition(self.db, approved, "cancelled", EXEC, "changed")
        for to in ("waiting", "approved", "executing"):
            with self.subTest(frm="cancelled", to=to):
                self.refused("UPDATE approval SET state = ? WHERE id = ?", (to, approved), MOVE)
        self.db.execute("UPDATE approval SET state = state WHERE id = ?", (approved,))   # no move, no refusal

    def test_a_decision_is_written_once_and_what_was_asked_does_not_change(self):
        approval_id = ask(self.db, self.alpha)
        approve(self.db, approval_id)
        for column, value in (("decided_by", "human:someone"), ("decided_at", utcnow()), ("review_seconds", 0.0)):
            with self.subTest(column=column):
                self.refused(f"UPDATE approval SET {column} = ? WHERE id = ?", (value, approval_id), "written once")
        for column, value in (("estimated_cost_usd", 0.5), ("actor", "human:owner"), ("source", "x"),
                              ("run_ref", "x")):
            with self.subTest(column=column):
                self.refused(f"UPDATE approval SET {column} = ? WHERE id = ?", (value, approval_id), "requested")

    def test_staleness_is_not_undone(self):
        claim = store.insert(self.db, "claim", {"project_id": self.alpha, "text": "c"}, tool())
        artifact = store.insert(self.db, "artifact", {"project_id": self.alpha, "run_id": None, "kind": "report",
                                                      "uri": "u", "sha256": "a" * 64, "bytes": 1, "format": "md"},
                                tool())
        for table, row_id in (("claim", claim), ("artifact", artifact)):
            self.db.execute(f"UPDATE {table} SET stale = 1, stale_reason = 'x' WHERE id = ?", (row_id,))
            with self.subTest(table=table):
                self.refused(f"UPDATE {table} SET stale = 0 WHERE id = ?", (row_id,), "not undone")

    def test_a_superseded_metric_stays_superseded(self):
        run = a_run(self.db, self.alpha)
        predictions = store.insert(self.db, "artifact", {"project_id": self.alpha, "run_id": run,
                                                         "kind": "predictions", "uri": "p", "sha256": "a" * 64,
                                                         "bytes": 1, "format": "csv"}, tool())
        metric = store.insert(self.db, "metric", {"project_id": self.alpha, "run_id": run,
                                                  "predictions_artifact_id": predictions, "name": "mse", "value": 0.5,
                                                  "scale": "original", "n_obs": 10, "formula_ref": "f",
                                                  "formula_sha256": "f" * 64}, tool())
        newer, _ = invalidation.correct_metric(self.db, self.alpha, metric, 0.75, "recomputed", tool())
        self.refused("UPDATE metric SET status = 'current' WHERE id = ?", (metric,), "stays superseded")
        current = self.db.query("SELECT id FROM metric WHERE run_id = ? AND name = 'mse' AND status = 'current'",
                                (run,))
        self.assertEqual(current, [{"id": newer}])

    def test_a_lesson_moves_only_along_its_status_machine(self):
        evidence = [{"type": "claim", "id": store.insert(self.db, "claim", {"project_id": self.alpha, "text": "c"},
                                                         tool())}]

        def propose(text):
            return lessons.propose(self.db, scope="project", project_id=self.alpha, text=text,
                                   conditions="always", evidence=evidence, prov=tool(name="tool:lessons"))

        rejected, revoked, proposed = (propose("Check the split before training."),
                                       propose("Seed every run of the grid."), propose("Log the commit."))
        lessons.decide(self.db, rejected, "rejected", HUMAN, "leaks the test set")
        lessons.decide(self.db, revoked, "approved", HUMAN, "ok")
        lessons.revoke(self.db, revoked, HUMAN, "wrong")
        for lesson_id, to in ((rejected, "approved"), (rejected, "proposed"), (revoked, "approved"),
                              (proposed, "revoked")):
            with self.subTest(lesson=lesson_id, to=to):
                self.refused("UPDATE lesson SET status = ? WHERE id = ?", (to, lesson_id), "not allowed")
        self.assertEqual(lessons.applicable(self.db, self.alpha, "agent:planner"), [])

    def test_a_run_that_ended_keeps_how_it_ended_and_no_run_is_deleted(self):
        running, failed = a_run(self.db, self.alpha, status="running"), a_run(self.db, self.alpha, status="failed")
        self.db.execute("UPDATE run SET status = 'completed', finished_at = ? WHERE id = ?", (utcnow(), running))
        for run_id, to in ((failed, "completed"), (failed, "running"), (running, "failed")):
            with self.subTest(run=run_id, to=to):
                self.refused("UPDATE run SET status = ? WHERE id = ?", (to, run_id), "ended")
        for column in ("actor", "source", "run_ref"):
            with self.subTest(column=column):
                self.refused(f"UPDATE run SET {column} = 'x' WHERE id = ?", (failed,), "immutable")
        self.refused("DELETE FROM run WHERE id = ?", (failed,), "cannot be deleted")
        self.assertEqual(count(self.db, "run"), 2)


class AppendOnly(unittest.TestCase):
    """core-P5: what decides how evidence is read is never edited or deleted behind the log."""

    def setUp(self):
        self.db, self.alpha, _ = world()

    def refused(self, sql, params=(), message=None):
        with self.assertRaisesRegex(sqlite3.IntegrityError, message or ""):
            self.db.execute(sql, params)

    def test_the_tables_that_decide_how_evidence_is_read_are_append_only(self):
        run = a_run(self.db, self.alpha)
        found = self.db.one("SELECT experiment_id, model_id, dataset_id FROM run WHERE id = ?", (run,))
        protocol = self.db.one("SELECT protocol_id FROM experiment WHERE id = ?", (found["experiment_id"],))
        analysis = store.insert(self.db, "analysis", {
            "project_id": self.alpha, "experiment_id": found["experiment_id"], "kind": "exploratory",
            "test": "diebold_mariano", "design_json": {}, "result_json": {"p_value": 0.2},
            "protocol_sha256": PROTOCOL_SHA, "deviation": "a second run after the result was seen"}, tool())
        dependency = store.insert(self.db, "dependency", {
            "project_id": self.alpha, "dependent_type": "artifact", "dependent_id": "art_x",
            "depends_on_type": "metric", "depends_on_id": "met_x"}, tool())
        budget = ledger.set_budget(self.db, scope="global", billing="api", limit_usd=1.0, prov=HUMAN)
        cases = {
            "analysis": (analysis, "kind = 'confirmatory', deviation = NULL, result_json = '{\"p_value\": 0.001}'"),
            "dependency": (dependency, "depends_on_id = 'met_y'"),
            "budget": (budget, "limit_usd = 1000000"),
            "dataset": (found["dataset_id"], "sha256 = 'x'"),
            "model": (found["model_id"], "role = 'baseline'"),
            "protocol": (protocol["protocol_id"], "signed = 1"),
            "experiment": (found["experiment_id"], "protocol_signed = 1"),
        }
        for table, (row_id, assignment) in cases.items():
            with self.subTest(table=table, statement="update"):
                self.refused(f"UPDATE {table} SET {assignment} WHERE id = ?", (row_id,), "append-only")
        self.refused("DELETE FROM analysis WHERE id = ?", (analysis,), "append-only")
        self.refused("DELETE FROM dependency WHERE id = ?", (dependency,), "append-only")
        self.refused("DELETE FROM budget WHERE id = ?", (budget,), "append-only")
        for table in ("dataset", "model", "protocol", "experiment"):
            self.db.execute("PRAGMA foreign_keys = OFF")     # the trigger answers, not the foreign key
            self.addCleanup(self.db.execute, "PRAGMA foreign_keys = ON")
            with self.subTest(table=table, statement="delete"):
                self.refused(f"DELETE FROM {table}", (), "append-only")
        self.assertEqual([count(self.db, t) for t in ("analysis", "dependency", "budget")], [1, 1, 1])
        # A ceiling still changes the way the ledger reads it: a new row.
        ledger.set_budget(self.db, scope="global", billing="api", limit_usd=2.0, prov=HUMAN)
        self.assertEqual(count(self.db, "budget"), 2)

    def test_a_submission_keeps_what_it_was_made_for(self):
        approval_id = ask(self.db, self.alpha)
        approve(self.db, approval_id)
        submission = execution.submit(self.db, FakeExecutor(), approval_id, SPEC, bundle=BUNDLE, cost_usd=1.0,
                                      protocol_sha256=PROTOCOL_SHA, prov=EXEC)["id"]
        for column in ("approval_id", "idempotency_key", "executor", "spec_sha256", "project_id", "actor"):
            with self.subTest(column=column):
                self.refused(f"UPDATE submission SET {column} = 'x' WHERE id = ?", (submission,), "immutable")
        self.refused("DELETE FROM submission WHERE id = ?", (submission,), "cannot be deleted")
        # What the executor reports still moves.
        self.db.execute("UPDATE submission SET state = 'running', remote_job_id = 'job-1', result_json = '{}', "
                        "updated_at = ? WHERE id = ?", (utcnow(), submission))

    def test_a_queue_item_keeps_its_approval_and_is_cancelled_not_deleted(self):
        approval_id = ask(self.db, self.alpha)
        approve(self.db, approval_id)
        other = ask(self.db, self.alpha, bundle={**BUNDLE, "data": "0" * 64})
        item = queue.enqueue(self.db, approval_id, HUMAN)
        for column, value in (("approval_id", other), ("project_id", "prj_x"), ("actor", "human:owner")):
            with self.subTest(column=column):
                self.refused(f"UPDATE queue_item SET {column} = ? WHERE id = ?", (value, item), "immutable")
        self.refused("DELETE FROM queue_item WHERE id = ?", (item,), "cannot be deleted")
        queue.reprioritize(self.db, item, 3, HUMAN)
        self.db.execute("UPDATE queue_item SET state = 'cancelled', state_reason = 'x', updated_at = ? WHERE id = ?",
                        (utcnow(), item))


class Migration(unittest.TestCase):
    def test_the_two_dialects_have_the_same_guards(self):
        files = sorted(path.name for path in (SQL_DIR / "sqlite").glob("014_*.sql"))
        self.assertEqual(files, sorted(path.name for path in (SQL_DIR / "postgres").glob("014_*.sql")))
        self.assertIn("014_state_guards.sql", files)
        for file in files:
            names = {folder: set(re.findall(r"CREATE TRIGGER (\w+)",
                                            (SQL_DIR / folder / file).read_text(encoding="utf-8")))
                     for folder in ("sqlite", "postgres")}
            with self.subTest(file=file):
                self.assertEqual(names["sqlite"],
                                 {name for name in names["postgres"] if not name.endswith("_no_truncate")})
                self.assertTrue(names["sqlite"])
        state = (SQL_DIR / "sqlite" / "014_state_guards.sql").read_text(encoding="utf-8")
        self.assertGreater(len(re.findall(r"CREATE TRIGGER", state)), 30)
        # Triggers only: no table or column changes, so there is no core file for these guards.
        self.assertFalse(list((SQL_DIR / "core").glob("014_*.sql")))

    def test_a_database_made_before_keeps_every_row_and_takes_the_guards(self):
        with temp_home() as home:
            db = Database(f"sqlite:///{Path(home) / 'before.sqlite'}")
            db._conn.execute("CREATE TABLE schema_migration "
                             "(name TEXT PRIMARY KEY, sha256 TEXT NOT NULL, applied_at TEXT NOT NULL)")
            for file in sorted((SQL_DIR / "core").glob("*.sql")) + sorted((SQL_DIR / "sqlite").glob("*.sql")):
                name = f"{file.parent.name}/{file.name}"
                if name in NEW:
                    continue
                text = file.read_text(encoding="utf-8")
                db._conn.executescript(text)
                db.execute("INSERT INTO schema_migration (name, sha256, applied_at) VALUES (?, ?, ?)",
                           (name, sha256_text_normalized(text), "2026-12-14T00:00:00Z"))
            project = store.ensure_project(db, "alpha", HUMAN)
            waiting = ask(db, project)
            approve(db, ask(db, project, bundle={**BUNDLE, "data": "0" * 64}))
            raw_insert(db, "approval", approval_row(project, state="approved"))   # what 014 would refuse now
            tables = ("approval", "decision", "claim", "audit_log")
            before = {table: db.query(f"SELECT * FROM {table} ORDER BY id" if table != "audit_log"
                                      else "SELECT * FROM audit_log ORDER BY seq") for table in tables}

            self.assertEqual(db.migrate(), list(NEW))

            after = {table: db.query(f"SELECT * FROM {table} ORDER BY id" if table != "audit_log"
                                     else "SELECT * FROM audit_log ORDER BY seq") for table in tables}
            self.assertEqual(after, before)
            self.assertEqual(audit.verify(db), (True, None))
            self.assertEqual(db.one("PRAGMA integrity_check")["integrity_check"], "ok")
            self.assertEqual(db.migrate(), [])
            with self.assertRaises(sqlite3.IntegrityError):
                raw_insert(db, "approval", approval_row(project, state="approved"))
            approve(db, waiting)
            self.assertEqual(state(db, waiting), "approved")
            db.close()


if __name__ == "__main__":
    unittest.main()
