"""Project in every reference (core-G2): a row of one project does not name a row of another.

ARCHITECTURE.md counts "project in every reference" among the rules every table follows, the
threat model says records are isolated per project, and 004 and 005 keep it for claim evidence
and the literature tables. Migration 014 keeps it for the tables of 001, which name each other
by id alone. Each case is tried through `store.insert` (a tool with a bug) and as a raw statement.
"""
import sqlite3
import unittest
from uuid import uuid4

from _runs import a_run
from _util import BUNDLE, HUMAN, PROTOCOL_SHA, agent, tool, world

from auditpapers import approvals, lessons, store
from auditpapers.ids import new_id, utcnow

TOOL = tool()


def records(db, project) -> dict:
    """One row of each kind a reference can name, all of `project`."""
    run = a_run(db, project)
    found = db.one("SELECT experiment_id, model_id, dataset_id FROM run WHERE id = ?", (run,))
    protocol = db.one("SELECT protocol_id FROM experiment WHERE id = ?", (found["experiment_id"],))["protocol_id"]
    artifact = store.insert(db, "artifact", {"project_id": project, "run_id": run, "kind": "predictions", "uri": "p",
                                             "sha256": "a" * 64, "bytes": 1, "format": "csv"}, TOOL)
    metric = store.insert(db, "metric", {"project_id": project, "run_id": run, "predictions_artifact_id": artifact,
                                         "name": "mse", "value": 0.5, "scale": "original", "n_obs": 10,
                                         "formula_ref": "f", "formula_sha256": "f" * 64}, TOOL)
    approval = approvals.request(db, project_id=project, gate=3, action="run_experiment", subject_type="experiment",
                                 subject_id=found["experiment_id"], bundle=BUNDLE, max_budget_usd=5.0,
                                 protocol_sha256=PROTOCOL_SHA, prov=agent("agent:planner"))
    evidence = [{"type": "metric", "id": metric}]
    lesson = lessons.propose(db, scope="project", project_id=project, text=f"Check the split of {project}.",
                             conditions="always", evidence=evidence, prov=tool(name="tool:lessons"))
    return {"run": run, "experiment": found["experiment_id"], "model": found["model_id"],
            "dataset": found["dataset_id"], "protocol": protocol, "artifact": artifact, "metric": metric,
            "approval": approval, "lesson": lesson}


def rows(project, names) -> dict:
    """A row of each guarded kind for `project`, naming the records in `names` (of any project)."""
    return {
        "experiment": {"project_id": project, "name": "e2", "protocol_id": names["protocol"], "branch": None},
        "run": {"project_id": project, "experiment_id": names["experiment"], "model_id": names["model"],
                "dataset_id": names["dataset"], "status": "completed", "seed": 2, "config_json": {},
                "config_sha256": "f" * 64, "code_commit": None, "code_tree_sha256": "c" * 64, "code_dirty": 0,
                "env_json": {}, "executor": "local-cpu", "started_at": utcnow(), "finished_at": utcnow()},
        "artifact": {"project_id": project, "run_id": names["run"], "kind": "log", "uri": "l", "sha256": "b" * 64,
                     "bytes": 1, "format": "json"},
        "metric": {"project_id": project, "run_id": names["run"], "predictions_artifact_id": names["artifact"],
                   "name": "mae", "value": 0.4, "scale": "original", "n_obs": 10, "formula_ref": "f",
                   "formula_sha256": "f" * 64, "supersedes_id": names["metric"]},
        "claim": {"project_id": project, "experiment_id": names["experiment"], "text": "Linear wins."},
        "analysis": {"project_id": project, "experiment_id": names["experiment"], "kind": "exploratory",
                     "test": "diebold_mariano", "design_json": {}, "result_json": {}, "protocol_sha256": PROTOCOL_SHA,
                     "deviation": "a test of the scope rule"},
        "decision": {"project_id": project, "subject_type": "experiment", "subject_id": "exp_x",
                     "verdict": "deferred", "approval_id": names["approval"]},
        "submission": {"project_id": project, "approval_id": names["approval"], "idempotency_key": uuid4().hex,
                       "executor": "fake", "state": "intent", "updated_at": utcnow(), "spec_sha256": "s" * 64},
        "queue_item": {"project_id": project, "approval_id": names["approval"], "state": "queued",
                       "updated_at": utcnow()},
        "lesson": {"scope": "project", "project_id": project, "text": "Check the split twice.", "conditions": "always",
                   "evidence_json": [], "fingerprint": uuid4().hex, "supersedes_id": names["lesson"]},
    }


def writer(table):
    return HUMAN if table == "decision" else TOOL


def raw(table, row) -> tuple[str, list]:
    stamp = {"actor": writer(table).actor, "source": "tests", "run_ref": "run_test", "created_at": utcnow()}
    full = {"id": new_id("raw"), **row, **stamp}
    full = {key: (str(value) if isinstance(value, dict | list) else value) for key, value in full.items()}
    return (f"INSERT INTO {table} ({', '.join(full)}) VALUES ({', '.join('?' for _ in full)})",
            list(full.values()))


class ProjectScope(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, self.beta = world()
        self.mine, self.theirs = records(self.db, self.alpha), records(self.db, self.beta)

    def count(self, table):
        return self.db.one(f"SELECT COUNT(*) AS n FROM {table}")["n"]

    def test_a_row_naming_a_record_of_another_project_is_refused(self):
        for table, row in rows(self.alpha, self.theirs).items():
            before = self.count(table)
            with (self.subTest(table=table, path="store"),
                  self.assertRaisesRegex(sqlite3.IntegrityError, "of another project")):
                store.insert(self.db, table, row, writer(table))
            with (self.subTest(table=table, path="raw"),
                  self.assertRaisesRegex(sqlite3.IntegrityError, "of another project")):
                self.db.execute(*raw(table, rows(self.alpha, self.theirs)[table]))
            with self.subTest(table=table, path="nothing written"):
                self.assertEqual(self.count(table), before)

    def test_each_reference_is_checked_on_its_own(self):
        cases = {"run": ("experiment", "model", "dataset"), "metric": ("run", "artifact", "metric")}
        for table, references in cases.items():
            for reference in references:
                names = {**self.mine, reference: self.theirs[reference]}
                with (self.subTest(table=table, reference=reference),
                      self.assertRaisesRegex(sqlite3.IntegrityError, "of another project")):
                    store.insert(self.db, table, rows(self.alpha, names)[table], TOOL)

    def test_a_row_naming_records_of_its_own_project_is_written(self):
        for table, row in rows(self.alpha, self.mine).items():
            with self.subTest(table=table):
                store.insert(self.db, table, row, writer(table))
        # A reference to nothing is not a reference to another project.
        store.insert(self.db, "claim", {"project_id": self.alpha, "experiment_id": None, "text": "c"}, TOOL)
        store.insert(self.db, "artifact", {"project_id": self.alpha, "run_id": None, "kind": "report", "uri": "r",
                                           "sha256": "c" * 64, "bytes": 1, "format": "md"}, TOOL)

    def test_a_claim_or_a_lesson_is_not_moved_to_a_record_of_another_project(self):
        claim = store.insert(self.db, "claim", {"project_id": self.alpha, "experiment_id": self.mine["experiment"],
                                                "text": "Linear wins."}, TOOL)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "of another project"):
            self.db.execute("UPDATE claim SET experiment_id = ? WHERE id = ?", (self.theirs["experiment"], claim))
        with self.assertRaisesRegex(sqlite3.IntegrityError, "of another project"):
            self.db.execute("UPDATE lesson SET supersedes_id = ? WHERE id = ?",
                            (self.theirs["lesson"], self.mine["lesson"]))
        self.db.execute("UPDATE claim SET experiment_id = NULL WHERE id = ?", (claim,))
        self.assertEqual(self.db.one("SELECT experiment_id FROM claim WHERE id = ?", (claim,))["experiment_id"], None)


if __name__ == "__main__":
    unittest.main()
