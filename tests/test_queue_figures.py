import json
import unittest
from pathlib import Path
from unittest import mock

from _util import (
    BUNDLE,
    DRAFT_PROTOCOL_DIR,
    HUMAN,
    PROTOCOL_SHA,
    ROOT,
    SMOKE,
    agent,
    memory_db,
    temp_home,
    tool,
    world,
)
from test_views_results import STUDY_BODY, Records

from auditpapers import approvals, figures, invalidation, ledger, pilot, queue

RUNNER = tool(name="tool:executor")


def approved(db, project, *, config, cost=0.0, gate=3):
    approval_id = approvals.request(
        db, project_id=project, gate=gate, action="run_experiment", subject_type="experiment", subject_id="exp_" + config[0],
        bundle={**BUNDLE, "config": config * 64}, max_budget_usd=10.0, estimated_cost_usd=cost,
        protocol_sha256=PROTOCOL_SHA, prov=agent("agent:planner"))
    approvals.decide(db, approval_id, verdict="approved", prov=HUMAN, review_seconds=30)
    return approval_id


class Queue(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, self.beta = world()
        ledger.set_project_status(self.db, self.beta, "paused", HUMAN, reason="one project at a time")

    def test_only_approved_work_enters_and_agents_cannot_queue(self):
        waiting = approvals.request(self.db, project_id=self.alpha, gate=3, action="run", subject_type="experiment",
                                    subject_id="e", bundle=BUNDLE, max_budget_usd=1, protocol_sha256=PROTOCOL_SHA,
                                    prov=agent("agent:planner"))
        with self.assertRaises(queue.QueueError):
            queue.enqueue(self.db, waiting, HUMAN)
        ok = approved(self.db, self.alpha, config="1")
        with self.assertRaises(queue.QueueError):
            queue.enqueue(self.db, ok, agent("agent:planner"), priority=99)
        self.assertEqual(queue.enqueue(self.db, ok, HUMAN), queue.enqueue(self.db, ok, HUMAN))

    def test_stale_candidate_is_not_handed_out_twice(self):
        from unittest.mock import patch

        queue.enqueue(self.db, approved(self.db, self.alpha, config="1"), HUMAN)
        candidates = queue.waiting(self.db)
        self.assertIsNotNone(queue.next_item(self.db, RUNNER))
        with patch.object(queue, "waiting", return_value=candidates):
            self.assertIsNone(queue.next_item(self.db, RUNNER))

    def test_higher_priority_first_then_oldest(self):
        a = queue.enqueue(self.db, approved(self.db, self.alpha, config="1"), HUMAN, priority=0)
        b = queue.enqueue(self.db, approved(self.db, self.alpha, config="2"), HUMAN, priority=5)
        c = queue.enqueue(self.db, approved(self.db, self.alpha, config="3"), HUMAN, priority=0)
        self.assertEqual([r["id"] for r in queue.waiting(self.db)], [b, a, c])
        served = [queue.next_item(self.db, RUNNER)["id"] for _ in range(3)]
        self.assertEqual(served, [b, a, c])
        self.assertIsNone(queue.next_item(self.db, RUNNER))

    def test_only_a_human_changes_priority(self):
        a = queue.enqueue(self.db, approved(self.db, self.alpha, config="1"), HUMAN)
        b = queue.enqueue(self.db, approved(self.db, self.alpha, config="2"), HUMAN)
        with self.assertRaises(queue.QueueError):
            queue.reprioritize(self.db, b, 9, RUNNER)
        queue.reprioritize(self.db, b, 9, HUMAN)
        self.assertEqual(queue.next_item(self.db, RUNNER)["id"], b)
        self.assertEqual(queue.next_item(self.db, RUNNER)["id"], a)

    def test_cancelled_approval_is_dropped_from_the_queue(self):
        approval_id = approved(self.db, self.alpha, config="1")
        item = queue.enqueue(self.db, approval_id, HUMAN)
        approvals.invalidate(self.db, approval_id, "artifact changed", RUNNER)
        self.assertIsNone(queue.next_item(self.db, RUNNER))
        row = self.db.one("SELECT state, state_reason FROM queue_item WHERE id = ?", (item,))
        self.assertEqual(row["state"], "cancelled")
        self.assertIn("cancelled", row["state_reason"])

    def test_work_that_does_not_fit_the_budget_waits(self):
        costly = queue.enqueue(self.db, approved(self.db, self.alpha, config="1", cost=2.0), HUMAN, priority=9)
        free = queue.enqueue(self.db, approved(self.db, self.alpha, config="2"), HUMAN)
        self.assertEqual(queue.next_item(self.db, RUNNER)["id"], free)        # no gpu budget set: costly waits
        self.assertIsNone(queue.next_item(self.db, RUNNER))
        for scope, project in (("global", None), ("project", self.alpha)):
            ledger.set_budget(self.db, scope=scope, billing="gpu", limit_usd=5.0, prov=HUMAN, project_id=project)
        self.assertEqual(queue.next_item(self.db, RUNNER)["id"], costly)

    def test_paused_project_waits_and_too_many_active_projects_block(self):
        item = queue.enqueue(self.db, approved(self.db, self.beta, config="1"), HUMAN)
        self.assertIsNone(queue.next_item(self.db, RUNNER))
        # Sweep S-115: the skip left no trace, so nothing said why the item did not start.
        skipped = self.db.one("SELECT details_json, project_id FROM audit_log WHERE action = 'queue:skipped' "
                              "AND subject_id = ?", (item,))
        self.assertIn("paused", skipped["details_json"])
        self.assertEqual(skipped["project_id"], self.beta)          # sweep S-094
        ledger.set_project_status(self.db, self.beta, "active", HUMAN)
        with self.assertRaises(ledger.BudgetExceeded):
            queue.next_item(self.db, RUNNER, active_projects_limit=1)
        taken = queue.next_item(self.db, RUNNER, active_projects_limit=2)
        self.assertEqual((taken["id"], taken["state"]), (item, "started"))

    def test_pausing_a_project_unblocks_the_queue_and_is_audited(self):
        # core-G5: the refusal says "pause one", and pausing used to need a raw UPDATE with no audit entry.
        ledger.set_project_status(self.db, self.beta, "active", HUMAN)
        item = queue.enqueue(self.db, approved(self.db, self.alpha, config="1"), HUMAN)
        with self.assertRaisesRegex(ledger.BudgetExceeded, "pause one"):
            queue.next_item(self.db, RUNNER, active_projects_limit=1)
        self.assertTrue(ledger.set_project_status(self.db, self.beta, "paused", HUMAN, reason="alpha first"))
        self.assertEqual(queue.next_item(self.db, RUNNER, active_projects_limit=1)["id"], item)
        entries = self.db.query("SELECT actor, action, subject_type, subject_id, project_id, details_json FROM audit_log "
                                "WHERE subject_type = 'project' AND subject_id = ? AND action LIKE 'project:%' "
                                "ORDER BY seq", (self.beta,))
        self.assertEqual([(e["actor"], e["action"], e["project_id"]) for e in entries],
                         [("human:owner", "project:paused", self.beta), ("human:owner", "project:active", self.beta),
                          ("human:owner", "project:paused", self.beta)])
        self.assertEqual(json.loads(entries[-1]["details_json"])["from"], "active")
        self.assertEqual(json.loads(entries[-1]["details_json"])["reason"], "alpha first")

    def test_finish(self):
        item = queue.enqueue(self.db, approved(self.db, self.alpha, config="1"), HUMAN)
        queue.next_item(self.db, RUNNER)
        queue.finish(self.db, item, RUNNER)
        with self.assertRaises(queue.QueueError):
            queue.finish(self.db, item, RUNNER)


class ProjectStatus(unittest.TestCase):
    """ledger.set_project_status: how a human pauses, resumes or archives a project (core-G5)."""

    def setUp(self):
        self.db, self.alpha, self.beta = world()

    def entries(self):
        return self.db.one("SELECT COUNT(*) AS n FROM audit_log WHERE action LIKE 'project:%'")["n"]

    def status(self, project):
        return self.db.one("SELECT status FROM project WHERE id = ?", (project,))["status"]

    def test_archived_projects_are_not_active(self):
        ledger.set_project_status(self.db, self.alpha, "archived", HUMAN)
        self.assertEqual(ledger.active_projects(self.db), ["beta"])

    def test_the_same_status_again_writes_nothing(self):
        self.assertFalse(ledger.set_project_status(self.db, self.alpha, "active", HUMAN))
        self.assertEqual(self.entries(), 0)

    def test_refusals_change_nothing(self):
        for prov, project, status, error in ((agent("agent:planner"), self.alpha, "paused", PermissionError),
                                             (RUNNER, self.alpha, "paused", PermissionError),
                                             (HUMAN, self.alpha, "closed", ValueError),
                                             (HUMAN, "prj_unknown", "paused", ValueError)):
            with self.subTest(actor=prov.actor, status=status), self.assertRaises(error):
                ledger.set_project_status(self.db, project, status, prov)
        self.assertEqual((self.status(self.alpha), self.status(self.beta), self.entries()), ("active", "active", 0))

    def test_a_failed_audit_entry_leaves_the_status_unchanged(self):
        with mock.patch.object(ledger.audit, "append", side_effect=RuntimeError("audit down")), \
                self.assertRaises(RuntimeError):
            ledger.set_project_status(self.db, self.alpha, "paused", HUMAN)
        self.assertEqual(self.status(self.alpha), "active")


class ReviewMinutesBySubject(unittest.TestCase):
    def test_minutes_add_up_across_the_gates_of_one_experiment(self):
        db, alpha, _ = world()
        for gate, config in ((1, "1"), (3, "2")):
            approval_id = approvals.request(
                db, project_id=alpha, gate=gate, action="x", subject_type="experiment", subject_id="exp_a",
                bundle={**BUNDLE, "config": config * 64}, max_budget_usd=1, protocol_sha256=PROTOCOL_SHA,
                prov=agent("agent:planner"))
            approvals.decide(db, approval_id, verdict="approved", prov=HUMAN, review_seconds=90)
        rows = approvals.review_minutes_by_subject(db, alpha)
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["subject_id"], rows[0]["decisions"]), ("exp_a", 2))
        self.assertAlmostEqual(rows[0]["minutes"], 3.0)


def _has_matplotlib() -> bool:
    try:
        import matplotlib  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(_has_matplotlib(), "matplotlib not installed")
class Figures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = temp_home()
        cls.home = cls._tmp.name
        cls.db = memory_db()
        state = pilot.code_state(ROOT)
        with mock.patch.object(pilot, "code_state", lambda repo_root=None: dict(state)):
            cls.outcome = pilot.run_pilot(cls.db, DRAFT_PROTOCOL_DIR, cls.home, data="synthetic", overrides=SMOKE,
                                          synthetic_rows=1000, repo_root=ROOT)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_metric_figure_is_an_artifact_tied_to_its_metrics(self):
        o = self.outcome
        out = figures.metric_by_run(self.db, o.project_id, o.experiment_id, self.home)
        self.assertEqual(Path(out["path"]).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(len(out["metric_ids"]), 3)
        row = self.db.one("SELECT kind, stale FROM artifact WHERE id = ?", (out["artifact_id"],))
        self.assertEqual((row["kind"], row["stale"]), ("figure", 0))
        # Correcting one of the metrics it shows makes the figure stale.
        invalidation.correct_metric(self.db, o.project_id, out["metric_ids"][0], 9.9, "test correction", tool())
        self.assertEqual(self.db.one("SELECT stale FROM artifact WHERE id = ?", (out["artifact_id"],))["stale"], 1)

    def test_a_figure_drawn_again_leaves_the_file_of_the_earlier_one_as_it_was_recorded(self):
        """Sweep S-010: a figure had one fixed file name, so drawing it again replaced the bytes an earlier
        artifact row had hashed."""
        from auditpapers.hashing import sha256_file
        o, home = self.outcome, Path(self.home)
        first = figures.metric_by_run(self.db, o.project_id, o.experiment_id, home)
        current = self.db.one("SELECT id FROM metric WHERE id IN ({}) AND status = 'current'".format(
            ", ".join("?" * len(first["metric_ids"]))), tuple(first["metric_ids"]))["id"]
        invalidation.correct_metric(self.db, o.project_id, current, 7.7, "another test correction", tool())
        second = figures.metric_by_run(self.db, o.project_id, o.experiment_id, home)
        self.assertNotEqual(second["path"], first["path"])
        for found in (first, second):
            row = self.db.one("SELECT uri, sha256 FROM artifact WHERE id = ?", (found["artifact_id"],))
            self.assertEqual((home / row["uri"]).as_posix(), Path(found["path"]).as_posix())
            self.assertEqual(sha256_file(found["path"]), row["sha256"])

    def test_a_figure_that_cannot_be_registered_leaves_no_file(self):
        o = self.outcome
        # A value no figure was drawn from yet, so the file would be a new one.
        current = self.db.one("SELECT m.id FROM metric m JOIN run r ON r.id = m.run_id WHERE r.experiment_id = ? "
                              "AND m.status = 'current' AND m.name = 'mse' ORDER BY m.id LIMIT 1",
                              (o.experiment_id,))["id"]
        invalidation.correct_metric(self.db, o.project_id, current, 5.5, "a value not drawn yet", tool())
        def files():       # files only: the folder of the experiment may be made, and is no figure
            return sorted(path for path in (Path(self.home) / "figures").rglob("*") if path.is_file())

        before = files()
        with mock.patch.object(figures.store, "insert", side_effect=RuntimeError("the database is busy")), \
                self.assertRaises(RuntimeError):
            figures.metric_by_run(self.db, o.project_id, o.experiment_id, self.home)
        self.assertEqual(files(), before)

    def test_forecast_figure_reads_the_saved_table_and_refuses_a_tampered_one(self):
        o = self.outcome
        run = o.runs[2]
        out = figures.forecast_example(self.db, o.project_id, run["run_id"], self.home)
        self.assertTrue(Path(out["path"]).exists())
        table = Path(self.home) / run["predictions_uri"]
        table.write_bytes(table.read_bytes() + b"\n")
        with self.assertRaises(RuntimeError):
            figures.forecast_example(self.db, o.project_id, run["run_id"], self.home)

    def test_a_prediction_table_no_longer_in_the_home_is_refused_in_words(self):
        """Final review R-0599: a missing prediction table ended `figures forecast` in a FileNotFoundError traceback."""
        o = self.outcome
        run = o.runs[1]
        table = Path(self.home) / run["predictions_uri"]
        aside = table.with_name(table.name + ".aside")
        table.rename(aside)
        self.addCleanup(aside.rename, table)
        with self.assertRaises(RuntimeError) as raised:
            figures.forecast_example(self.db, o.project_id, run["run_id"], self.home)
        self.assertIn("no longer in the home", str(raised.exception))

    def test_unknown_experiment_or_run(self):
        with self.assertRaises(ValueError):
            figures.metric_by_run(self.db, self.outcome.project_id, "exp_none", self.home)
        with self.assertRaises(ValueError):
            figures.forecast_example(self.db, self.outcome.project_id, "run_none", self.home)


@unittest.skipUnless(_has_matplotlib(), "matplotlib not installed")
class FiguresOfAStudy(unittest.TestCase):
    """walkthrough-P2: a study's tuning runs record test metrics, and they are not results."""

    def test_only_the_current_metrics_of_completed_final_runs_are_drawn(self):
        db, alpha, _ = world()
        records = Records(db, alpha, body=STUDY_BODY)
        grid = records.grid()
        records.run("DLinear", 2024, {"mse": 0.2}, key="run-2024", status="failed")
        corrected, _ = invalidation.correct_metric(db, alpha, grid["final"][0], 0.39, "recomputed", tool())
        expected = {corrected, *grid["final"][1:]}
        with temp_home() as home:
            out = figures.metric_by_run(db, alpha, records.experiment, home)
        self.assertEqual(set(out["metric_ids"]), expected)
        drawn = db.query("SELECT depends_on_id FROM dependency WHERE dependent_type = 'artifact' "
                         "AND dependent_id = ?", (out["artifact_id"],))
        self.assertEqual({row["depends_on_id"] for row in drawn}, expected)

    def test_an_experiment_with_tuning_runs_only_has_nothing_to_draw(self):
        db, alpha, _ = world()
        records = Records(db, alpha, body=STUDY_BODY)
        records.run("DLinear", 2021, {"mse": 0.37}, key="tune-only")
        with temp_home() as home, self.assertRaisesRegex(ValueError, "final run"):
            figures.metric_by_run(db, alpha, records.experiment, home)


if __name__ == "__main__":
    unittest.main()
