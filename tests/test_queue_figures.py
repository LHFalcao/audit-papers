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
        self.db.execute("UPDATE project SET status = 'paused' WHERE id = ?", (self.beta,))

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
        self.db.execute("UPDATE project SET status = 'active' WHERE id = ?", (self.beta,))
        with self.assertRaises(ledger.BudgetExceeded):
            queue.next_item(self.db, RUNNER, active_projects_limit=1)
        self.assertEqual(queue.next_item(self.db, RUNNER, active_projects_limit=2)["id"], item)

    def test_finish(self):
        item = queue.enqueue(self.db, approved(self.db, self.alpha, config="1"), HUMAN)
        queue.next_item(self.db, RUNNER)
        queue.finish(self.db, item, RUNNER)
        with self.assertRaises(queue.QueueError):
            queue.finish(self.db, item, RUNNER)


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

    def test_forecast_figure_reads_the_saved_table_and_refuses_a_tampered_one(self):
        o = self.outcome
        run = o.runs[2]
        out = figures.forecast_example(self.db, o.project_id, run["run_id"], self.home)
        self.assertTrue(Path(out["path"]).exists())
        table = Path(self.home) / run["predictions_uri"]
        table.write_bytes(table.read_bytes() + b"\n")
        with self.assertRaises(RuntimeError):
            figures.forecast_example(self.db, o.project_id, run["run_id"], self.home)

    def test_unknown_experiment_or_run(self):
        with self.assertRaises(ValueError):
            figures.metric_by_run(self.db, self.outcome.project_id, "exp_none", self.home)
        with self.assertRaises(ValueError):
            figures.forecast_example(self.db, self.outcome.project_id, "run_none", self.home)


if __name__ == "__main__":
    unittest.main()
