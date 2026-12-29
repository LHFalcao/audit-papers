import json
import sqlite3
import unittest
from pathlib import Path

from _util import BUNDLE, HUMAN, PROTOCOL_SHA, agent, temp_home, tool, world

from auditpapers import approvals, audit, execution, hashing, ledger, lessons, memory, store
from auditpapers.executors.base import Capabilities, FakeExecutor, JobSpec, NotSupported
from auditpapers.ids import utcnow

SPEC = JobSpec(run_id="run_test", code_dir=".", entrypoint="train.py", code_sha256=BUNDLE["code"],
               expected_outputs=("predictions.csv",))
EXEC = tool(name="tool:executor")
PROPOSER = tool(name="tool:lessons")


def evidence_artifact(db, project):
    return store.insert(db, "artifact", {"project_id": project, "run_id": None, "kind": "report", "uri": "u",
                                         "sha256": "a" * 64, "bytes": 1, "format": "md"}, tool())


def month_now() -> str:
    return utcnow()[:7]


def ask(db, project, *, requester=None, bundle=BUNDLE, budget=5.0, gate=3):
    return approvals.request(db, project_id=project, gate=gate, action="run_experiment", subject_type="experiment",
                             subject_id="exp_x", bundle=bundle, max_budget_usd=budget,
                             protocol_sha256=PROTOCOL_SHA, prov=requester or agent("agent:planner"))


def approve(db, approval_id, seconds=120.0):
    return approvals.decide(db, approval_id, verdict="approved", prov=HUMAN, review_seconds=seconds, rationale="ok")


def run(db, executor, approval_id, *, bundle=BUNDLE, cost=1.0, protocol=PROTOCOL_SHA):
    return execution.submit(db, executor, approval_id, SPEC, bundle=bundle, cost_usd=cost,
                            protocol_sha256=protocol, prov=EXEC)


class Approvals(unittest.TestCase):
    def test_decision_states_require_the_decision_path(self):
        approval_id = ask(self.db, self.alpha)
        with self.assertRaises(approvals.ApprovalError):
            approvals.transition(self.db, approval_id, "approved", EXEC)
        self.assertEqual(approvals.get(self.db, approval_id)["state"], "waiting")

    def test_only_execution_gate_can_start_a_job(self):
        request = ask(self.db, self.alpha, gate=2)
        approve(self.db, request)
        with self.assertRaises(approvals.ApprovalError):
            run(self.db, FakeExecutor(), request)

    def test_nonfinite_or_negative_execution_cost_is_refused(self):
        for cost in (-1., float("nan")):
            with self.subTest(cost=cost):
                db, project, _ = world()
                request = ask(db, project, gate=3)
                approve(db, request)
                with self.assertRaises(approvals.ApprovalError):
                    run(db, FakeExecutor(), request, cost=cost)

    def test_new_budget_needs_a_new_request(self):
        self.assertNotEqual(ask(self.db, self.alpha, budget=1), ask(self.db, self.alpha, budget=2))


    def setUp(self):
        self.db, self.alpha, self.beta = world()

    def test_request_is_idempotent(self):
        first = ask(self.db, self.alpha)
        self.assertEqual(ask(self.db, self.alpha), first)
        self.assertEqual(len(approvals.pending(self.db)), 1)

    def test_only_a_human_decides_and_never_the_author(self):
        approval_id = ask(self.db, self.alpha)
        with self.assertRaises(approvals.ApprovalError):
            approvals.decide(self.db, approval_id, verdict="approved", prov=agent("agent:reviewer"), review_seconds=1)
        own = ask(self.db, self.alpha, requester=HUMAN, bundle={**BUNDLE, "code": "a" * 64})
        with self.assertRaises(approvals.SelfApproval):
            approvals.decide(self.db, own, verdict="approved", prov=HUMAN, review_seconds=1)

    def test_agents_cannot_move_an_approval(self):
        approval_id = ask(self.db, self.alpha)
        approve(self.db, approval_id)
        with self.assertRaises(approvals.ApprovalError):
            approvals.transition(self.db, approval_id, "executing", agent("agent:programmer"))
        self.assertEqual(approvals.get(self.db, approval_id)["state"], "approved")

    def test_rejection_is_final_and_blocks_execution(self):
        approval_id = ask(self.db, self.alpha)
        approvals.decide(self.db, approval_id, verdict="rejected", prov=HUMAN, review_seconds=30, rationale="no")
        with self.assertRaises(approvals.InvalidTransition):
            approve(self.db, approval_id)
        with self.assertRaises(approvals.ApprovalError):
            run(self.db, FakeExecutor(), approval_id)

    def test_nothing_runs_while_waiting(self):
        executor = FakeExecutor()
        with self.assertRaises(approvals.ApprovalError):
            run(self.db, executor, ask(self.db, self.alpha))
        self.assertEqual(executor.submit_calls, 0)

    def test_a_decision_is_recorded_with_the_hash_that_was_approved(self):
        approval_id = ask(self.db, self.alpha)
        decision_id = approve(self.db, approval_id)
        decision = self.db.one("SELECT * FROM decision WHERE id = ?", (decision_id,))
        self.assertEqual(decision["subject_sha256"], approvals.bundle_sha256(BUNDLE))
        self.assertEqual(decision["actor"], "human:owner")

    def test_review_time_is_reported_per_project_and_gate(self):
        approve(self.db, ask(self.db, self.alpha, gate=2), seconds=120)
        approve(self.db, ask(self.db, self.alpha, gate=2, bundle={**BUNDLE, "config": "0" * 64}), seconds=60)
        approve(self.db, ask(self.db, self.beta, gate=3), seconds=30)
        rows = {(r["project"], r["gate"]): r for r in approvals.review_minutes(self.db)}
        self.assertEqual(rows[("alpha", 2)]["decisions"], 2)
        self.assertAlmostEqual(rows[("alpha", 2)]["minutes"], 3.0)
        self.assertAlmostEqual(rows[("beta", 3)]["minutes"], 0.5)

    # tests-suite-P3: the four protections of a request that no other test reached.
    def test_a_bundle_without_code_data_and_config_hashes_is_refused(self):
        for missing in ("code", "data", "config"):
            with self.subTest(missing=missing), self.assertRaisesRegex(approvals.ApprovalError, "bundle must carry"):
                ask(self.db, self.alpha, bundle={**BUNDLE, missing: ""})
        with self.assertRaisesRegex(approvals.ApprovalError, "bundle must carry"):
            ask(self.db, self.alpha, bundle={})
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM approval")["n"], 0)

    def test_an_explicit_key_of_another_artifact_is_refused(self):
        def keyed(bundle, budget=5.0):
            return approvals.request(self.db, project_id=self.alpha, gate=3, action="run_experiment",
                                     subject_type="experiment", subject_id="exp_x", bundle=bundle,
                                     max_budget_usd=budget, protocol_sha256=PROTOCOL_SHA,
                                     prov=agent("agent:planner"), idempotency_key="retry-1")
        first = keyed(BUNDLE)
        self.assertEqual(keyed(BUNDLE), first)
        for bundle, budget in (({**BUNDLE, "code": "a" * 64}, 5.0), (BUNDLE, 6.0)):
            with self.subTest(budget=budget), \
                    self.assertRaisesRegex(approvals.ApprovalError, "different artifact"):
                keyed(bundle, budget)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM approval")["n"], 1)

    def test_a_request_of_the_earlier_key_is_reused_only_for_the_same_identity(self):
        # A request of an earlier release has the key of the project, gate, action, subject and
        # bundle alone; it is reused only when the ceiling, the requester and the protocol match.
        first = ask(self.db, self.alpha)
        old_key = hashing.sha256_json([self.alpha, 3, "run_experiment", "experiment", "exp_x",
                                       approvals.bundle_sha256(BUNDLE)])
        self.db.execute("DROP TRIGGER approval_bundle_immutable")       # make it a row of the earlier release
        self.db.execute("UPDATE approval SET idempotency_key = ? WHERE id = ?", (old_key, first))
        self.assertEqual(ask(self.db, self.alpha), first)
        others = {
            "budget": ask(self.db, self.alpha, budget=6.0),
            "requester": ask(self.db, self.alpha, requester=agent("agent:programmer")),
            "protocol": approvals.request(self.db, project_id=self.alpha, gate=3, action="run_experiment",
                                          subject_type="experiment", subject_id="exp_x", bundle=BUNDLE,
                                          max_budget_usd=5.0, protocol_sha256="8" * 64,
                                          prov=agent("agent:planner")),
        }
        for what, approval_id in others.items():
            with self.subTest(changed=what):
                self.assertNotEqual(approval_id, first)
        self.assertEqual(len(set(others.values())), 3)

    def test_a_negative_review_time_is_refused(self):
        approval_id = ask(self.db, self.alpha)
        with self.assertRaisesRegex(approvals.ApprovalError, "negative"):
            approve(self.db, approval_id, seconds=-1)
        self.assertEqual(approvals.get(self.db, approval_id)["state"], "waiting")
        self.assertIsNone(self.db.one("SELECT id FROM decision WHERE approval_id = ?", (approval_id,)))

    def test_every_state_change_is_in_the_event_history_and_the_audit_log(self):
        approval_id = ask(self.db, self.alpha)
        approve(self.db, approval_id)
        states = [e["to_state"] for e in self.db.query(
            "SELECT to_state FROM approval_event WHERE approval_id = ? ORDER BY created_at, id", (approval_id,))]
        self.assertEqual(sorted(states), ["approved", "waiting"])
        self.assertEqual(audit.verify(self.db), (True, None))


class StaleApprovals(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, _ = world()
        self.approval_id = ask(self.db, self.alpha)
        approve(self.db, self.approval_id)
        self.executor = FakeExecutor()

    def _assert_cancelled(self, pattern, **changed):
        with self.assertRaisesRegex(approvals.StaleApproval, pattern):
            run(self.db, self.executor, self.approval_id, **changed)
        row = approvals.get(self.db, self.approval_id)
        self.assertEqual(row["state"], "cancelled")
        self.assertRegex(row["state_reason"], pattern)
        self.assertEqual(self.executor.submit_calls, 0)
        with self.assertRaises(approvals.ApprovalError):          # the old yes is gone for good
            run(self.db, self.executor, self.approval_id)

    def test_code_changed_after_approval(self):
        self._assert_cancelled("code", bundle={**BUNDLE, "code": "e" * 64})

    def test_data_changed_after_approval(self):
        self._assert_cancelled("data", bundle={**BUNDLE, "data": "e" * 64})

    def test_config_changed_after_approval(self):
        self._assert_cancelled("config", bundle={**BUNDLE, "config": "e" * 64})

    def test_protocol_changed_after_approval(self):
        self._assert_cancelled("protocol", protocol="1" * 64)

    def test_cost_above_the_approved_ceiling(self):
        self._assert_cancelled("ceiling", cost=5.01)


class Execution(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, _ = world()
        self.approval_id = ask(self.db, self.alpha)
        approve(self.db, self.approval_id)

    def test_a_state_read_before_another_process_changed_it_is_not_written_over(self):
        """Sweep S-054: on PostgreSQL two processes both read 'approved'; the second write went through, and one
        approval started two executions. The stale read is stood in for here."""
        from unittest.mock import patch
        stale = approvals.get(self.db, self.approval_id)                       # 'approved'
        approvals.transition(self.db, self.approval_id, "executing", EXEC)     # the other process, first
        events = self.db.one("SELECT COUNT(*) AS n FROM approval_event")["n"]
        with patch.object(approvals, "get", return_value=stale), self.assertRaises(approvals.InvalidTransition):
            approvals.transition(self.db, self.approval_id, "executing", EXEC)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM approval_event")["n"], events)

    def test_a_job_that_fails_after_its_approval_was_closed_is_still_recorded_as_failed(self):
        """Review of the sweep's fixes, R-03: the submission's state and the approval's transition became one
        transaction, and a refused transition (failed -> failed) rolled the state back at every call."""
        executor = FakeExecutor()
        submission = run(self.db, executor, self.approval_id)
        approvals.transition(self.db, self.approval_id, "failed", EXEC, "closed by another path")
        executor.finish(submission["remote_job_id"], "failed")
        after = execution.resume(self.db, executor, submission["id"], None, EXEC)
        self.assertEqual(after["state"], "failed")
        self.assertEqual(approvals.get(self.db, self.approval_id)["state_reason"], "closed by another path")

    def test_cancel_reconciles_an_accepted_intent(self):
        executor = FakeExecutor(crash_after_submit=True)
        with self.assertRaises(ConnectionError):
            run(self.db, executor, self.approval_id)
        row = self.db.one("SELECT id FROM submission")
        execution.cancel(self.db, executor, row["id"], EXEC)
        self.assertEqual(executor.status("job-1").state, "cancelled")

    def test_recovery_refuses_a_changed_spec(self):
        from dataclasses import replace
        from unittest.mock import patch

        executor = FakeExecutor()
        with patch.object(executor, "submit", side_effect=ConnectionError), self.assertRaises(ConnectionError):
            run(self.db, executor, self.approval_id)
        row = self.db.one("SELECT id FROM submission")
        with self.assertRaises(approvals.ApprovalError):
            execution.resume(self.db, executor, row["id"], replace(SPEC, args=("changed",)), EXEC)
        self.assertEqual(executor.submit_calls, 0)

    def test_happy_path(self):
        executor = FakeExecutor(outputs={"predictions.csv": b"a,b\n1,2\n"})
        submission = run(self.db, executor, self.approval_id)
        self.assertEqual(submission["state"], "submitted")
        self.assertEqual(approvals.get(self.db, self.approval_id)["state"], "executing")
        executor.finish(submission["remote_job_id"])
        with temp_home() as tmp:
            result = execution.collect(self.db, executor, submission["id"], Path(tmp), EXEC,
                                       expected_outputs=SPEC.expected_outputs)
            again = execution.collect(self.db, executor, submission["id"], Path(tmp), EXEC,
                                      expected_outputs=SPEC.expected_outputs)
        self.assertEqual(result, again)
        self.assertEqual(len(result[0]["sha256"]), 64)
        self.assertEqual(approvals.get(self.db, self.approval_id)["state"], "completed")

    def test_submitting_twice_does_not_create_a_second_job(self):
        executor = FakeExecutor()
        first = run(self.db, executor, self.approval_id)
        second = run(self.db, executor, self.approval_id)
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(len(executor.jobs), 1)
        self.assertEqual(executor.submit_calls, 1)

    def test_crash_after_the_job_was_accepted_is_reconciled_not_resent(self):
        executor = FakeExecutor(crash_after_submit=True)
        with self.assertRaises(ConnectionError):
            run(self.db, executor, self.approval_id)
        row = self.db.one("SELECT * FROM submission")
        self.assertEqual((row["state"], row["remote_job_id"]), ("intent", None))
        resumed = run(self.db, executor, self.approval_id)          # the retry after restart
        self.assertEqual(resumed["remote_job_id"], "job-1")
        self.assertEqual(len(executor.jobs), 1)
        self.assertEqual(executor.submit_calls, 1)                  # adopted, never sent again
        actions = [e["action"] for e in audit.tail(self.db, 50)]
        self.assertIn("submission:adopted", actions)

    def test_an_intent_whose_approval_was_closed_is_not_sent(self):
        """Sweep S-143: the job never reached the other side, the approval was closed, and a later submit
        with the same arguments sent the job."""
        from unittest.mock import patch

        executor = FakeExecutor()
        with patch.object(executor, "submit", side_effect=ConnectionError), self.assertRaises(ConnectionError):
            run(self.db, executor, self.approval_id)
        approvals.transition(self.db, self.approval_id, "cancelled", EXEC, "closed by the owner")
        row = self.db.one("SELECT id FROM submission")
        found = execution.resume(self.db, executor, row["id"], SPEC, EXEC)
        self.assertEqual((found["state"], found["remote_job_id"], executor.submit_calls), ("cancelled", None, 0))
        self.assertIn("submission:closed", [entry["action"] for entry in audit.tail(self.db, 50)])

    def test_missing_expected_output_fails_the_run(self):
        executor = FakeExecutor(outputs={"other.txt": b"x"})
        submission = run(self.db, executor, self.approval_id)
        executor.finish(submission["remote_job_id"])
        with temp_home() as tmp, self.assertRaisesRegex(RuntimeError, "expected outputs"):
            execution.collect(self.db, executor, submission["id"], Path(tmp), EXEC,
                              expected_outputs=SPEC.expected_outputs)
        self.assertEqual(approvals.get(self.db, self.approval_id)["state"], "failed")

    def test_cancel_and_remote_failure(self):
        executor = FakeExecutor()
        submission = run(self.db, executor, self.approval_id)
        self.assertEqual(execution.cancel(self.db, executor, submission["id"], EXEC)["state"], "cancelled")
        self.assertEqual(approvals.get(self.db, self.approval_id)["state"], "cancelled")

        other = ask(self.db, self.alpha, bundle={**BUNDLE, "config": "0" * 64})
        approve(self.db, other)
        failing = FakeExecutor()
        sub = execution.submit(self.db, failing, other, SPEC, bundle={**BUNDLE, "config": "0" * 64}, cost_usd=0,
                               protocol_sha256=PROTOCOL_SHA, prov=EXEC)
        failing.finish(sub["remote_job_id"], "failed")
        self.assertEqual(execution.resume(self.db, failing, sub["id"], None, EXEC)["state"], "failed")
        self.assertEqual(approvals.get(self.db, other)["state"], "failed")

    def test_collect_before_completion_is_refused(self):
        executor = FakeExecutor()
        submission = run(self.db, executor, self.approval_id)
        with temp_home() as tmp, self.assertRaises(RuntimeError):
            execution.collect(self.db, executor, submission["id"], Path(tmp), EXEC)

    def test_collect_of_a_submission_cancelled_before_it_was_sent_says_it_is_not_completed(self):
        """Final review R-0554: collect asked the executor again for the status of a job that was never sent,
        with no job id, and failed on that instead of saying the submission was not completed."""
        from unittest.mock import patch

        executor = FakeExecutor()
        with patch.object(executor, "submit", side_effect=ConnectionError), self.assertRaises(ConnectionError):
            run(self.db, executor, self.approval_id)
        row = self.db.one("SELECT id FROM submission")
        cancelled = execution.cancel(self.db, executor, row["id"], EXEC)
        self.assertEqual((cancelled["state"], cancelled["remote_job_id"]), ("cancelled", None))
        with temp_home() as tmp, self.assertRaisesRegex(RuntimeError, r"job is not completed \(state: cancelled\)"):
            execution.collect(self.db, executor, row["id"], Path(tmp), EXEC)

    def test_a_finished_job_whose_approval_was_closed_is_collected_and_recorded(self):
        """Final review R-0555: collect moved an approval closed by another path to 'completed', the move was
        refused, and the collected result was rolled back at every call."""
        executor = FakeExecutor(outputs={"predictions.csv": b"a,b\n1,2\n"})
        submission = run(self.db, executor, self.approval_id)
        approvals.transition(self.db, self.approval_id, "cancelled", EXEC, "closed by another path")
        executor.finish(submission["remote_job_id"])
        with temp_home() as tmp:
            result = execution.collect(self.db, executor, submission["id"], Path(tmp), EXEC,
                                       expected_outputs=SPEC.expected_outputs)
        self.assertEqual(json.loads(execution.get(self.db, submission["id"])["result_json"]), result)
        self.assertEqual(approvals.get(self.db, self.approval_id)["state"], "cancelled")
        self.assertIn("submission:collected", [entry["action"] for entry in audit.tail(self.db, 50)])

    def test_missing_outputs_of_a_job_whose_approval_was_closed_fail_the_submission_with_an_entry(self):
        """Final review R-0555: collect wrote 'failed' in one commit and then moved an approval that was already
        closed, so it raised a refused transition instead of naming the missing outputs, and logged nothing."""
        executor = FakeExecutor(outputs={"other.txt": b"x"})
        submission = run(self.db, executor, self.approval_id)
        approvals.transition(self.db, self.approval_id, "cancelled", EXEC, "closed by another path")
        executor.finish(submission["remote_job_id"])
        with temp_home() as tmp, self.assertRaisesRegex(RuntimeError, "expected outputs"):
            execution.collect(self.db, executor, submission["id"], Path(tmp), EXEC,
                              expected_outputs=SPEC.expected_outputs)
        self.assertEqual(execution.get(self.db, submission["id"])["state"], "failed")
        self.assertEqual(approvals.get(self.db, self.approval_id)["state"], "cancelled")
        details = [entry["details"] for entry in audit.tail(self.db, 50) if entry["action"] == "submission:state"]
        self.assertIn({"from": "completed", "to": "failed", "missing": ["predictions.csv"]}, details)

    def test_cancel_of_a_job_whose_approval_was_closed_cancels_the_submission(self):
        """Final review R-0555: cancel moved an approval already closed by another path, the move was refused,
        and the submission stayed open while its remote job had been cancelled."""
        executor = FakeExecutor()
        submission = run(self.db, executor, self.approval_id)
        approvals.transition(self.db, self.approval_id, "failed", EXEC, "closed by another path")
        cancelled = execution.cancel(self.db, executor, submission["id"], EXEC)
        self.assertEqual(cancelled["state"], "cancelled")
        self.assertEqual(approvals.get(self.db, self.approval_id)["state_reason"], "closed by another path")
        details = [entry["details"] for entry in audit.tail(self.db, 50) if entry["action"] == "submission:state"]
        self.assertIn({"from": "running", "to": "cancelled"}, details)

    def test_executor_without_cancel_says_so(self):
        executor = FakeExecutor(capabilities=Capabilities(cancel=False))
        submission = run(self.db, executor, self.approval_id)
        with self.assertRaises(NotSupported):
            execution.cancel(self.db, executor, submission["id"], EXEC)


class Ledger(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, self.beta = world()
        self.month = month_now()

    def _spend(self, project, usd, billing="api", call="c1"):
        return ledger.record(self.db, agent="agent:programmer", provider="gateway", billing=billing, call_id=call,
                             prov=tool(name="tool:router"), project_id=project, usd=usd)

    def test_paid_calls_are_refused_until_a_human_sets_a_budget(self):
        with self.assertRaisesRegex(ledger.BudgetExceeded, "no global api budget"):
            ledger.authorize(self.db, project_id=self.alpha, billing="api", estimated_usd=0.01)

    def test_zero_budget_blocks_any_paid_call(self):
        ledger.set_budget(self.db, scope="global", billing="api", limit_usd=0.0, prov=HUMAN)
        with self.assertRaises(ledger.BudgetExceeded):
            ledger.authorize(self.db, project_id=self.alpha, billing="api", estimated_usd=0.01)
        ledger.authorize(self.db, project_id=self.alpha, billing="subscription", estimated_usd=0.0)

    def test_a_paid_call_with_no_estimate_is_refused_whatever_the_ceiling(self):
        for ceiling in (0.0, 10.0):
            for scope, project in (("global", None), ("project", self.alpha)):
                ledger.set_budget(self.db, scope=scope, billing="api", limit_usd=ceiling, prov=HUMAN,
                                  project_id=project)
            for estimate in (0.0, float("nan")):
                with self.assertRaisesRegex(ledger.BudgetExceeded, "needs an estimate"):
                    ledger.authorize(self.db, project_id=self.alpha, billing="api", estimated_usd=estimate)
        ledger.authorize(self.db, project_id=self.alpha, billing="api", estimated_usd=0.01)

    def test_global_and_project_ceilings(self):
        ledger.set_budget(self.db, scope="global", billing="api", limit_usd=10.0, prov=HUMAN)
        ledger.set_budget(self.db, scope="project", billing="api", limit_usd=2.0, prov=HUMAN, project_id=self.alpha)
        ledger.set_budget(self.db, scope="project", billing="api", limit_usd=20.0, prov=HUMAN, project_id=self.beta)
        self._spend(self.alpha, 1.5)
        ledger.authorize(self.db, project_id=self.alpha, billing="api", estimated_usd=0.5)
        with self.assertRaisesRegex(ledger.BudgetExceeded, "project"):
            ledger.authorize(self.db, project_id=self.alpha, billing="api", estimated_usd=0.6)
        self._spend(self.beta, 8.0, call="c2")
        with self.assertRaisesRegex(ledger.BudgetExceeded, "global"):
            ledger.authorize(self.db, project_id=self.beta, billing="api", estimated_usd=1.0)

    def test_only_a_human_sets_a_budget(self):
        with self.assertRaises(PermissionError):
            ledger.set_budget(self.db, scope="global", billing="api", limit_usd=1000.0, prov=agent("agent:planner"))

    def test_api_gpu_and_subscription_are_kept_apart(self):
        self._spend(self.alpha, 1.0, "api", "a")
        self._spend(self.alpha, 3.0, "gpu", "g")
        ledger.record(self.db, agent="agent:planner", provider="claude-code", billing="subscription", call_id="s",
                      prov=tool(name="tool:router"), project_id=self.alpha, tokens_in=900, tokens_out=100)
        self.assertEqual(ledger.spent(self.db, "api", self.month), 1.0)
        self.assertEqual(ledger.spent(self.db, "gpu", self.month), 3.0)
        self.assertEqual(ledger.spent(self.db, "subscription", self.month), 0.0)
        with self.assertRaises(ValueError):
            ledger.record(self.db, agent="agent:planner", provider="claude-code", billing="subscription",
                          call_id="s2", prov=tool(name="tool:router"), usd=0.5)

    def test_subscription_fee_is_apportioned_by_tokens(self):
        for project, tokens, call in ((self.alpha, 3000, "1"), (self.beta, 1000, "2")):
            ledger.record(self.db, agent="agent:planner", provider="claude-code", billing="subscription",
                          call_id=call, prov=tool(name="tool:router"), project_id=project, tokens_in=tokens)
        shares = {r["project"]: r["share_usd"] for r in
                  ledger.apportion_subscription(self.db, self.month, "claude-code", 20.0)}
        self.assertEqual(shares, {"alpha": 15.0, "beta": 5.0})

    def test_cost_entries_are_append_only(self):
        entry = self._spend(self.alpha, 1.0)
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("UPDATE cost_entry SET usd = 0 WHERE id = ?", (entry,))
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("DELETE FROM cost_entry WHERE id = ?", (entry,))

    def test_one_active_project_at_a_time(self):
        with self.assertRaises(ledger.BudgetExceeded):
            ledger.check_active_limit(self.db, 1)
        ledger.check_active_limit(self.db, 2)

    def test_repository_budget_file_blocks_whatever_exceeds_its_ceilings(self):
        from _util import ROOT
        applied = ledger.load_budget_file(self.db, ROOT / "budget.yaml", HUMAN)
        self.assertEqual(set(applied["global"]), {"api", "gpu"})
        for billing, ceiling in applied["global"].items():
            self.assertGreaterEqual(ceiling, 0)
            with self.assertRaises(ledger.BudgetExceeded):
                ledger.authorize(self.db, project_id=self.alpha, billing=billing, estimated_usd=ceiling + 0.01)
        self.assertEqual(applied["global"]["gpu"], 0.0)     # paid compute stays off until the owner says otherwise


class Lessons(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, self.beta = world()
        self.metric = self._metric(self.alpha)

    def _metric(self, project):
        return evidence_artifact(self.db, project)

    def _propose(self, text, *, scope="project", project=None, by=None, **kwargs):
        return lessons.propose(
            self.db, scope=scope, text=text, conditions="univariate long horizons",
            evidence=[{"type": "artifact", "id": self.metric}], prov=by or PROPOSER,
            project_id=(project or self.alpha) if scope == "project" else None, **kwargs)

    def test_lesson_needs_evidence_and_conditions(self):
        with self.assertRaises(lessons.LessonError):
            lessons.propose(self.db, scope="project", text="scale on train only", conditions="always", evidence=[],
                            prov=PROPOSER, project_id=self.alpha)
        with self.assertRaises(lessons.LessonError):
            lessons.propose(self.db, scope="project", text="scale on train only", conditions=" ",
                            evidence=[{"type": "artifact", "id": self.metric}], prov=PROPOSER,
                            project_id=self.alpha)
        with self.assertRaises(lessons.LessonError):
            lessons.propose(self.db, scope="project", text="x y z", conditions="c",
                            evidence=[{"type": "artifact", "id": "art_missing"}], prov=PROPOSER,
                            project_id=self.alpha)

    def test_agents_do_not_write_lessons_directly(self):
        with self.assertRaises(PermissionError):
            self._propose("fit the scaler on the training range only", by=agent("agent:programmer"))

    def test_proposed_lessons_are_invisible_to_agents_until_a_human_approves(self):
        lesson_id = self._propose("fit the scaler on the training range only")
        self.assertEqual(lessons.applicable(self.db, self.alpha, "agent:programmer"), [])
        with self.assertRaises(lessons.LessonError):
            lessons.decide(self.db, lesson_id, "approved", PROPOSER)
        with self.assertRaises(lessons.LessonError):
            lessons.decide(self.db, lesson_id, "approved", agent("agent:reviewer"))
        lessons.decide(self.db, lesson_id, "approved", HUMAN)
        self.assertEqual([l["id"] for l in lessons.applicable(self.db, self.alpha, "agent:programmer")], [lesson_id])

    def test_project_lesson_does_not_leak_into_another_project(self):
        lesson_id = self._propose("fit the scaler on the training range only")
        lessons.decide(self.db, lesson_id, "approved", HUMAN)
        self.assertEqual(lessons.applicable(self.db, self.beta, "agent:programmer"), [])
        shared = self._propose("report the naive baseline next to every model", scope="global")
        lessons.decide(self.db, shared, "approved", HUMAN)
        self.assertEqual([l["id"] for l in lessons.applicable(self.db, self.beta, "agent:programmer")], [shared])

    def test_rejected_lesson_does_not_come_back_reworded_or_through_global_scope(self):
        text = "always shuffle the windows before splitting train and test"
        lessons.decide(self.db, self._propose(text), "rejected", HUMAN, "this is a leak")
        for attempt in (text, "always shuffle the windows before splitting the train and test sets"):
            with self.assertRaises(lessons.RejectedLesson):
                self._propose(attempt)
        with self.assertRaises(lessons.RejectedLesson):
            self._propose(text, scope="global")
        self._propose("clip gradients when the loss diverges early")       # unrelated lessons still pass

    def test_revoked_lesson_stops_reaching_agents_and_cannot_return(self):
        lesson_id = self._propose("use a lookback of 336 for hourly data")
        lessons.decide(self.db, lesson_id, "approved", HUMAN)
        with self.assertRaises(lessons.LessonError):
            lessons.revoke(self.db, lesson_id, HUMAN, " ")
        lessons.revoke(self.db, lesson_id, HUMAN, "did not hold on ETTm2")
        self.assertEqual(lessons.applicable(self.db, self.alpha, "agent:programmer"), [])
        with self.assertRaises(lessons.RejectedLesson):
            self._propose("use a lookback of 336 for hourly data")

    def test_conflicting_lessons_are_withheld_until_a_human_resolves(self):
        a = self._propose("prefer a long lookback window for hourly series")
        b = self._propose("a short lookback is enough when seasonality is weak")
        for lesson_id in (a, b):
            lessons.decide(self.db, lesson_id, "approved", HUMAN)
        lessons.declare_conflict(self.db, a, b, PROPOSER, "contradictory advice")
        self.assertEqual(lessons.applicable(self.db, self.alpha, "agent:programmer"), [])
        with self.assertRaises(lessons.LessonError):
            lessons.resolve_conflict(self.db, a, b, PROPOSER, "a wins")
        with self.assertRaises(lessons.LessonError):
            lessons.resolve_conflict(self.db, a, b, agent("agent:reviewer"), "a wins")
        lessons.resolve_conflict(self.db, a, b, HUMAN, "b had no evidence on hourly data")
        self.assertEqual([l["id"] for l in lessons.applicable(self.db, self.alpha, "agent:programmer")], [a])

    def test_a_lesson_in_two_conflicts_is_released_only_when_both_were_decided(self):
        """Sweep S-096, S-144: resolving A against B released A while its conflict with C stood, and any
        two ids were accepted."""
        a, b, c, d = (self._propose(text) for text in (
            "prefer a long lookback window for hourly series", "a short lookback is enough when seasonality is weak",
            "the lookback never matters for hourly series", "scale each series by its training range"))
        for lesson_id in (a, b, c, d):
            lessons.decide(self.db, lesson_id, "approved", HUMAN)
        lessons.declare_conflict(self.db, a, b, PROPOSER, "contradictory advice")
        lessons.declare_conflict(self.db, a, c, PROPOSER, "contradictory advice")

        def served():
            return [row["id"] for row in lessons.applicable(self.db, self.alpha, "agent:programmer")]

        with self.assertRaisesRegex(lessons.LessonError, "not declared in conflict with each other"):
            lessons.resolve_conflict(self.db, a, d, HUMAN, "an unrelated lesson")
        with self.assertRaisesRegex(lessons.LessonError, "not found"):
            lessons.resolve_conflict(self.db, "les_none", b, HUMAN, "no such lesson")
        self.assertEqual(served(), [d])                        # the two refusals revoked and released nothing
        lessons.resolve_conflict(self.db, a, b, HUMAN, "b had no evidence on hourly data")
        self.assertEqual(served(), [d])                        # a is still held: c was never decided
        lessons.resolve_conflict(self.db, a, c, HUMAN, "c contradicts the measurements")
        self.assertEqual(served(), [a, d])
        entries = self.db.query("SELECT details_json FROM audit_log WHERE action = 'lesson:conflict-resolved' "
                                "ORDER BY seq")
        self.assertEqual([('"released":true' in row["details_json"]) for row in entries], [False, True])


    def test_a_third_lesson_is_released_when_the_one_it_was_declared_against_is_revoked(self):
        """Review of the sweep's fixes, R-18: with A-B and A-C declared, revoking A in favour of B left C
        withheld for ever, since A cannot be revoked a second time."""
        a, b, c = (self._propose(text) for text in (
            "prefer a long lookback window for hourly series", "a short lookback is enough when seasonality is weak",
            "the lookback never matters for hourly series"))
        for lesson_id in (a, b, c):
            lessons.decide(self.db, lesson_id, "approved", HUMAN)
        lessons.declare_conflict(self.db, a, b, PROPOSER, "contradictory advice")
        lessons.declare_conflict(self.db, a, c, PROPOSER, "contradictory advice")
        lessons.resolve_conflict(self.db, b, a, HUMAN, "a had no evidence")
        self.assertEqual(sorted(row["id"] for row in lessons.applicable(self.db, self.alpha, "agent:programmer")),
                         sorted([b, c]))
        entry = self.db.one("SELECT details_json FROM audit_log WHERE action = 'lesson:conflict-resolved'")
        self.assertIn(c, entry["details_json"])


class Memory(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, self.beta = world()
        self.prov = tool(name="tool:memory")

    def test_consolidation_must_cite_observations_of_the_same_project(self):
        first = memory.observe(self.db, self.alpha, "seed 3 diverged at epoch 2", self.prov)
        foreign = memory.observe(self.db, self.beta, "other project note", self.prov)
        with self.assertRaises(ValueError):
            memory.consolidate(self.db, self.alpha, "summary", [], self.prov)
        with self.assertRaises(ValueError):
            memory.consolidate(self.db, self.alpha, "summary", [first, foreign], self.prov)
        memory.consolidate(self.db, self.alpha, "one seed diverged", [first], self.prov)
        self.assertEqual(self.db.one("SELECT text FROM observation WHERE id = ?", (first,))["text"],
                         "seed 3 diverged at epoch 2")                      # the original is kept

    def test_observations_are_immutable(self):
        first = memory.observe(self.db, self.alpha, "note", self.prov)
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("UPDATE observation SET text = 'rewritten' WHERE id = ?", (first,))

    def test_timeline_is_scoped_to_the_project(self):
        memory.observe(self.db, self.alpha, "alpha note", self.prov)
        memory.observe(self.db, self.beta, "beta note", self.prov)
        texts = [str(item) for item in memory.timeline(self.db, self.alpha)]
        self.assertTrue(any("alpha note" in t for t in texts))
        self.assertFalse(any("beta note" in t for t in texts))

    def test_relations_use_a_closed_vocabulary(self):
        with self.assertRaises(ValueError):
            memory.link(self.db, self.alpha, ("claim", "c1"), "proves beyond doubt", ("metric", "m1"), self.prov)

    def test_agent_context_stays_within_the_token_budget_and_only_carries_approved_lessons(self):
        evidence = [{"type": "artifact", "id": evidence_artifact(self.db, self.alpha)}]
        texts = ["fit the scaler on the training range only",
                 "report the naive baseline next to every model",
                 "never tune hyperparameters on the test windows " + "at all " * 60]
        for index, text in enumerate(texts):
            lesson_id = lessons.propose(self.db, scope="project", text=text, conditions="forecasting",
                                        evidence=evidence, prov=PROPOSER, project_id=self.alpha)
            if index != 1:
                lessons.decide(self.db, lesson_id, "approved", HUMAN)
        context = memory.agent_context(self.db, self.alpha, "agent:programmer", token_limit=60)
        self.assertLessEqual(context["tokens"], 60)
        joined = " ".join(p["text"] for p in context["parts"])
        self.assertIn("training range", joined)
        self.assertNotIn("naive baseline", joined)          # still only proposed
        self.assertEqual(context["lessons_dropped_for_budget"], 1)


if __name__ == "__main__":
    unittest.main()
