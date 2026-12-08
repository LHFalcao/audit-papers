"""The outer locks on agent calls: the same failing call, the calls of a run, the tokens of a day."""

import json
import unittest
from datetime import datetime, timedelta, timezone

from _util import world

from auditpapers import callguard, calls, failures
from auditpapers.callguard import CallLimitReached, CallLimits
from auditpapers.ledger import BudgetExceeded
from auditpapers.providers.base import (
    Capabilities,
    FakeProvider,
    ProviderError,
    ProviderTimeout,
    RunContext,
    Usage,
)

SPEC = json.dumps({"title": "DLinear on ETTh1", "protocol_sha256": "9" * 64, "hypothesis": "h",
                   "steps": ["train", "evaluate"], "expected_outputs": ["predictions.parquet"],
                   "estimated_cost_usd": 0.0})
PROMPT = "1" * 64
SUBSCRIPTION = Capabilities(billing="subscription", family="anthropic", auth_context="cli-login")


def scripted(script):
    """A scripted provider on a subscription: no money is counted, so only the locks can stop it."""
    return FakeProvider(capabilities=SUBSCRIPTION, script=script)


class Locks(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, self.beta = world()

    def context(self, run="run_test", project=None, **kwargs):
        return RunContext(db=self.db, run_id=run, project_id=project or self.alpha, agent="agent:planner",
                          **kwargs)

    def ask(self, provider, prompt="plan the experiment", **kwargs):
        ctx = kwargs.pop("ctx", None) or self.context()
        kwargs.setdefault("fresh", True)
        return calls.dispatch(ctx, [provider], prompt, "experiment_spec", prompt_sha256=PROMPT, **kwargs)

    def rows(self, status=None):
        found = self.db.query("SELECT * FROM task ORDER BY id")
        return [row for row in found if status is None or row["status"] == status]

    def fail(self, times, prompt="plan the experiment", error=ProviderTimeout, **kwargs):
        for _ in range(times):
            with self.assertRaises(ProviderError):
                self.ask(scripted([error("no answer")]), prompt, **kwargs)

    # -- the same call ------------------------------------------------------
    def test_a_call_that_failed_three_times_is_not_asked_a_fourth(self):
        self.fail(3)
        provider = scripted([SPEC])
        with self.assertRaisesRegex(CallLimitReached, "failed 3 time"):
            self.ask(provider)
        self.assertEqual(provider.calls, [], "the provider was not called")
        self.assertEqual([row["status"] for row in self.rows()], ["timeout"] * 3 + ["blocked"])
        self.assertEqual(self.rows("blocked")[0]["attempts"], 0)

    def test_the_refusal_is_a_budget_stop_and_is_never_retried_or_routed_around(self):
        self.fail(3)
        with self.assertRaises(BudgetExceeded):
            self.ask(scripted([SPEC]))
        kind = failures.kind_of(self.rows("blocked")[0]["status"])
        self.assertEqual(failures.decide(kind, attempt=1, providers_left=3).action, "ask_owner")

    def test_a_caller_that_keeps_asking_gets_the_refusal_and_writes_one_row(self):
        self.fail(3)
        for _ in range(20):
            with self.assertRaises(CallLimitReached):
                self.ask(scripted([SPEC]))
        self.assertEqual(len(self.rows("blocked")), 1)
        with self.assertRaises(CallLimitReached):
            self.ask(scripted([SPEC]), ctx=self.context(run="another_run"))
        self.assertEqual(len(self.rows("blocked")), 2)

    def test_another_input_another_project_and_a_stored_answer_are_not_refused(self):
        self.fail(3)
        self.assertTrue(self.ask(scripted([SPEC]), "plan another experiment").data)
        self.assertTrue(self.ask(scripted([SPEC]), ctx=self.context(project=self.beta)).data)
        self.ask(scripted([SPEC]), "a third question")
        cached = self.ask(scripted([]), "a third question", fresh=False)
        self.assertEqual(cached.attempts, 0)

    def test_two_failures_leave_room_and_a_success_does_not_count(self):
        self.fail(2)
        for _ in range(5):
            self.assertTrue(self.ask(scripted([SPEC])).data)
        self.assertEqual(len(self.rows("blocked")), 0)

    def test_the_window_passes(self):
        self.fail(3)
        key = {"project_id": self.alpha, "role": "agent:planner", "contract": "experiment_spec",
               "prompt_sha256": PROMPT, "input_sha256": self.rows()[0]["input_sha256"], "run_ref": "run_test"}
        with self.assertRaises(CallLimitReached):
            callguard.check(self.db, **key)
        later = datetime.now(timezone.utc) + timedelta(hours=25)
        self.assertEqual(callguard.check(self.db, now=later, **key)["same_call_failures"], 0)

    # -- the run and the day ------------------------------------------------
    def test_a_run_stops_at_its_number_of_calls(self):
        limits = CallLimits(calls_per_run=4)
        for index in range(4):
            self.ask(scripted([SPEC]), f"question {index}", ctx=self.context(call_limits=limits))
        provider = scripted([SPEC])
        with self.assertRaisesRegex(CallLimitReached, "already made 4 agent calls"):
            self.ask(provider, "question 5", ctx=self.context(call_limits=limits))
        self.assertEqual(provider.calls, [])
        other = self.context(run="another_run", call_limits=limits)
        self.assertTrue(self.ask(scripted([SPEC]), "question 5", ctx=other).data)

    def test_a_project_stops_at_its_tokens_of_the_day(self):
        calls.record_task(self.db, project_id=self.alpha, role="agent:programmer", provider="claude-code",
                          model="m", contract="session", prompt_sha256=PROMPT, input_sha256="2" * 64,
                          status="ok", run_ref="ses_1", output={"result": "done"},
                          usage=Usage(tokens_in=900, tokens_out=200))
        limits = CallLimits(tokens_per_day=1000)
        with self.assertRaisesRegex(CallLimitReached, "used 1100 tokens"):
            self.ask(scripted([SPEC]), ctx=self.context(call_limits=limits))
        self.assertTrue(self.ask(scripted([SPEC]),
                                 ctx=self.context(project=self.beta, call_limits=limits)).data)

    def test_the_counts_say_what_was_spent(self):
        self.fail(2)
        self.ask(scripted([SPEC]))
        row = self.rows()[0]
        found = callguard.counts(self.db, project_id=self.alpha, role="agent:planner",
                                 contract="experiment_spec", prompt_sha256=PROMPT,
                                 input_sha256=row["input_sha256"], run_ref="run_test")
        self.assertEqual((found["same_call_failures"], found["calls_in_run"]), (2, 3))
        self.assertGreater(found["tokens_in_window"], 0)

    # -- the limits themselves ----------------------------------------------
    def test_a_lock_cannot_be_switched_off(self):
        for body in ({"same_call_failures": 0}, {"calls_per_run": -1}, {"tokens_per_day": 0},
                     {"window_hours": 0}, {"calls_per_run": 2.5}):
            with self.assertRaisesRegex(ValueError, "cannot be switched off"):
                CallLimits(**body)

    def test_the_process_may_set_its_limits_and_a_wrong_value_is_refused(self):
        self.assertEqual(callguard.from_environment({}), CallLimits())
        found = callguard.from_environment({"AUDITPAPERS_MAX_CALLS_PER_RUN": "1200",
                                            "AUDITPAPERS_MAX_TOKENS_PER_DAY": " 50000000 "})
        self.assertEqual((found.calls_per_run, found.tokens_per_day, found.same_call_failures),
                         (1200, 50_000_000, 3))
        for text in ("many", "-5", "1e6"):
            with self.assertRaisesRegex(ValueError, "whole number"):
                callguard.from_environment({"AUDITPAPERS_MAX_CALLS_PER_RUN": text})
        with self.assertRaisesRegex(ValueError, "cannot be switched off"):
            callguard.from_environment({"AUDITPAPERS_MAX_SAME_CALL_FAILURES": "0"})


if __name__ == "__main__":
    unittest.main()
