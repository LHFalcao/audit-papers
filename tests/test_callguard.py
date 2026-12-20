"""The outer locks on agent calls: the same failing call, the calls of a run, the tokens of a day."""

import json
import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

from _util import HUMAN, world

from auditpapers import callguard, calls, failures, ledger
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
API = Capabilities(billing="api", family="openai", auth_context="api-key")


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
               "prompt_sha256": PROMPT, "input_sha256": self.rows()[0]["input_sha256"], "run_ref": "run_test",
               "billing": "subscription"}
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

    def session_row(self, project, tokens_in=900, tokens_out=200):
        """The row a session leaves: its tokens are in `task` only, not in the ledger."""
        calls.record_task(self.db, project_id=project, role="agent:programmer", provider="claude-code",
                          model="m", contract="session", prompt_sha256=PROMPT, input_sha256="2" * 64,
                          status="ok", run_ref="ses_1", output={"result": "done"},
                          usage=Usage(tokens_in=tokens_in, tokens_out=tokens_out))

    def allow_paid_calls(self, limit_usd=1.0):
        ledger.set_budget(self.db, scope="global", billing="api", limit_usd=limit_usd, prov=HUMAN)
        ledger.set_budget(self.db, scope="project", billing="api", limit_usd=limit_usd, prov=HUMAN,
                          project_id=self.alpha)

    def test_the_tokens_of_the_day_are_counted_over_all_projects_together(self):
        self.session_row(self.alpha)
        limits = CallLimits(tokens_per_day=1000)
        for project in (self.alpha, self.beta):
            provider = scripted([SPEC])
            with self.assertRaisesRegex(CallLimitReached, "used 1100 tokens"):
                self.ask(provider, ctx=self.context(project=project, call_limits=limits))
            self.assertEqual(provider.calls, [])

    def test_sessions_and_structured_calls_add_up_and_none_is_counted_twice(self):
        self.session_row(self.alpha)
        self.ask(scripted([SPEC]), ctx=self.context(project=self.beta))
        call = self.db.one("SELECT tokens_in + tokens_out AS n FROM cost_entry")["n"]
        self.assertGreater(call, 0)
        self.assertEqual(self.tokens(), 1100 + call)

    def test_the_tokens_of_an_answer_that_was_refused_are_counted(self):
        with self.assertRaises(ProviderError):
            self.ask(scripted(["not json, and long enough to cost something", "{}"]))
        self.assertEqual(self.rows()[0]["tokens_in"], 0, "the task row of a failed call has no usage")
        self.assertGreater(self.tokens(), 0)

    def test_paid_tokens_are_not_counted_against_the_subscription(self):
        self.allow_paid_calls()
        self.ask(FakeProvider(capabilities=API, script=[SPEC]), ctx=self.context(estimated_usd=0.05))
        self.assertGreater(self.rows()[0]["tokens_in"], 0)
        self.assertEqual(self.tokens(), 0)

    def test_on_a_paid_call_money_is_the_ceiling_and_not_tokens(self):
        self.session_row(self.alpha)
        limits = CallLimits(tokens_per_day=1000)
        paid = FakeProvider(capabilities=API, script=[SPEC])
        with self.assertRaisesRegex(BudgetExceeded, "no global api budget"):
            self.ask(paid, ctx=self.context(call_limits=limits, estimated_usd=0.05))
        self.assertEqual(paid.calls, [])
        self.allow_paid_calls()
        self.assertTrue(self.ask(paid, ctx=self.context(call_limits=limits, estimated_usd=0.05)).data)

    def test_a_spent_subscription_is_not_routed_around_to_a_paid_provider(self):
        self.allow_paid_calls()
        self.session_row(self.alpha)
        paid = FakeProvider(name="paid", capabilities=API, script=[SPEC])
        for chain in ([scripted([SPEC]), paid], [paid, scripted([SPEC])]):
            ctx = self.context(call_limits=CallLimits(tokens_per_day=1000), estimated_usd=0.05)
            with self.assertRaises(CallLimitReached):
                calls.dispatch(ctx, chain, "plan", "experiment_spec", prompt_sha256=PROMPT, fresh=True)
        self.assertEqual(paid.calls, [])

    def tokens(self):
        return callguard.counts(self.db, project_id=self.alpha, role="agent:planner",
                                contract="experiment_spec", prompt_sha256=PROMPT, input_sha256="3" * 64,
                                run_ref=None)["tokens_in_window"]

    def test_the_kind_of_billing_is_said_and_known(self):
        with self.assertRaisesRegex(ValueError, "unknown billing kind"):
            callguard.check(self.db, project_id=self.alpha, role="agent:planner", contract="c",
                            prompt_sha256=PROMPT, input_sha256="3" * 64, run_ref=None, billing="free")

    def test_the_counts_say_what_was_spent(self):
        self.fail(2)
        self.ask(scripted([SPEC]))
        row = self.rows()[0]
        found = callguard.counts(self.db, project_id=self.alpha, role="agent:planner",
                                 contract="experiment_spec", prompt_sha256=PROMPT,
                                 input_sha256=row["input_sha256"], run_ref="run_test")
        self.assertEqual((found["same_call_failures"], found["calls_in_run"]), (2, 3))
        self.assertGreater(found["tokens_in_window"], 0)

    def test_a_refusal_names_its_lock_and_whether_the_rest_of_the_run_is_held(self):
        # A batch goes on with its other items after the same-call lock, and stops at the
        # run or day lock: every call after it would be refused too.
        self.fail(3)
        with self.assertRaises(CallLimitReached) as same:
            self.ask(scripted([SPEC]))
        self.assertEqual((same.exception.lock, same.exception.holds_the_run), ("same_call", False))
        limits = CallLimits(calls_per_run=1)
        self.ask(scripted([SPEC]), "one question", ctx=self.context(run="run_2", call_limits=limits))
        with self.assertRaises(CallLimitReached) as run:
            self.ask(scripted([SPEC]), "two", ctx=self.context(run="run_2", call_limits=limits))
        self.assertEqual((run.exception.lock, run.exception.holds_the_run), ("run", True))
        self.session_row(self.alpha)
        with self.assertRaises(CallLimitReached) as day:
            self.ask(scripted([SPEC]), "three", ctx=self.context(
                run="run_3", call_limits=CallLimits(tokens_per_day=1000)))
        self.assertEqual((day.exception.lock, day.exception.holds_the_run), ("day", True))
        # The record keeps the class's name, which is how a repeated refusal is found.
        self.assertTrue(all(row["error"].startswith("CallLimitReached: ")
                            for row in self.rows("blocked")))

    def test_a_refusal_kept_as_text_is_read_back_with_its_lock(self):
        # A session's refusal reaches its caller as a task row, not as an exception: the
        # row's text gives the refusal back, with the lock it named.
        self.fail(3)
        with self.assertRaises(CallLimitReached):
            self.ask(scripted([SPEC]))
        limits = CallLimits(calls_per_run=1)
        self.ask(scripted([SPEC]), "one question", ctx=self.context(run="run_2", call_limits=limits))
        with self.assertRaises(CallLimitReached):
            self.ask(scripted([SPEC]), "two", ctx=self.context(run="run_2", call_limits=limits))
        self.session_row(self.alpha)
        with self.assertRaises(CallLimitReached):
            self.ask(scripted([SPEC]), "three", ctx=self.context(
                run="run_3", call_limits=CallLimits(tokens_per_day=1000)))
        rows = self.rows("blocked")
        self.assertEqual(len(rows), 3)
        for row in rows:
            expected = ("same_call" if "failed 3 time" in row["error"] else
                        "run" if "already made" in row["error"] else "day")
            refusal = callguard.recorded_refusal(row["error"])
            self.assertIsInstance(refusal, CallLimitReached)
            self.assertEqual(refusal.lock, expected, row["error"])
            self.assertEqual(f"CallLimitReached: {refusal}", row["error"])
        # Every other reason a record gives is not a refusal of the lock.
        for other in (None, "", "the session could not be prepared: no such folder",
                      "Claude Code '1.0.0' is older than 2.1.0, the first version with every setting",
                      "over the call limit: 40 tool calls", "BudgetExceeded: no ceiling is set",
                      "error: CallLimitReached: quoted inside another message"):
            self.assertIsNone(callguard.recorded_refusal(other), other)

    # -- the limits themselves ----------------------------------------------
    def test_a_lock_cannot_be_switched_off(self):
        for body in ({"same_call_failures": 0}, {"calls_per_run": -1}, {"tokens_per_day": 0},
                     {"window_hours": 0}, {"calls_per_run": 2.5}):
            with self.assertRaisesRegex(ValueError, "cannot be switched off"):
                CallLimits(**body)

    def test_the_numbers_are_the_ones_the_owner_decided(self):
        limits = CallLimits()
        self.assertEqual((limits.same_call_failures, limits.calls_per_run, limits.tokens_per_day,
                          limits.window_hours), (3, 300, 7_000_000, 24))

    def test_a_caller_may_tighten_a_limit_and_never_loosen_it(self):
        self.assertEqual(CallLimits(calls_per_run=10, window_hours=48).calls_per_run, 10)
        for body in ({"same_call_failures": 4}, {"calls_per_run": 301}, {"tokens_per_day": 7_000_001},
                     {"window_hours": 23}):
            with self.assertRaisesRegex(ValueError, "recorded decision of the owner"):
                CallLimits(**body)

    def test_the_environment_does_not_change_a_limit(self):
        self.fail(3)
        raised = {"AUDITPAPERS_MAX_SAME_CALL_FAILURES": "99", "AUDITPAPERS_MAX_CALLS_PER_RUN": "9999",
                  "AUDITPAPERS_MAX_TOKENS_PER_DAY": "99000000"}
        with mock.patch.dict(os.environ, raised), self.assertRaisesRegex(CallLimitReached, "limit 3"):
            self.ask(scripted([SPEC]))


if __name__ == "__main__":
    unittest.main()
