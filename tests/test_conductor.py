"""The conductor's limits, with scripted providers."""

import json
import unittest

from _util import world

from auditpapers import flow, roles
from auditpapers.callguard import CallLimits
from auditpapers.flow import Position
from auditpapers.orchestration import conductor
from auditpapers.provenance import PermissionDenied, check_write
from auditpapers.providers.base import Capabilities, FakeProvider, RunContext

SUBSCRIPTION = Capabilities(billing="subscription", family="anthropic", auth_context="cli-login")
AT_PLANNER = Position("plan", flow.PLANNER, "No plan has been proposed yet.")
AFTER_REVIEW = Position("code", flow.PROGRAMMER, "The review found 2 defect(s).",
                        {"plan": "apr_1", "code": "apr_2", "review": "art_3"})


def answer(choice, reason="because of what happened"):
    return json.dumps({"choice": choice, "reason": reason})


class Options(unittest.TestCase):
    def test_no_position_of_the_owner_or_a_run_gives_the_conductor_a_choice(self):
        for who in (flow.OWNER, flow.RUN):
            for phase in ("plan", "code", "review", "execution", "conclusions", "done"):
                position = Position(phase, who, "x")
                self.assertEqual(conductor.options(position, 0), [])
                self.assertFalse(conductor.needs_choice(position, "something failed"))
        blocked = Position("review", flow.OWNER, "x", blocked="the cap was reached")
        self.assertEqual(conductor.options(blocked, 0), [])

    def test_the_options_are_to_call_the_worker_or_to_stop_and_never_anything_else(self):
        self.assertEqual(conductor.options(AT_PLANNER, 0), ["proceed", "escalate"])
        self.assertEqual(conductor.options(AT_PLANNER, conductor.MAX_RETRIES),
                         ["proceed", "escalate"])
        self.assertEqual(conductor.options(AT_PLANNER, conductor.MAX_RETRIES + 1), ["escalate"])

    def test_the_conductor_is_asked_only_where_there_is_something_to_decide(self):
        self.assertFalse(conductor.needs_choice(AT_PLANNER, None))
        self.assertTrue(conductor.needs_choice(AT_PLANNER, "plan failed: no answer"))
        self.assertTrue(conductor.needs_choice(AFTER_REVIEW, None))

    def test_what_it_is_told_holds_states_and_no_text_of_any_role(self):
        told = conductor.situation(AFTER_REVIEW, "program failed: timeout", 1)
        self.assertEqual(set(told), {"phase", "whose_move", "what", "what_just_happened",
                                     "worker_that_would_be_called", "times_this_step_stalled",
                                     "options"})
        self.assertEqual((told["worker_that_would_be_called"], told["options"]),
                         ("program", ["proceed", "escalate"]))


class Choosing(unittest.TestCase):
    def setUp(self):
        self.db, self.project, _ = world()

    def ask(self, script, position=AT_PLANNER, note="plan failed: no answer", stalls=1,
            role=conductor.ROLE):
        provider = FakeProvider(capabilities=SUBSCRIPTION, script=list(script))
        ctx = RunContext(db=self.db, run_id="run_test", project_id=self.project, agent=role)
        told = conductor.situation(position, note, stalls)
        return conductor.choose(ctx, [provider], told), provider

    def test_a_valid_choice_is_taken_and_the_call_is_recorded(self):
        choice, provider = self.ask([answer("proceed", "a retry can fix a timeout")])
        self.assertEqual((choice.choice, choice.asked), ("proceed", True))
        self.assertIn("plan failed: no answer", provider.calls[0])
        (row,) = self.db.query("SELECT role, contract, status FROM task")
        self.assertEqual((row["role"], row["contract"], row["status"]),
                         ("agent:conductor", "conductor_choice", "ok"))

    def test_anything_but_one_of_its_options_is_an_escalation(self):
        for said in ("approve", "pass_gate", "replan", "skip_review", "proceed_and_approve"):
            choice, _ = self.ask([answer(said)])
            self.assertEqual(choice.choice, "escalate", said)
            self.assertIn("not one of its options", choice.reason)

    def test_a_conductor_that_does_not_answer_is_an_escalation(self):
        choice, _ = self.ask(["not json", "still not json"])
        self.assertEqual(choice.choice, "escalate")
        self.assertIn("did not answer", choice.reason)
        self.assertFalse(choice.refused_by_limit)          # it was asked, and failed

    def test_after_the_allowed_retries_code_escalates_without_asking(self):
        choice, provider = self.ask([answer("proceed")], stalls=conductor.MAX_RETRIES + 1)
        self.assertEqual((choice.choice, choice.asked, len(provider.calls)),
                         ("escalate", False, 0))
        choice, provider = self.ask([answer("proceed")],
                                    position=Position("plan", flow.OWNER, "x"))
        self.assertEqual((choice.choice, choice.asked, len(provider.calls)),
                         ("escalate", False, 0))

    def test_a_call_a_limit_refuses_is_an_escalation_and_not_an_error(self):
        provider = FakeProvider(capabilities=SUBSCRIPTION, script=[answer("proceed")] * 2)
        ctx = RunContext(db=self.db, run_id="run_test", project_id=self.project,
                         agent=conductor.ROLE, call_limits=CallLimits(calls_per_run=1))
        told = conductor.situation(AT_PLANNER, "plan failed: no answer", 1)
        self.assertEqual(conductor.choose(ctx, [provider], told).choice, "proceed")
        choice = conductor.choose(ctx, [provider], told)
        self.assertEqual((choice.choice, choice.asked, choice.refused_by_limit),
                         ("escalate", False, True))
        self.assertIn("already made 1 agent calls", choice.reason)
        self.assertEqual(len(provider.calls), 1)

    def test_a_choice_says_whether_the_conductor_gave_it_or_code_did(self):
        """Final review R-0185: a choice had no word for an escalation code fell back to, so a
        measure counted it as the conductor's own."""
        given, _ = self.ask([answer("proceed")])
        not_an_option, _ = self.ask([answer("approve")])
        silent, _ = self.ask(["not json", "still not json"])
        no_retry_left, _ = self.ask([answer("proceed")], stalls=conductor.MAX_RETRIES + 1)
        owners_move, _ = self.ask([answer("proceed")], position=Position("plan", flow.OWNER, "x"))
        self.assertEqual([choice.answered for choice in
                          (given, not_an_option, silent, no_retry_left, owners_move)],
                         [True, True, False, False, False])
        provider = FakeProvider(capabilities=SUBSCRIPTION, script=[answer("proceed")] * 2)
        ctx = RunContext(db=self.db, run_id="run_test", project_id=self.project,
                         agent=conductor.ROLE, call_limits=CallLimits(calls_per_run=1))
        told = conductor.situation(AT_PLANNER, "plan failed: no answer", 1)
        conductor.choose(ctx, [provider], told)
        self.assertFalse(conductor.choose(ctx, [provider], told).answered)

    def test_only_the_conductor_s_own_role_runs_its_contract(self):
        with self.assertRaises(PermissionError):
            self.ask([answer("proceed")], role="agent:planner")


class Limits(unittest.TestCase):
    def test_the_conductor_may_write_the_cost_of_its_calls_and_no_other_table(self):
        for table in ("approval", "approval_event", "decision", "artifact", "run", "metric",
                      "claim", "task", "tool_call", "observation", "budget", "lesson",
                      "experiment", "protocol", "queue_item", "submission"):
            with self.assertRaises(PermissionDenied, msg=table):
                check_write("agent:conductor", table)
        check_write("agent:conductor", "cost_entry")

    def test_no_role_has_an_input_for_the_conductor_s_words(self):
        for name in roles.names():
            contract = roles.load(name)
            for item in contract.inputs:
                self.assertNotIn("conductor", item.name + " " + item.what.lower(), name)
        contract = roles.load("conductor")
        self.assertEqual((contract.kind, [item.name for item in contract.inputs]),
                         ("structured", ["situation"]))


if __name__ == "__main__":
    unittest.main()
