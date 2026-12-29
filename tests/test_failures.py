"""When an agent fails: one action per situation, and the rate at which each role fails."""

import re
import unittest

from _util import world

from auditpapers import calls, db, failures
from auditpapers.failures import Policy, decide


def record(db, project, role, status, provider="claude-code", model="m1", mode="fresh", n=1):
    for index in range(n):
        calls.record_task(
            db, project_id=project, role=role, provider=provider, model=model, contract="experiment_spec",
            prompt_sha256="1" * 64, input_sha256=f"{index:064d}", status=status, run_ref="run_test",
            output={"k": index} if status == "ok" else None,
            error=None if status == "ok" else "it failed", mode=mode,
            cached_from=None)


class Decide(unittest.TestCase):
    def test_a_first_failure_is_tried_again_once(self):
        for kind in ("no_answer_in_time", "answer_outside_contract", "provider_error"):
            self.assertEqual(decide(kind, attempt=1).action, "retry", kind)
            self.assertEqual(decide(kind, attempt=2).action, "ask_owner", kind)

    def test_a_provider_limit_is_not_retried_and_another_provider_may_take_over(self):
        self.assertEqual(decide("provider_limit", attempt=1, providers_left=1).action, "fall_back")
        self.assertEqual(decide("provider_limit", attempt=1, providers_left=0).action, "ask_owner")

    def test_an_answer_outside_the_contract_does_not_go_to_another_family_by_default(self):
        self.assertEqual(decide("answer_outside_contract", attempt=2, providers_left=3).action, "ask_owner")
        allowed = Policy.from_dict({"fall_back_on": ["provider_limit", "answer_outside_contract"]})
        self.assertEqual(decide("answer_outside_contract", attempt=2, providers_left=3, policy=allowed).action,
                         "fall_back")

    def test_a_stop_by_budget_or_data_policy_is_never_retried_or_routed_around(self):
        generous = Policy(retries={"provider_error": 5}, degrade_to="checklist", breaker=99)
        found = decide("stopped_by_policy", attempt=1, providers_left=5, policy=generous)
        self.assertEqual(found.action, "ask_owner")
        self.assertIn("decision", found.reason)
        for body in ({"retries": {"stopped_by_policy": 1}}, {"fall_back_on": ["stopped_by_policy"]}):
            with self.assertRaisesRegex(ValueError, "never retried"):
                Policy.from_dict(body)

    def test_a_role_with_a_deterministic_stand_in_degrades_before_asking_the_owner(self):
        reviewer = Policy.from_dict({"degrade_to": "checklist"})
        found = decide("no_answer_in_time", attempt=2, policy=reviewer)
        self.assertEqual(found.action, "degrade")
        self.assertIn("checklist", found.reason)
        self.assertEqual(decide("no_answer_in_time", attempt=1, policy=reviewer).action, "retry")

    def test_a_role_that_keeps_failing_is_stopped_for_the_run(self):
        self.assertEqual(decide("provider_error", attempt=1, failures_in_a_row=2).action, "retry")
        self.assertEqual(decide("provider_error", attempt=1, failures_in_a_row=3).action, "stop_role")
        self.assertEqual(decide("provider_limit", attempt=1, providers_left=2, failures_in_a_row=3).action,
                         "stop_role")
        patient = Policy.from_dict({"breaker": 10})
        self.assertEqual(decide("provider_error", attempt=1, failures_in_a_row=3, policy=patient).action, "retry")

    def test_every_kind_and_every_situation_ends_in_one_known_action(self):
        for kind in failures.KINDS.values():
            for attempt in (1, 2, 3):
                for left in (0, 1):
                    for row in (1, 3):
                        for policy in (Policy(), Policy(degrade_to="checklist")):
                            found = decide(kind, attempt=attempt, providers_left=left, failures_in_a_row=row,
                                           policy=policy)
                            self.assertIn(found.action, failures.ACTIONS)
                            self.assertTrue(found.reason)

    def test_the_kinds_are_the_failed_statuses_of_a_call(self):
        """Final review R-0597: the kinds restated the statuses of a call with nothing tying them.

        The statuses are those the database accepts for a call row (the CHECK of the table task).
        """
        sql = (db.SQL_DIR / "core" / "007_agent_calls.sql").read_text(encoding="utf-8")
        check = re.search(r"CHECK \(status IN \(([^)]*)\)\)", sql)
        self.assertIsNotNone(check, "the CHECK of task.status was not found")
        self.assertEqual(set(failures.KINDS), set(re.findall(r"'(\w+)'", check.group(1))) - {"ok"})

    def test_an_unknown_kind_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown kind"):
            decide("tired", attempt=1)
        with self.assertRaisesRegex(ValueError, "unknown kind"):
            Policy.from_dict({"retries": {"tired": 2}})
        with self.assertRaisesRegex(ValueError, "not the status of a failed call"):
            failures.kind_of("ok")


class Report(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, self.beta = world()

    def test_failures_are_counted_per_role_provider_and_model(self):
        record(self.db, self.alpha, "agent:planner", "ok", n=3)
        record(self.db, self.alpha, "agent:planner", "timeout")
        record(self.db, self.alpha, "agent:reviewer", "invalid", provider="codex", n=2)
        record(self.db, self.alpha, "agent:reviewer", "quota", provider="codex")
        record(self.db, self.alpha, "agent:reviewer", "ok", provider="codex")
        record(self.db, self.beta, "agent:planner", "error")
        found = failures.report(self.db, self.alpha)
        self.assertEqual((found["calls"], found["failed"]), (8, 4))
        self.assertAlmostEqual(found["failure_rate"], 0.5)
        groups = {(g["role"], g["provider"]): g for g in found["groups"]}
        self.assertEqual(groups[("agent:planner", "claude-code")]["by_kind"], {"no_answer_in_time": 1})
        self.assertAlmostEqual(groups[("agent:planner", "claude-code")]["failure_rate"], 0.25)
        self.assertEqual(groups[("agent:reviewer", "codex")]["by_kind"],
                         {"answer_outside_contract": 2, "provider_limit": 1})
        self.assertEqual(failures.report(self.db)["calls"], 9)

    def test_no_call_gives_no_rate(self):
        found = failures.report(self.db, self.alpha)
        self.assertEqual((found["calls"], found["failure_rate"], found["groups"]), (0, None, []))


if __name__ == "__main__":
    unittest.main()
