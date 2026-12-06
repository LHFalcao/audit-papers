"""Where an experiment stands, from the database alone."""

import itertools
import unittest
from pathlib import Path

from _util import BUNDLE, HUMAN, PROTOCOL_SHA, agent, temp_home, world

from auditpapers import approvals, flow
from auditpapers.provenance import Provenance

_n = itertools.count(1)


class WithProject(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, self.beta = world()
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)

    def ask(self, gate, source, actor="agent:programmer", code=None):
        bundle = {**BUNDLE, "code": code or f"{next(_n):064d}"}
        return approvals.request(
            self.db, project_id=self.alpha, gate=gate, action=f"gate{gate}",
            subject_type="x", subject_id=f"s{next(_n)}", bundle=bundle, max_budget_usd=0.0,
            protocol_sha256=PROTOCOL_SHA, prov=Provenance(actor, source, run_ref="run_test"))

    def decide(self, approval_id, verdict="approved"):
        approvals.decide(self.db, approval_id, verdict=verdict, prov=HUMAN, review_seconds=10,
                         rationale="because")

    def review(self, code, verdict, findings=()):
        report = {"verdict": verdict, "findings": list(findings)}
        return flow.record_review(self.db, self.alpha, self.home, code, report,
                                  agent("agent:reviewer"))

    def at(self):
        found = flow.position(self.db, self.alpha, self.home)
        return found.phase, found.next, found.blocked is not None

    def code_sha(self, approval_id):
        return approvals.get(self.db, approval_id)["bundle"]["code"]


class Walking(WithProject):
    def test_the_whole_way_from_nothing_to_done(self):
        self.assertEqual(self.at(), ("plan", "agent:planner", False))
        plan = self.ask(1, "session:s1", "agent:planner")
        self.assertEqual(self.at(), ("plan", "human:owner", False))
        self.decide(plan)
        self.assertEqual(self.at(), ("code", "agent:programmer", False))
        code = self.ask(2, f"plan:{plan}")
        self.assertEqual(self.at(), ("review", "agent:reviewer", False))
        self.review(self.code_sha(code), "pass")
        self.assertEqual(self.at(), ("code", "human:owner", False))
        self.decide(code)
        self.assertEqual(self.at(), ("execution", "code", False))
        run = self.ask(3, f"code:{code}", "tool:conductor")
        self.assertEqual(self.at(), ("execution", "human:owner", False))
        self.decide(run)
        self.assertEqual(self.at(), ("execution", "code", False))
        approvals.transition(self.db, run, "executing", HUMAN)
        self.assertEqual(self.at(), ("execution", "run", False))
        approvals.transition(self.db, run, "completed", HUMAN)
        self.assertEqual(self.at(), ("conclusions", "code", False))
        conclusions = self.ask(4, f"execution:{run}", "tool:conductor")
        self.assertEqual(self.at(), ("conclusions", "human:owner", False))
        self.decide(conclusions)
        self.assertEqual(self.at(), ("done", "human:owner", False))
        found = flow.position(self.db, self.alpha, self.home)
        self.assertEqual(set(found.ids), {"plan", "code", "execution", "conclusions"})

    def test_a_position_is_the_same_whoever_asks_and_however_often(self):
        plan = self.ask(1, "session:s1", "agent:planner")
        first = flow.position(self.db, self.alpha, self.home).to_dict()
        self.assertEqual(flow.position(self.db, self.alpha, self.home).to_dict(), first)
        self.assertEqual(first["ids"], {"plan": plan})
        self.assertEqual(flow.position(self.db, self.beta, self.home).phase, "plan")
        self.assertEqual(flow.position(self.db, self.beta, self.home).next, "agent:planner")

    def test_a_rejected_plan_goes_back_to_the_planner_with_the_owner_s_reason(self):
        plan = self.ask(1, "session:s1", "agent:planner")
        self.decide(plan, "rejected")
        found = flow.position(self.db, self.alpha, self.home)
        self.assertEqual((found.phase, found.next), ("plan", "agent:planner"))
        self.assertIn("rejected", found.what)


class Reviewing(WithProject):
    def setUp(self):
        super().setUp()
        self.plan = self.ask(1, "session:s1", "agent:planner")
        self.decide(self.plan)

    def propose(self):
        return self.ask(2, f"plan:{self.plan}")

    def test_the_owner_does_not_see_code_that_no_review_passed(self):
        code = self.propose()
        self.assertEqual(self.at(), ("review", "agent:reviewer", False))
        self.review(self.code_sha(code), "fail", [{"rule": "R1", "line": 3}])
        self.assertEqual(self.at(), ("code", "agent:programmer", False))
        fixed = self.propose()
        self.assertEqual(self.at(), ("review", "agent:reviewer", False))   # a fresh review
        self.review(self.code_sha(fixed), "pass")
        self.assertEqual(self.at(), ("code", "human:owner", False))

    def test_a_review_of_other_code_does_not_count(self):
        self.propose()
        self.review("f" * 64, "pass")
        self.assertEqual(self.at(), ("review", "agent:reviewer", False))

    def test_a_review_whose_file_was_changed_or_removed_counts_as_no_review(self):
        code = self.propose()
        self.review(self.code_sha(code), "pass")
        (path,) = (self.home / "reviews").iterdir()
        path.write_text(path.read_text(encoding="utf-8").replace("pass", "fail"),
                        encoding="utf-8")
        self.assertEqual(self.at(), ("review", "agent:reviewer", False))
        path.unlink()
        self.assertEqual(self.at(), ("review", "agent:reviewer", False))

    def test_the_newest_review_of_the_same_code_is_the_one_that_counts(self):
        code = self.propose()
        self.review(self.code_sha(code), "pass")
        self.review(self.code_sha(code), "fail", [{"rule": "R1", "line": 1}])
        self.assertEqual(self.at(), ("code", "agent:programmer", False))

    def test_the_third_failed_round_stops_and_belongs_to_the_owner(self):
        for number in range(1, flow.MAX_ROUNDS + 1):
            code = self.propose()
            self.review(self.code_sha(code), "fail", [{"rule": "R1", "line": number}])
            expected = ("code", "agent:programmer", False) if number < flow.MAX_ROUNDS \
                else ("review", "human:owner", True)
            self.assertEqual(self.at(), expected, number)
        self.assertIn("cap", flow.position(self.db, self.alpha, self.home).blocked)

    def test_code_for_an_older_plan_does_not_move_a_newer_one(self):
        old_code = self.propose()
        self.review(self.code_sha(old_code), "pass")
        newer = self.ask(1, "session:s2", "agent:planner")
        self.decide(newer)
        self.assertEqual(self.at(), ("code", "agent:programmer", False))

    def test_a_model_that_failed_when_run_goes_back_to_the_programmer_within_the_cap(self):
        for number in range(1, flow.MAX_ROUNDS + 1):
            code = self.propose()
            self.review(self.code_sha(code), "pass")
            self.decide(code)
            run = self.ask(3, f"code:{code}", "tool:flow")
            self.decide(run)
            approvals.transition(self.db, run, "executing", HUMAN)
            approvals.transition(self.db, run, "failed", HUMAN,
                                 "ModelFailed: RuntimeError at model.py:91: gradient check failed")
            found = flow.position(self.db, self.alpha, self.home)
            if number < flow.MAX_ROUNDS:
                self.assertEqual((found.phase, found.next, found.blocked),
                                 ("code", "agent:programmer", None), number)
                self.assertEqual(found.ids["execution"], run)
            else:
                self.assertEqual((found.phase, found.next), ("execution", "human:owner"))
                self.assertIn("still fails", found.blocked)

    def test_an_execution_that_failed_is_blocked_for_the_owner(self):
        code = self.propose()
        self.review(self.code_sha(code), "pass")
        self.decide(code)
        run = self.ask(3, f"code:{code}", "tool:conductor")
        self.decide(run)
        approvals.transition(self.db, run, "executing", HUMAN)
        approvals.transition(self.db, run, "failed", HUMAN, "out of memory")
        self.assertEqual(self.at(), ("execution", "human:owner", True))


class Measuring(WithProject):
    def test_measures_count_what_the_records_hold_and_nothing_else(self):
        plan = self.ask(1, "session:s1", "agent:planner")
        self.decide(plan)
        for _ in range(2):
            self.ask(2, f"plan:{plan}")
        found = flow.measures(self.db, self.alpha, self.home)
        self.assertEqual((found["position"]["phase"], found["rounds_of_code"]), ("review", 2))
        self.assertEqual([(g["gate"], g["state"]) for g in found["gates"]],
                         [(1, "approved"), (2, "waiting"), (2, "waiting")])
        self.assertAlmostEqual(found["review_minutes"], 0.2)             # ten seconds
        self.assertEqual((found["agent_calls"], found["tool_calls"], found["results"],
                          found["reference"]), ([], [], [], None))

    def test_a_review_that_was_never_timed_is_reported_as_absent_not_as_zero(self):
        plan = self.ask(1, "session:s1", "agent:planner")
        approvals.decide(self.db, plan, verdict="approved", prov=HUMAN, review_seconds=0,
                         rationale="ok")
        self.assertIsNone(flow.measures(self.db, self.alpha, self.home)["review_minutes"])


if __name__ == "__main__":
    unittest.main()
