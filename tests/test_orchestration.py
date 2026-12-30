"""One step of the flow at a time, with scripted workers."""

import dataclasses
import unittest

from _flow_world import FlowWorld

from auditpapers import audit, flow
from auditpapers.callguard import RUN, CallLimitReached
from auditpapers.flow import Position
from auditpapers.orchestration import advance, worker_for


class WithWorld(unittest.TestCase):
    def setUp(self):
        self.world = FlowWorld()
        self.addCleanup(self.world.close)
        self.workers = self.world.workers()

    def step(self):
        return advance(self.world.db, self.world.project, self.world.home, self.workers)

    def run_to_owner(self, limit=20):
        for _ in range(limit):
            step = self.step()
            if not step.moved:
                return step
        self.fail("the flow did not reach the owner")


class Stepping(WithWorld):
    def test_each_step_calls_one_worker_and_the_owner_s_moves_call_none(self):
        self.assertEqual(self.run_to_owner().after.next, flow.OWNER)        # gate 1
        self.assertEqual(self.world.calls, ["plan"])
        self.world.owner_approves()
        self.run_to_owner()                                                 # gate 2
        self.assertEqual(self.world.calls, ["plan", "program", "review"])
        self.world.owner_approves()
        self.run_to_owner()                                                 # gate 3
        self.world.owner_approves()
        self.run_to_owner()                                                 # gate 4
        self.assertEqual(self.world.calls, ["plan", "program", "review", "request_execution",
                                            "execute", "conclude"])
        self.world.owner_approves()
        last = self.step()
        self.assertEqual((last.after.phase, last.did), ("done", None))
        self.assertEqual(audit.verify(self.world.db), (True, None))

    def test_nothing_is_done_while_the_move_is_the_owner_s(self):
        self.run_to_owner()
        rows = self.world.db.one("SELECT COUNT(*) AS n FROM approval")["n"]
        for _ in range(3):
            step = self.step()
            self.assertEqual((step.did, step.note, step.moved), (None, None, False))
        self.assertEqual(self.world.calls, ["plan"])
        self.assertEqual(self.world.db.one("SELECT COUNT(*) AS n FROM approval")["n"], rows)

    def test_a_failed_review_sends_the_code_back_and_the_cap_stops_the_cycle(self):
        self.world.verdicts = ["fail", "fail", "fail"]
        self.run_to_owner()
        self.world.owner_approves()
        stopped = self.run_to_owner()
        self.assertEqual(self.world.calls[1:], ["program", "review"] * flow.MAX_ROUNDS)
        self.assertEqual((stopped.after.next, stopped.did), (flow.OWNER, None))
        self.assertIn("cap", stopped.after.blocked)

    def test_a_worker_that_fails_or_does_nothing_is_reported_and_not_called_again_here(self):
        self.world.failing = {"plan"}
        step = self.step()
        self.assertEqual((step.did, step.moved), ("plan", False))
        self.assertIn("did not answer", step.note)
        self.world.failing, self.world.idle = set(), {"plan"}
        step = self.step()
        self.assertIn("nothing changed", step.note)
        self.assertEqual(self.world.calls, ["plan", "plan"])
        actions = [entry["action"] for entry in audit.tail(self.world.db, 10)]
        self.assertEqual(actions.count("flow:stalled"), 2)

    def test_a_call_a_limit_refuses_ends_the_step_as_a_recorded_stop_and_not_an_error(self):
        def refused(position):
            self.world.calls.append("plan")
            raise CallLimitReached("this run already made 300 agent calls (limit 300)", lock=RUN)

        self.workers = dataclasses.replace(self.workers, plan=refused)
        step = self.step()
        self.assertEqual((step.did, step.moved, step.refused_by_limit), ("plan", False, True))
        self.assertIn("refused by a limit", step.note)
        self.assertIn("already made 300 agent calls", step.note)
        (entry,) = [e for e in audit.tail(self.world.db, 10) if e["action"] == "flow:stalled"]
        self.assertIn("refused by a limit", entry["details"]["note"])
        self.world.failing = {"plan"}
        self.workers = dataclasses.replace(self.workers, plan=self.world.workers().plan)
        failed = self.step()                       # a stall of another kind is not a stop
        self.assertEqual((failed.moved, failed.refused_by_limit), (False, False))

    def test_every_step_is_in_the_audit_log_with_where_it_went(self):
        self.step()
        (entry,) = [e for e in audit.tail(self.world.db, 10) if e["action"] == "flow:step"]
        self.assertEqual((entry["actor"], entry["subject_id"]), ("tool:flow", self.world.project))
        details = entry["details"]
        self.assertEqual((details["worker"], details["to"]), ("plan", ["plan", flow.OWNER]))


class NoWorkerForAGate(unittest.TestCase):
    def test_no_position_that_belongs_to_the_owner_or_a_run_has_a_worker(self):
        for who in (flow.OWNER, flow.RUN):
            for phase in ("plan", "code", "review", "execution", "conclusions", "done"):
                self.assertIsNone(worker_for(Position(phase, who, "x")), (phase, who))
        self.assertIsNone(worker_for(Position("code", flow.PROGRAMMER, "x", blocked="cap")))
        self.assertIsNone(worker_for(Position("done", flow.CODE, "x")))
        self.assertEqual(worker_for(Position("execution", flow.CODE, "x")), "request_execution")
        self.assertEqual(worker_for(Position("execution", flow.CODE, "x",
                                             {"execution": "apr_1"})), "execute")


if __name__ == "__main__":
    unittest.main()
