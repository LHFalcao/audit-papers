"""The flow as a LangGraph graph. Skipped where the library is not installed."""

import importlib.util
import unittest

from _flow_world import FlowWorld

from auditpapers import flow

HAS_LANGGRAPH = importlib.util.find_spec("langgraph") is not None


@unittest.skipUnless(HAS_LANGGRAPH, "langgraph is not installed")
class Graph(unittest.TestCase):
    def setUp(self):
        from langgraph.checkpoint.memory import InMemorySaver

        from auditpapers.orchestration import graph as graph_module

        self.module = graph_module
        self.world = FlowWorld()
        self.addCleanup(self.world.close)
        self.saver = InMemorySaver()
        self.graph = self.build()

    def build(self, **options):
        return self.module.build(self.world.db, self.world.home, self.world.workers(),
                                 checkpointer=self.saver, **options)

    def approvals(self):
        return self.world.db.one("SELECT COUNT(*) AS n FROM approval")["n"]

    def test_the_flow_stops_at_every_gate_and_ends_when_the_last_is_decided(self):
        paused = self.module.start(self.graph, self.world.project, "t1")
        seen = []
        while paused is not None:
            self.assertEqual(paused["next"], flow.OWNER)
            seen.append(paused["phase"])
            self.world.owner_approves()
            paused = self.module.resume(self.graph, "t1")
        self.assertEqual(seen, ["plan", "code", "execution", "conclusions"])
        self.assertEqual(self.world.calls, ["plan", "program", "review", "request_execution",
                                            "execute", "conclude"])
        self.assertEqual(flow.position(self.world.db, self.world.project,
                                       self.world.home).phase, "done")

    def test_resuming_without_a_decision_waits_at_the_same_place_and_writes_nothing(self):
        first = self.module.start(self.graph, self.world.project, "t1")
        rows, calls = self.approvals(), list(self.world.calls)
        for _ in range(3):
            again = self.module.resume(self.graph, "t1")
            self.assertEqual((again["phase"], again["next"], again["ids"]),
                             (first["phase"], first["next"], first["ids"]))
        self.assertEqual((self.approvals(), self.world.calls), (rows, calls))

    def test_what_is_passed_on_resume_cannot_pass_a_gate(self):
        from langgraph.types import Command

        self.module.start(self.graph, self.world.project, "t1")
        config = {"configurable": {"thread_id": "t1"}}
        for value in (True, "approved", {"approved": True, "state": "approved"}):
            result = self.graph.invoke(Command(resume=value), config)
            self.assertEqual(result["__interrupt__"][0].value["phase"], "plan")
        self.assertEqual(self.world.calls, ["plan"])

    def test_a_rejection_in_the_database_sends_the_flow_back(self):
        self.module.start(self.graph, self.world.project, "t1")
        waiting = self.world.db.one("SELECT id FROM approval WHERE state = 'waiting'")
        self.world.decide(waiting["id"], "rejected")
        paused = self.module.resume(self.graph, "t1")
        self.assertEqual((paused["phase"], paused["next"]), ("plan", flow.OWNER))
        self.assertEqual(self.world.calls, ["plan", "plan"])        # a new plan was proposed

    def test_the_state_holds_identifiers_and_no_evidence(self):
        self.module.start(self.graph, self.world.project, "t1")
        state = self.graph.get_state({"configurable": {"thread_id": "t1"}}).values
        self.assertLessEqual(set(state), {"project_id", "steps", "phase", "next", "ids",
                                          "blocked", "note"})
        self.assertEqual(state["project_id"], self.world.project)
        self.assertEqual(set(state["ids"]), {"plan"})

    def test_a_new_graph_over_the_same_checkpoints_goes_on_from_the_database(self):
        self.module.start(self.graph, self.world.project, "t1")
        self.world.owner_approves()
        rebuilt = self.build()                                       # as after a restart
        paused = self.module.resume(rebuilt, "t1")
        self.assertEqual((paused["phase"], paused["next"]), ("code", flow.OWNER))

    def test_a_thread_with_no_checkpoint_starts_from_where_the_database_is(self):
        self.module.start(self.graph, self.world.project, "t1")
        self.world.owner_approves()
        paused = self.module.start(self.graph, self.world.project, "lost-and-new")
        self.assertEqual((paused["phase"], paused["next"]), ("code", flow.OWNER))
        self.assertEqual(self.world.calls.count("plan"), 1)

    def test_a_stalled_worker_stops_the_flow_for_the_owner_with_the_reason(self):
        self.world.failing = {"plan"}
        paused = self.module.start(self.graph, self.world.project, "t1")
        self.assertIn("did not answer", paused["note"])
        self.assertEqual(self.world.calls, ["plan"])
        self.world.failing = set()
        paused = self.module.resume(self.graph, "t1")
        self.assertEqual((paused["phase"], paused["next"], paused["note"]),
                         ("plan", flow.OWNER, None))

    def test_the_cap_of_rounds_ends_in_a_wait_and_not_in_a_loop(self):
        self.world.verdicts = ["fail"] * 10
        self.module.start(self.graph, self.world.project, "t1")
        self.world.owner_approves()
        paused = self.module.resume(self.graph, "t1")
        self.assertIn("cap", paused["blocked"])
        self.assertEqual(self.world.calls.count("program"), flow.MAX_ROUNDS)

    def test_a_limit_of_steps_stops_a_flow_that_keeps_working(self):
        graph = self.build(max_steps=2)
        self.module.start(graph, self.world.project, "t1")
        self.world.owner_approves()
        paused = self.module.resume(graph, "t1")
        self.assertEqual(paused["steps"], 2)
        self.assertEqual(self.world.calls, ["plan", "program", "review"])


if __name__ == "__main__":
    unittest.main()
