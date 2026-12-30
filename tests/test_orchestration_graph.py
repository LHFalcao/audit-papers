"""The flow as a LangGraph graph. Skipped where the library is not installed."""

import importlib.util
import unittest

from _flow_world import FlowWorld

from auditpapers import flow

HAS_LANGGRAPH = importlib.util.find_spec("langgraph") is not None


def refused_plan(world):
    """A planner whose call the outer lock refuses, every time it is called."""
    from auditpapers.callguard import DAY, CallLimitReached

    def plan(position):
        world.calls.append("plan")
        raise CallLimitReached("the subscription calls of all projects used 7000001 tokens", lock=DAY)

    return plan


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
                                          "blocked", "note", "stalls", "decision", "refused"})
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

    def test_a_call_a_limit_refuses_stops_the_flow_for_the_owner_and_raises_nothing(self):
        from dataclasses import replace

        workers = self.world.workers()
        graph = self.module.build(self.world.db, self.world.home,
                                  replace(workers, plan=refused_plan(self.world)),
                                  checkpointer=self.saver)
        paused = self.module.go(graph, self.world.project, "t1")
        self.assertIn("refused by a limit", paused["note"])
        self.assertEqual(self.world.calls, ["plan"])
        again = self.module.go(graph, self.world.project, "t1")       # still refused, still no error
        self.assertIn("refused by a limit", again["note"])

    def test_the_cap_of_rounds_ends_in_a_wait_and_not_in_a_loop(self):
        self.world.verdicts = ["fail"] * 10
        self.module.start(self.graph, self.world.project, "t1")
        self.world.owner_approves()
        paused = self.module.resume(self.graph, "t1")
        self.assertIn("cap", paused["blocked"])
        self.assertEqual(self.world.calls.count("program"), flow.MAX_ROUNDS)

    def test_a_run_that_died_inside_a_step_goes_on_from_the_database(self):
        from dataclasses import replace

        workers = self.world.workers()
        died = []

        def dying_plan(position):
            if not died:
                died.append(1)
                raise KeyboardInterrupt
            workers.plan(position)

        graph = self.module.build(self.world.db, self.world.home,
                                  replace(workers, plan=dying_plan), checkpointer=self.saver)
        with self.assertRaises(KeyboardInterrupt):
            self.module.go(graph, self.world.project, "t1")
        paused = self.module.go(graph, self.world.project, "t1")       # no interrupt to resume
        self.assertEqual((paused["phase"], paused["next"]), ("plan", flow.OWNER))
        self.assertEqual(self.world.calls, ["plan"])
        again = self.module.go(graph, self.world.project, "t1")        # now there is one
        self.assertEqual((again["phase"], again["next"]), ("plan", flow.OWNER))
        self.world.owner_approves()
        paused = self.module.go(graph, self.world.project, "t1")
        self.assertEqual((paused["phase"], paused["next"]), ("code", flow.OWNER))

    def test_a_limit_of_steps_stops_a_flow_that_keeps_working(self):
        graph = self.build(max_steps=2)
        self.module.start(graph, self.world.project, "t1")
        self.world.owner_approves()
        paused = self.module.resume(graph, "t1")
        self.assertEqual(paused["steps"], 2)
        self.assertEqual(self.world.calls, ["plan", "program", "review"])


@unittest.skipUnless(HAS_LANGGRAPH, "langgraph is not installed")
class WithConductor(unittest.TestCase):
    """A scripted conductor: what it may change in the flow, and what it may not."""

    def setUp(self):
        from langgraph.checkpoint.memory import InMemorySaver

        from auditpapers.orchestration import graph as graph_module

        self.module = graph_module
        self.world = FlowWorld()
        self.addCleanup(self.world.close)
        self.says = []                    # scripted choices; default "proceed"
        self.asked = []                   # (phase, whose move, note, stalls) each time
        self.graph = graph_module.build(self.world.db, self.world.home, self.world.workers(),
                                        checkpointer=InMemorySaver(), conductor=self.conductor)

    def conductor(self, position, note, stalls):
        from auditpapers.orchestration.conductor import Choice

        self.asked.append((position.phase, position.next, note, stalls))
        said = self.says.pop(0) if self.says else "proceed"
        return Choice(said, "scripted", asked=True)

    def test_a_flow_with_nothing_to_decide_never_asks_the_conductor(self):
        paused = self.module.start(self.graph, self.world.project, "t1")
        while paused is not None:
            self.world.owner_approves()
            paused = self.module.resume(self.graph, "t1")
        self.assertEqual(self.asked, [])
        self.assertEqual(len(self.world.calls), 6)

    def test_after_a_stall_it_may_retry_once_and_then_code_stops_the_flow(self):
        self.world.failing = {"plan"}
        paused = self.module.start(self.graph, self.world.project, "t1")
        self.assertEqual(self.world.calls, ["plan", "plan"])            # one retry, no more
        self.assertEqual([entry[3] for entry in self.asked], [1])       # asked once
        self.assertIn("no further retry", paused["note"])
        self.world.failing = set()
        paused = self.module.resume(self.graph, "t1")
        self.assertEqual((paused["phase"], paused["next"], paused["note"]),
                         ("plan", flow.OWNER, None))

    def test_it_can_stop_the_flow_for_the_owner_when_a_review_failed(self):
        self.world.verdicts = ["fail"]
        self.says = ["escalate"]
        self.module.start(self.graph, self.world.project, "t1")
        self.world.owner_approves()
        paused = self.module.resume(self.graph, "t1")
        self.assertIn("the conductor stopped the flow", paused["note"])
        self.assertEqual(self.world.calls, ["plan", "program", "review"])
        self.assertEqual(self.asked[-1][:2], ("code", flow.PROGRAMMER))
        paused = self.module.resume(self.graph, "t1")                   # the owner said go on
        self.assertEqual((paused["phase"], paused["next"]), ("code", flow.OWNER))

    def test_an_answer_that_is_not_proceed_moves_nothing_and_no_answer_passes_a_gate(self):
        self.world.failing = {"plan"}
        self.says = ["approve"]
        paused = self.module.start(self.graph, self.world.project, "t1")
        self.assertEqual(self.world.calls, ["plan"])
        self.assertIn("the conductor stopped the flow", paused["note"])
        self.world.failing = set()
        self.says = ["approve", "pass_gate"]
        paused = self.module.resume(self.graph, "t1")
        self.assertEqual((paused["phase"], paused["next"]), ("plan", flow.OWNER))
        for _ in range(2):
            paused = self.module.resume(self.graph, "t1")
            self.assertEqual((paused["phase"], paused["next"]), ("plan", flow.OWNER))
        self.assertEqual(self.world.db.one(
            "SELECT COUNT(*) AS n FROM approval WHERE state != 'waiting'")["n"], 0)

    def test_a_call_a_limit_refuses_is_not_retried_and_the_conductor_is_not_asked(self):
        from dataclasses import replace

        from langgraph.checkpoint.memory import InMemorySaver

        workers = replace(self.world.workers(), plan=refused_plan(self.world))
        graph = self.module.build(self.world.db, self.world.home, workers,
                                  checkpointer=InMemorySaver(), conductor=self.conductor)
        paused = self.module.start(graph, self.world.project, "t1")
        self.assertEqual((self.world.calls, self.asked), (["plan"], []))
        self.assertIn("refused by a limit", paused["note"])

    def test_a_conductor_a_limit_refuses_is_recorded_as_not_asked_and_the_pause_says_so(self):
        from langgraph.checkpoint.memory import InMemorySaver

        from auditpapers import audit, callguard, calls
        from auditpapers.orchestration import conductor as flow_conductor
        from auditpapers.providers.base import Capabilities, FakeProvider, RunContext, Usage

        provider = FakeProvider(capabilities=Capabilities(
            billing="subscription", family="anthropic", auth_context="cli-login"), script=[])
        calls.record_task(self.world.db, project_id=self.world.project, role="agent:programmer",
                          provider="claude-code", model="m", contract="session",
                          prompt_sha256="7" * 64, input_sha256="8" * 64, status="ok",
                          run_ref="ses_earlier", output={"result": "done"},
                          usage=Usage(tokens_in=callguard.TOKENS_PER_DAY))     # the day is spent

        def conductor(position, note, stalls):
            ctx = RunContext(db=self.world.db, run_id="run_flow", project_id=self.world.project,
                             agent=flow_conductor.ROLE)
            return flow_conductor.choose(ctx, [provider],
                                         flow_conductor.situation(position, note, stalls))

        self.world.failing = {"plan"}                       # a stall: the conductor is asked
        graph = self.module.build(self.world.db, self.world.home, self.world.workers(),
                                  checkpointer=InMemorySaver(), conductor=conductor)
        paused = self.module.start(graph, self.world.project, "t1")
        self.assertEqual(provider.calls, [])
        (entry,) = [entry for entry in audit.tail(self.world.db, 50)
                    if entry["action"].startswith("flow:conductor")]
        self.assertEqual((entry["action"], entry["details"]["asked"],
                          entry["details"]["refused_by_limit"]),
                         ("flow:conductor-escalate", False, True))
        self.assertTrue(paused["refused_by_limit"])
        self.assertIn("a limit refused the call", paused["note"])

    def test_a_conductor_that_answered_is_recorded_as_asked(self):
        from auditpapers import audit

        self.world.failing = {"plan"}
        self.module.start(self.graph, self.world.project, "t1")
        entries = [entry for entry in reversed(audit.tail(self.world.db, 50))
                   if entry["action"].startswith("flow:conductor")]
        # Asked once (proceed); then code stops the flow without asking.
        self.assertEqual([(e["action"], e["details"]["asked"]) for e in entries],
                         [("flow:conductor-proceed", True), ("flow:conductor-escalate", False)])
        self.assertFalse(any(e["details"]["refused_by_limit"] for e in entries))

    def test_what_the_conductor_chose_is_in_the_audit_log(self):
        from auditpapers import audit

        self.world.failing = {"plan"}
        self.module.start(self.graph, self.world.project, "t1")
        actions = [entry["action"] for entry in audit.tail(self.world.db, 20)]
        self.assertIn("flow:conductor-proceed", actions)
        self.assertIn("flow:conductor-escalate", actions)


if __name__ == "__main__":
    unittest.main()
