"""The flow from the command line: the status, and a run up to the owner's move."""

import importlib.util
import os
import unittest
from pathlib import Path
from unittest import mock

from _flow_world import FlowWorld
from _util import DRAFT_PROTOCOL_DIR, HUMAN, temp_home
from click.testing import CliRunner

from auditpapers import approvals, flow, store
from auditpapers.cli import main
from auditpapers.db import connect

HAS_LANGGRAPH = importlib.util.find_spec("langgraph") is not None


class WithHome(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name).resolve() / "home"
        self.workspace = Path(self._tmp.name).resolve() / "copy"
        self.home.mkdir()
        self.workspace.mkdir()
        patch = mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(self.home)})
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop("AUDITPAPERS_DB_URL", None)
        self.db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(self.db.close)
        self.project = store.ensure_project(self.db, "alpha", HUMAN)
        self.world = FlowWorld(self.db, self.project, self.home)
        self.addCleanup(self.world.close)
        self.runner = CliRunner()

    def status(self):
        done = self.runner.invoke(main, ["flow", "status", "--project", "alpha"])
        self.assertEqual(done.exit_code, 0, done.output)
        return done.output


class Status(WithHome):
    def test_a_cold_start_reads_the_phase_whose_move_and_what_waits(self):
        self.assertIn("agent:planner", self.status())
        plan = self.world.ask(1, "session:s", "agent:planner")
        text = self.status()
        for expected in ("phase:   plan", "next:    human:owner", "gate 1", plan):
            self.assertIn(expected, text)
        self.world.decide(plan)
        self.assertIn("agent:programmer", self.status())

    def test_init_creates_the_project_with_its_protocol_and_dataset_once(self):
        words = ["flow", "init", "--project", "cell-agents", "--protocol-dir",
                 str(DRAFT_PROTOCOL_DIR), "--data", "synthetic"]
        first = self.runner.invoke(main, words)
        self.assertEqual(first.exit_code, 0, first.output)
        again = self.runner.invoke(main, words)
        self.assertEqual(again.output, first.output)
        counts = [self.db.one(f"SELECT COUNT(*) AS n FROM {table} t JOIN project p "  # nosec B608
                              f"ON p.id = t.project_id WHERE p.name = 'cell-agents'")["n"]
                  for table in ("protocol", "dataset")]
        self.assertEqual(counts, [1, 1])
        real = self.runner.invoke(main, words[:-1] + ["real"])
        self.assertNotEqual(real.exit_code, 0)                   # the draft is not signed
        refused = self.runner.invoke(main, [
            "flow", "run", "--project", "cell-agents", "--workspace", str(self.workspace),
            "--protocol-dir", str(DRAFT_PROTOCOL_DIR), "--job", "in-process",
            "--request", "x"])
        self.assertIn("runs in the container", refused.output)

    def test_the_report_shows_the_gates_and_says_when_a_review_was_not_timed(self):
        plan = self.world.ask(1, "session:s", "agent:planner")
        approvals.decide(self.db, plan, verdict="approved", prov=HUMAN, review_seconds=0,
                         rationale="ok")
        done = self.runner.invoke(main, ["flow", "report", "--project", "alpha"])
        self.assertEqual(done.exit_code, 0, done.output)
        for expected in ("phase:   code", plan, "agent:planner", "not recorded",
                         "rounds of code for the current plan: 0"):
            self.assertIn(expected, done.output)

    def test_what_is_blocked_is_said_and_an_unknown_project_is_an_error(self):
        plan = self.world.ask(1, "session:s", "agent:planner")
        self.world.decide(plan)
        for _ in range(flow.MAX_ROUNDS):
            self.world.ask(2, f"plan:{plan}", "agent:programmer")
        self.world.verdicts = ["fail"]
        self.world.workers().review(flow.position(self.db, self.project, self.home))
        self.assertIn("blocked: the cap", self.status())
        missing = self.runner.invoke(main, ["flow", "status", "--project", "nobody"])
        self.assertNotEqual(missing.exit_code, 0)


@unittest.skipUnless(HAS_LANGGRAPH, "langgraph is not installed")
class Running(WithHome):
    def run_flow(self):
        from auditpapers.orchestration import workers

        with mock.patch.object(workers, "build", lambda setup: self.world.workers()):
            return self.runner.invoke(main, [
                "flow", "run", "--project", "alpha", "--workspace", str(self.workspace),
                "--protocol-dir", str(DRAFT_PROTOCOL_DIR), "--data", "synthetic",
                "--job", "in-process", "--request", "reproduce the cell"])

    def test_each_run_goes_to_the_next_gate_and_the_last_one_says_done(self):
        phases = []
        for _ in range(4):
            done = self.run_flow()
            self.assertEqual(done.exit_code, 0, done.output)
            self.assertIn("next:    human:owner", done.output)
            phases.append(done.output.splitlines()[0].split()[-1])
            self.world.owner_approves()
        self.assertEqual(phases, ["plan", "code", "execution", "conclusions"])
        self.assertIn("done", self.run_flow().output)
        self.assertIn("done", self.run_flow().output)               # and stays done
        self.assertTrue((self.home / "flow-checkpoints.sqlite").is_file())

    def test_running_again_without_a_decision_calls_no_worker(self):
        self.run_flow()
        calls = list(self.world.calls)
        again = self.run_flow()
        self.assertEqual(again.exit_code, 0, again.output)
        self.assertIn("phase:   plan", again.output)
        self.assertEqual(self.world.calls, calls)

    def test_a_flow_that_stalls_ends_with_an_error_and_its_reason(self):
        self.world.failing = {"plan"}
        done = self.run_flow()
        self.assertNotEqual(done.exit_code, 0)
        self.assertIn("did not answer", done.output)

    def test_the_checkpoint_file_holds_no_evidence_of_the_project(self):
        self.run_flow()
        raw = (self.home / "flow-checkpoints.sqlite").read_bytes()
        self.assertNotIn(b"reproduce the cell", raw)
        self.assertNotIn(b"bundle", raw)


if __name__ == "__main__":
    unittest.main()
