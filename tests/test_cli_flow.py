"""The flow from the command line: the status, and a run up to the owner's move."""

import importlib.util
import json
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

    def init(self, project):
        return self.runner.invoke(main, ["flow", "init", "--project", project, "--protocol-dir",
                                         str(DRAFT_PROTOCOL_DIR), "--data", "synthetic"])

    def run_flow(self, project="alpha"):
        """`flow run` on the scripted workers of the world, with no adapter of a provider built."""
        # Imported here: this class is also used where the orchestration extra is not installed.
        from auditpapers.orchestration import workers

        with mock.patch("auditpapers.cli.ClaudeCodeProvider", return_value=object()), \
                mock.patch("auditpapers.cli.CodexProvider", return_value=object()), \
                mock.patch.object(workers, "build", lambda setup: self.world.workers()):
            return self.runner.invoke(main, ["flow", "run", "--project", project, "--workspace", str(self.workspace),
                                             "--protocol-dir", str(DRAFT_PROTOCOL_DIR), "--data", "synthetic",
                                             "--request", "reproduce the cell"])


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

    def test_agent_written_code_never_runs_in_the_command_s_own_process(self):
        # P-52: never in the process that holds the database. flow run and measure cell
        # run code an agent wrote, on synthetic data as on real data. Should the refusal
        # regress, the providers and the working copy fail the test before anything runs.
        stop = AssertionError("the command went past its refusal")
        for name in ("ClaudeCodeProvider", "CodexProvider", "AntigravityProvider"):
            patch = mock.patch(f"auditpapers.cli.{name}", side_effect=stop)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch("auditpapers.cli.firstrun.make_workspace", side_effect=stop)
        patch.start()
        self.addCleanup(patch.stop)
        for words in (["flow", "run", "--project", "alpha", "--workspace", str(self.workspace),
                       "--protocol-dir", str(DRAFT_PROTOCOL_DIR), "--request", "x"],
                      ["measure", "cell", "--protocol-dir", str(DRAFT_PROTOCOL_DIR)]):
            for data in ("real", "synthetic"):
                with self.subTest(command=words[:2], data=data):
                    refused = self.runner.invoke(main, [*words, "--data", data, "--job", "in-process"])
                    self.assertEqual(refused.exit_code, 2, refused.output)
                    self.assertIn("Invalid value for '--job'", refused.output)

    def test_the_report_shows_the_gates_and_says_when_a_review_was_not_timed(self):
        plan = self.world.ask(1, "session:s", "agent:planner")
        approvals.decide(self.db, plan, verdict="approved", prov=HUMAN, review_seconds=None,
                         rationale="ok")
        done = self.runner.invoke(main, ["flow", "report", "--project", "alpha"])
        self.assertEqual(done.exit_code, 0, done.output)
        for expected in ("phase:   code", plan, "agent:planner", "not recorded",
                         "rounds of code for the current plan: 0"):
            self.assertIn(expected, done.output)

    def test_the_report_refuses_a_reference_no_project_has(self):
        """Final review R-0609: a --reference no project has ended the report with exit 0 and no word
        about it, as if the reference had no result."""
        done = self.runner.invoke(main, ["flow", "report", "--project", "alpha", "--reference", "nobody"])
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIsInstance(done.exception, SystemExit, repr(done.exception))
        self.assertIn("project 'nobody' not found", done.output)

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

    def test_a_spent_day_ends_in_the_refusal_and_records_no_answer(self):
        # agents-G6: the lock's refusal reaches the command as a note, not a traceback. The plan
        # worker asks the real call guard, after a session spent the day's tokens.
        from test_literature import spend_the_day

        from auditpapers import callguard

        spend_the_day(self.db, self.project)
        answers = self.db.one("SELECT COUNT(*) AS n FROM task")["n"]

        def plan(position):
            callguard.check(self.db, project_id=self.project, role="agent:planner", contract="plan",
                            prompt_sha256="1" * 64, input_sha256="2" * 64, run_ref="run_test",
                            billing="subscription")
            raise AssertionError("the call guard let the call go")

        import dataclasses
        self.world.workers = lambda real=self.world.workers: dataclasses.replace(real(), plan=plan)
        done = self.run_flow()
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIsInstance(done.exception, SystemExit, repr(done.exception))
        self.assertIn("plan was refused by a limit", done.output)
        self.assertIn("nothing more is asked until the window passes", done.output)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM task")["n"], answers)
        stalled = self.db.one("SELECT details_json FROM audit_log WHERE action = 'flow:stalled' "
                              "ORDER BY seq DESC LIMIT 1")
        self.assertIs(json.loads(stalled["details_json"])["refused_by_limit"], True)

    def test_the_checkpoint_file_holds_no_evidence_of_the_project(self):
        self.run_flow()
        raw = (self.home / "flow-checkpoints.sqlite").read_bytes()
        self.assertNotIn(b"reproduce the cell", raw)
        self.assertNotIn(b"bundle", raw)


if __name__ == "__main__":
    unittest.main()
