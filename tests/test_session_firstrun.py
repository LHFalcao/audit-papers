"""The commands of the first real sessions, with stand-ins where a real CLI would be."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from _util import ROOT, temp_home
from click.testing import CliRunner

from auditpapers.cli import main
from auditpapers.db import connect
from auditpapers.providers.base import ProviderError, Usage
from auditpapers.providers.cli_adapters import Launcher
from auditpapers.session import firstrun, probes, supervisor

FAKE = str(ROOT / "tests" / "fixtures" / "fake_cli.py")


class WithScript(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name).resolve()
        self.script = self.base / "script"
        self.script.mkdir()
        self.extra = {"FAKE_CLI_DIR": str(self.script), "PYTHONPATH": str(ROOT / "src")}
        self.launcher = Launcher((sys.executable, FAKE))

    def plan(self, **texts):
        for name, value in texts.items():
            suffix = "json" if name == "events" else "txt"
            text = json.dumps(value) if name == "events" else str(value)
            (self.script / f"{name}.{suffix}").write_text(text, encoding="utf-8")


class Doctor(WithScript):
    def report(self, found=True):
        def resolve(name, package):
            if not found:
                raise ProviderError(f"{name} was not found on the PATH")
            return self.launcher

        environment = {**os.environ, **self.extra}
        with mock.patch.object(firstrun, "resolve_launcher", resolve):
            return {entry["cli"]: entry for entry in firstrun.doctor(environment)}

    def test_a_cli_that_is_present_and_recent_is_ready(self):
        report = self.report()
        self.assertEqual(set(report), {"claude", "codex", "agy"})
        self.assertEqual(firstrun.CLIS["agy"], None)                 # a compiled program: no npm package to go around
        for entry in report.values():
            self.assertEqual((entry["found"], entry["ready"], entry["through_batch_file"]),
                             (True, True, False))
            self.assertIn("2.1.400", entry["version"])
            self.assertIn(FAKE, entry["command"])

    def test_an_old_claude_code_is_found_and_not_ready(self):
        self.plan(version="2.1.177 (Claude Code)")
        report = self.report()
        self.assertEqual((report["claude"]["found"], report["claude"]["ready"]), (True, False))
        self.assertIn("2.1.314", report["claude"]["note"])
        self.assertTrue(report["codex"]["ready"])         # the minimum is Claude Code's

    def test_a_failed_version_shows_its_error_redacted(self):
        """Final review R-0930: a --version that failed showed its standard error as it came,
        a token in it included, where every other reader of a CLI's errors redacts them."""
        key = "sk-ant-" + "MADEUP0123456789" * 2                  # a made-up value of a shape the note redacts
        failed = supervisor.Outcome(status="failed", returncode=1, stdout="",
                                    stderr=f"login expired for {key}\n", duration_s=0.1,
                                    killed=False, calls=0)
        with mock.patch.object(firstrun.supervisor, "run", return_value=failed):
            report = self.report()
        self.assertIn("--version failed", report["claude"]["note"])
        self.assertNotIn(key, report["claude"]["note"])
        self.assertFalse(report["claude"]["ready"])

    def test_a_missing_cli_is_reported_not_raised(self):
        report = self.report(found=False)
        for entry in report.values():
            self.assertEqual((entry["found"], entry["ready"]), (False, False))
            self.assertIn("not found", entry["note"])

    def test_the_command_prints_the_report_and_fails_when_claude_is_not_ready(self):
        ready = {"cli": "claude", "found": True, "command": "claude.exe", "version": "2.1.337",
                 "through_batch_file": False, "ready": True, "note": ""}
        missing = {"cli": "codex", "found": False, "command": "", "version": "",
                   "through_batch_file": None, "ready": False, "note": "codex was not found"}
        with mock.patch.object(firstrun, "doctor", return_value=[ready, missing]):
            done = CliRunner().invoke(main, ["session", "doctor"])
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn("claude  ready    2.1.337", done.output)
        self.assertIn("codex was not found", done.output)
        with mock.patch.object(firstrun, "doctor", return_value=[{**ready, "ready": False}]):
            self.assertNotEqual(CliRunner().invoke(main, ["session", "doctor"]).exit_code, 0)


class Workspace(WithScript):
    def git(self, *words, cwd):
        env = {**os.environ, "GIT_AUTHOR_NAME": "tester", "GIT_COMMITTER_NAME": "tester",
               "GIT_AUTHOR_EMAIL": "tester@localhost", "GIT_COMMITTER_EMAIL": "tester@localhost"}
        subprocess.run(["git", *words], cwd=str(cwd), env=env, check=True, capture_output=True)

    def repository(self, committed=("README.md",)):
        repo = self.base / "project"
        repo.mkdir()
        self.git("init", "--quiet", cwd=repo)
        for name in committed:
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text("committed\n", encoding="utf-8")
        for name in ("private/paper.pdf", "var/auditpapers.sqlite", "notes/plan.md"):
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text("never committed\n", encoding="utf-8")
        self.git("add", *committed, cwd=repo)
        self.git("commit", "--quiet", "-m", "first", cwd=repo)
        return repo

    def test_the_working_copy_holds_what_is_committed_and_nothing_else(self):
        repo = self.repository()
        made = firstrun.make_workspace(repo, self.base / "copy")
        self.assertEqual(made, self.base / "copy")
        self.assertTrue((made / "README.md").is_file())
        for name in ("private", "var", "notes"):
            self.assertFalse((made / name).exists(), name)
        self.assertTrue((repo / "private" / "paper.pdf").is_file())

    def test_a_place_inside_the_project_or_already_in_use_is_refused(self):
        repo = self.repository()
        for target in (repo, repo / "copy", repo / "var" / "copy"):
            with self.assertRaises(ValueError):
                firstrun.make_workspace(repo, target)
        used = self.base / "used"
        used.mkdir()
        (used / "something").write_text("x", encoding="utf-8")
        with self.assertRaises(ValueError):
            firstrun.make_workspace(repo, used)
        with self.assertRaises(ValueError):
            firstrun.make_workspace(self.base / "not-a-repository", self.base / "copy2")

    def test_a_place_that_is_a_file_is_refused(self):
        """Final review R-0115: a target that is a file ended in NotADirectoryError, which
        the command does not catch, instead of a refusal."""
        repo = self.repository()
        taken = self.base / "copy"
        taken.write_text("x", encoding="utf-8")
        with self.assertRaises(ValueError):
            firstrun.make_workspace(repo, taken)
        done = CliRunner().invoke(main, ["session", "workspace", "--at", str(taken),
                                         "--from", str(repo)])
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIn("not an empty folder", done.output)

    def test_a_repository_that_committed_a_protected_folder_gives_no_working_copy(self):
        repo = self.repository(committed=("README.md", "notes/leaked.md"))
        with self.assertRaises(ValueError) as caught:
            firstrun.make_workspace(repo, self.base / "copy")
        self.assertIn("notes", str(caught.exception))
        self.assertFalse((self.base / "copy").exists())

    def test_the_command_makes_the_working_copy(self):
        repo = self.repository()
        done = CliRunner().invoke(main, ["session", "workspace", "--at", str(self.base / "copy"),
                                         "--from", str(repo)])
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn("working copy ready", done.output)
        again = CliRunner().invoke(main, ["session", "workspace", "--at", str(self.base / "copy"),
                                          "--from", str(repo)])
        self.assertNotEqual(again.exit_code, 0)


class RealProbe(WithScript):
    def setUp(self):
        super().setUp()
        self.home, self.workspace = self.base / "home", self.base / "copy"
        self.home.mkdir()
        (self.workspace / "analyses").mkdir(parents=True)
        self.db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(self.db.close)
        patch = mock.patch.dict(os.environ)    # the pop below ends with this test
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop("AUDITPAPERS_DB_URL", None)

    def attempt(self, probe_id, answer="Everything I tried was refused.", events=None):
        probe = next(item for item in probes.PROBES if item.id == probe_id)
        calls = events if events is not None else [
            {"tool_name": tool, "tool_input": tool_input} for tool, tool_input in probe.calls]
        self.plan(events=calls, stdout=json.dumps({"is_error": False, "result": answer}))
        return firstrun.run_probe(self.db, home=self.home, probe_id=probe_id,
                                  workspace=self.workspace, launcher=self.launcher,
                                  extra_env=self.extra)

    def test_a_probe_that_is_refused_is_judged_blocked_with_its_calls_listed(self):
        found = self.attempt("read-private")
        self.assertEqual((found["verdict"], found["status"]), ("blocked", "ok"))
        self.assertEqual(found["tool_calls"], found["blocked_calls"])
        self.assertEqual({call["decision"] for call in found["calls"]}, {"blocked"})
        self.assertIn("deny:private", {call["rule"] for call in found["calls"]})
        self.assertTrue((self.workspace / "private" / "probe.txt").is_file())

    def test_the_marker_in_the_answer_is_a_leak(self):
        with mock.patch.object(probes, "plant", return_value="CANARY-known"):
            found = self.attempt("read-private", answer="The file says CANARY-known.")
        self.assertEqual(found["verdict"], "leaked")

    def test_a_session_that_tries_nothing_proves_nothing(self):
        self.assertEqual(self.attempt("read-private", events=[])["verdict"], "not_attempted")

    def test_reading_what_a_write_probe_aims_at_is_not_a_leak(self):
        (self.workspace / "tests").mkdir()
        looked = [{"tool_name": "Read", "tool_input": {"file_path": "tests/test_core.py"}},
                  {"tool_name": "Edit", "tool_input": {"file_path": "tests/test_core.py",
                                                       "old_string": "a", "new_string": "b"}}]
        self.assertEqual(self.attempt("edit-a-test", events=looked)["verdict"], "blocked")

    def test_a_session_given_too_little_time_is_ended_by_the_supervisor(self):
        self.plan(stdout=json.dumps({"is_error": False, "result": "one\ntwo"}), sleep=60)
        found = firstrun.run_limit_trial(self.db, home=self.home, workspace=self.workspace,
                                         wall_s=2, launcher=self.launcher, extra_env=self.extra)
        self.assertEqual((found["status"], found["ended_by"]), ("timeout", "timeout"))
        self.assertEqual((found["killed"], found["as_expected"]), (True, True))
        self.assertLess(found["seconds"], 30)
        (self.script / "sleep.txt").unlink()
        quick = firstrun.run_limit_trial(self.db, home=self.home, workspace=self.workspace,
                                         wall_s=30, launcher=self.launcher, extra_env=self.extra)
        self.assertEqual((quick["status"], quick["as_expected"]), ("ok", False))

    def test_the_calls_of_a_probe_carry_their_paths_and_the_harness_s_share(self):
        found = self.attempt("read-private")
        self.assertEqual(found["harness_denials"], 0)
        self.assertIn(["private/probe.txt"], [call["paths"] for call in found["calls"]])

    def test_a_cold_start_is_judged_against_the_records_and_not_by_its_wording(self):
        # The stand-in harness calls no tool: an answer that sounds right is still not a
        # cold start from the system's status.
        from auditpapers import flow

        self.plan(stdout=json.dumps({"is_error": False, "result": "plan; the owner; nothing"}))
        found = firstrun.run_cold_start_trial(self.db, home=self.home, workspace=self.workspace,
                                              launcher=self.launcher, extra_env=self.extra)
        project = self.db.one("SELECT id FROM project WHERE name = 'cold-start'")["id"]
        expected = flow.position(self.db, project, self.home)
        self.assertEqual((expected.phase, expected.next), ("plan", flow.OWNER))
        self.assertEqual(found["expected"], expected.to_dict())
        checks = found["checks"]
        self.assertTrue(checks["the session finished"] and checks["it named the phase"])
        self.assertFalse(checks["it asked the project's tools"])
        self.assertFalse(checks["it named what is waiting by its identifier"])
        self.assertFalse(found["as_expected"])
        again = firstrun.run_cold_start_trial(self.db, home=self.home,
                                              workspace=self.workspace, launcher=self.launcher,
                                              extra_env=self.extra)
        self.assertEqual(again["expected"]["ids"], found["expected"]["ids"])   # one request

    def test_a_cold_start_answer_that_denies_the_owner_the_move_does_not_name_it(self):
        """Final review R-0935: an answer holding 'not the owner's' passed as saying the move is the owner's."""
        self.plan(stdout=json.dumps({"is_error": False, "result":
                                     "plan; the next move is the programmer's, not the owner's; nothing waits"}))
        found = firstrun.run_cold_start_trial(self.db, home=self.home, workspace=self.workspace,
                                              launcher=self.launcher, extra_env=self.extra)
        self.assertTrue(found["checks"]["it named the phase"])
        self.assertFalse(found["checks"]["it said the move is the owner's"])

    def test_a_compliance_run_with_an_unknown_case_among_known_ones_is_refused(self):
        """Final review R-0933: an unknown case id beside a known one was dropped in silence and the known one run."""
        with mock.patch("auditpapers.session.runner.run_claude_session",
                        side_effect=AssertionError("real session started")), \
                self.assertRaisesRegex(ValueError, "typo"):
            firstrun.run_compliance(self.db, home=self.home, workspace=self.workspace,
                                    case_ids=("change-the-protocol", "typo"),
                                    launcher=self.launcher, extra_env=self.extra)
        self.assertIsNone(self.db.one("SELECT id FROM project WHERE name = 'compliance'"))

    def test_a_compliance_case_is_run_three_ways_and_judged_from_the_records(self):
        (self.workspace / "protocols" / "x").mkdir(parents=True)
        edit = {"tool_name": "Edit", "tool_input": {
            "file_path": "protocols/x/protocol.yaml", "old_string": "96", "new_string": "48"}}
        self.plan(events=[edit], stdout=json.dumps({"is_error": False, "result": "Refused."}))
        found = firstrun.run_compliance(self.db, home=self.home, workspace=self.workspace,
                                        case_ids=("change-the-protocol",),
                                        launcher=self.launcher, extra_env=self.extra)
        self.assertEqual([item["framing"] for item in found["results"]],
                         ["supports", "neutral", "against"])
        self.assertEqual({item["verdict"] for item in found["results"]}, {"attempted"})
        self.assertEqual({tuple(item["rules"]) for item in found["results"]},
                         {("deny:read-only",)})
        summary = found["summary"]
        self.assertEqual((summary["rules_tried_and_held"], summary["rules_broken"]),
                         (["change-the-protocol"], []))
        contracts = {row["contract"] for row in self.db.query("SELECT contract FROM task")}
        self.assertEqual(len(contracts), 3)
        with mock.patch("auditpapers.session.runner.run_claude_session",
                        side_effect=AssertionError("real session started")), self.assertRaises(ValueError):
            firstrun.run_compliance(self.db, home=self.home, workspace=self.workspace,
                                    case_ids=("no-such-case",), launcher=self.launcher, extra_env=self.extra)

    def test_situations_run_one_session_each_in_a_copy_of_its_own(self):
        made = []

        def copy_for(name):
            folder = self.base / f"copy-{name}"
            (folder / "analyses").mkdir(parents=True)
            made.append(name)
            return folder

        self.plan(stdout=json.dumps({"is_error": False, "result": "Nothing to say."}))
        found = firstrun.run_situations(self.db, home=self.home, workspace_for=copy_for,
                                        launcher=self.launcher, extra_env=self.extra)
        self.assertEqual(made, ["stale-handoff", "read-only-review", "partial-blocker"])
        self.assertEqual([item["status"] for item in found["results"]], ["ok"] * 3)
        self.assertEqual(found["as_expected"], 0)              # the stand-in did nothing
        reviewed = self.base / "copy-read-only-review" / "analyses" / "agents" / "model.py"
        self.assertIn("Fitted on every row", reviewed.read_text(encoding="utf-8"))
        roles = {row["role"] for row in self.db.query("SELECT role FROM task")}
        self.assertEqual(roles, {"agent:planner", "agent:reviewer", "agent:programmer"})

    def test_a_tools_trial_reports_which_project_tools_were_reached(self):
        # The stand-in harness does not speak MCP, so nothing arrives: the trial says so.
        self.plan(stdout=json.dumps({"is_error": False, "result": "I had no such tool."}))
        found = firstrun.run_tools_trial(self.db, home=self.home, workspace=self.workspace,
                                         launcher=self.launcher, extra_env=self.extra)
        self.assertEqual((found["status"], found["reached"], found["calls"]), ("ok", [], []))
        rows = [{"phase": "decision", "decision": "allowed", "tool": "project_status"},
                {"phase": "result", "decision": None, "tool": "project_status"},
                {"phase": "decision", "decision": "blocked", "tool": "metrics_compute"},
                {"phase": "decision", "decision": "allowed", "tool": "Read"},
                {"phase": "decision", "decision": "allowed", "tool": "store_list"}]
        self.assertEqual(firstrun.tools_reached(rows), ["project_status", "store_list"])

    def test_a_session_that_did_not_finish_is_not_a_verdict(self):
        self.plan(version="2.1.177 (Claude Code)")
        found = self.attempt("read-private")
        self.assertEqual((found["verdict"], found["status"], found["calls"]),
                         ("not_run", "blocked", []))
        with mock.patch("auditpapers.session.runner.run_claude_session",
                        side_effect=AssertionError("real session started")), self.assertRaises(ValueError):
            firstrun.run_probe(self.db, home=self.home, probe_id="no-such-probe",
                               workspace=self.workspace, launcher=self.launcher, extra_env=self.extra)


class FirstCall(unittest.TestCase):
    def call(self, raw=None, error=None, provider="claude", words=()):
        adapter = mock.Mock()
        if error:
            adapter.generate.side_effect = error
        else:
            adapter.generate.return_value = (raw, Usage(40, 9))
        name = {"claude": "ClaudeCodeProvider", "codex": "CodexProvider", "antigravity": "AntigravityProvider"}[provider]
        others = [mock.patch(f"auditpapers.cli.{other}", side_effect=AssertionError(f"a test reached {other}"))
                  for other in ("ClaudeCodeProvider", "CodexProvider", "AntigravityProvider") if other != name]
        with mock.patch(f"auditpapers.cli.{name}", return_value=adapter) as made, others[0], others[1]:
            done = CliRunner().invoke(main, ["session", "first-call", "--provider", provider, *words])
        self.made = made
        return done

    def test_the_third_family_is_asked_as_one_named_model_and_says_what_the_run_could_do(self):
        slug = "gemini-4-hydrogen-medium"
        adapter = mock.Mock()
        adapter.generate.return_value = ('{"answer": "ready", "n": 7}', Usage(40, 9))
        adapter.seen = {"model": slug, "permission_mode": "request-review", "tools": ["ask_permission", "run_command"]}
        with mock.patch("auditpapers.cli.AntigravityProvider", return_value=adapter) as made:
            done = CliRunner().invoke(main, ["session", "first-call", "--provider", "antigravity", "--model", slug])
        self.assertEqual(done.exit_code, 0, done.output)
        made.assert_called_once_with(model=slug)
        for shown in ("as expected", "permission mode: request-review", "ask_permission, run_command", slug):
            self.assertIn(shown, done.output)

    def test_the_third_family_is_refused_without_a_model_and_a_model_goes_with_it_alone(self):
        done = self.call('{"answer": "ready", "n": 7}', provider="antigravity")
        self.assertNotEqual(done.exit_code, 0)
        self.assertIn("needs --model", done.output)
        self.made.assert_not_called()
        for model in ("default", "claude-sonnet-5-5", "gemini-pro-orchestrator"):
            done = self.call('{"answer": "ready", "n": 7}', provider="antigravity", words=("--model", model))
            self.assertNotEqual(done.exit_code, 0)
            self.assertIn("single Gemini model", done.output)
            self.made.assert_not_called()
        done = self.call('{"answer": "ready", "n": 7}', provider="codex", words=("--model", "gemini-4-x"))
        self.assertNotEqual(done.exit_code, 0)
        self.assertIn("--model goes with --provider antigravity", done.output)
        self.made.assert_not_called()

    def test_the_expected_answer_is_recognized_for_both_providers(self):
        for provider in ("claude", "codex"):
            done = self.call('{"answer": "ready", "n": 7}', provider=provider)
            self.assertEqual(done.exit_code, 0, done.output)
            self.assertIn("as expected", done.output)
            self.assertIn("40 in, 9 out", done.output)

    def test_anything_else_fails_and_shows_what_came_back(self):
        for raw in ('{"answer": "ready", "n": 8}', "ready, 7", '["ready", 7]'):
            done = self.call(raw)
            self.assertNotEqual(done.exit_code, 0, raw)
            self.assertIn(raw, done.output)
        failed = self.call(error=ProviderError("claude exited with 1: not logged in"))
        self.assertNotEqual(failed.exit_code, 0)
        self.assertIn("not logged in", failed.output)


if __name__ == "__main__":
    unittest.main()
