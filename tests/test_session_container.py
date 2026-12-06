"""One session in a container, with stand-ins for `docker` and for the harness.

The stand-in for `docker` starts the stand-in harness as a container would: only the
environment variables named for it, the working copy as its folder, the control folder
under the name it has inside. The harness then posts its hook events to the session
service, as the settings file tells it to. No container is started here.
"""

import json
import os
import socket
import sys
import unittest
from pathlib import Path
from unittest import mock

from _util import HUMAN, ROOT, temp_home

from auditpapers import audit, store
from auditpapers.db import connect
from auditpapers.session import container
from auditpapers.session.container import LOGIN_VARIABLE, Container
from auditpapers.session.files import TICKET_VARIABLE
from auditpapers.session.supervisor import Budget

FAKE = str(ROOT / "tests" / "fixtures" / "fake_docker.py")
PROGRAMMER = "agent:programmer"
PROMPT_VERSION = "7" * 64
LOGIN = "login-" + "for-the-test"
PLANTED = "ANTHROPIC_API_" + "KEY"


def envelope(**fields):
    base = {"type": "result", "subtype": "success", "is_error": False, "result": "Done.",
            "session_id": "harness-1", "usage": {"input_tokens": 120, "output_tokens": 30}}
    return json.dumps({**base, **fields})


class WithDocker(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name).resolve()
        self.home, self.workspace = base / "home", base / "copy"
        self.control, self.script = base / "control", base / "script"
        for folder in (self.home, self.workspace / "analyses", self.script):
            folder.mkdir(parents=True)
        self.db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(self.db.close)
        self.project = store.ensure_project(self.db, "alpha", HUMAN)
        patch = mock.patch.dict(os.environ, {LOGIN_VARIABLE: LOGIN, PLANTED: "planted"})
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop("AUDITPAPERS_DB_URL", None)
        self.container = Container(docker=(sys.executable, FAKE), service_host="127.0.0.1")

    def plan(self, **texts):
        for name, value in texts.items():
            suffix = "json" if name == "events" else "txt"
            text = json.dumps(value) if name == "events" else str(value)
            (self.script / f"{name}.{suffix}").write_text(text, encoding="utf-8")

    def run_session(self, prompt="Add a plan to analyses/plan.md", **changes):
        options = {"home": self.home, "project": "alpha", "role": PROGRAMMER, "prompt": prompt,
                   "prompt_sha256": PROMPT_VERSION, "workspace": self.workspace,
                   "control": self.control, "budget": Budget(wall_s=120, silence_s=120),
                   "container": self.container,
                   "extra_env": {"FAKE_CLI_DIR": str(self.script),
                                 "PYTHONPATH": str(ROOT / "src")}, **changes}
        return container.run_container_session(self.db, **options)

    def docker_calls(self):
        log = self.script / "docker.json"
        return json.loads(log.read_text(encoding="utf-8")) if log.is_file() else []

    def harness(self):
        return json.loads((self.script / "record.json").read_text(encoding="utf-8"))

    def task(self, task_id):
        return self.db.one("SELECT * FROM task WHERE id = ?", (task_id,))


class Words(unittest.TestCase):
    def words(self, **changes):
        options = {"name": "auditpapers-ses_1", "workspace": Path("/host/copy"),
                   "control": Path("/host/control"), "pass_env": [TICKET_VARIABLE],
                   "set_env": {"ENABLE_TOOL_SEARCH": "false"}, "command": ["claude", "-p", "x"],
                   **changes}
        return container.run_arguments(Container(), **options)

    def test_the_container_gets_the_working_copy_and_its_settings_and_nothing_else(self):
        words = self.words()
        mounts = [words[i + 1] for i, word in enumerate(words) if word == "--mount"]
        self.assertEqual(len(mounts), 2)
        self.assertIn("dst=/work", mounts[0])
        self.assertNotIn("readonly", mounts[0])
        self.assertTrue(mounts[1].endswith("dst=/control,readonly"))
        self.assertNotIn("--volume", words)
        self.assertNotIn("-v", words)
        self.assertNotIn("--privileged", words)
        self.assertEqual(words[words.index("--cap-drop") + 1], "ALL")
        self.assertEqual(words[words.index("--security-opt") + 1], "no-new-privileges")
        self.assertIn("--rm", words)
        for limit in ("--pids-limit", "--memory", "--cpus"):
            self.assertIn(limit, words)
        self.assertNotIn("--network", words)
        self.assertEqual(words[-4:], [container.IMAGE, "claude", "-p", "x"])

    def test_a_variable_is_passed_by_its_name_and_a_setting_by_its_value(self):
        words = self.words()
        given = [words[i + 1] for i, word in enumerate(words) if word == "--env"]
        self.assertEqual(given, [TICKET_VARIABLE, "ENABLE_TOOL_SEARCH=false"])

    def test_a_name_or_a_folder_that_would_change_the_command_is_refused(self):
        for name in ("", "-x", "a b", "a;b"):
            with self.assertRaises(ValueError, msg=name):
                self.words(name=name)
        with self.assertRaises(ValueError):
            self.words(workspace=Path("/host/a,dst=/etc"))


class Finished(WithDocker):
    def test_a_session_in_a_container_is_decided_and_recorded_by_the_host(self):
        self.plan(stdout=envelope(result="Tried two things."), events=[
            {"tool_name": "Read", "tool_input": {"file_path": "/work/analyses/a.md"}},
            {"tool_name": "Read", "tool_input": {"file_path": "/etc/passwd"}}])
        result = self.run_session()
        self.assertTrue(result.ok, result)
        self.assertEqual((result.answer, result.tool_calls, result.blocked_calls),
                         ("Tried two things.", 2, 1))
        self.assertEqual(self.harness()["hook_codes"], [0, 2])
        rows = self.db.query("SELECT * FROM tool_call WHERE session_id = ? ORDER BY id",
                             (result.session_id,))
        self.assertEqual([(row["phase"], row["decision"] or row["outcome"]) for row in rows],
                         [("decision", "allowed"), ("result", "ok"), ("decision", "blocked")])
        self.assertEqual(json.loads(rows[0]["paths_json"]), ["analyses/a.md"])
        self.assertEqual(rows[2]["rule"], "deny:outside-workspace")
        row = self.task(result.task_id)
        self.assertEqual((row["status"], row["provider"], row["tokens_in"]),
                         ("ok", "claude-code", 120))
        self.assertEqual(json.loads(row["output_json"])["container_image"], container.IMAGE)
        self.assertEqual(audit.verify(self.db), (True, None))

    def test_the_harness_sees_its_files_by_their_names_inside_the_container(self):
        self.plan(stdout=envelope())
        result = self.run_session(prompt="the whole prompt")
        version, session = self.docker_calls()
        self.assertEqual(version["argv"][-2:], ["claude", "--version"])
        argv = session["argv"]
        claude = argv[argv.index(container.IMAGE) + 1:]
        self.assertEqual(claude[claude.index("--settings") + 1],
                         f"/control/{result.session_id}.settings.json")
        self.assertEqual(claude[claude.index("--mcp-config") + 1],
                         f"/control/{result.session_id}.mcp.json")
        self.assertEqual(argv[argv.index("--name") + 1], "auditpapers-" + result.session_id)
        self.assertEqual(self.harness()["stdin"], "the whole prompt")
        self.assertEqual(Path(self.harness()["cwd"]).resolve(), self.workspace)
        self.assertEqual(sorted(p.name for p in self.workspace.iterdir()), ["analyses"])

    def test_the_ticket_and_the_login_are_in_no_command_line_and_in_no_file(self):
        self.plan(stdout=envelope())
        self.run_session()
        session = self.docker_calls()[1]
        self.assertIn(TICKET_VARIABLE, session["env_names"])
        self.assertIn(LOGIN_VARIABLE, session["env_names"])
        self.assertNotIn(LOGIN, json.dumps(session["argv"]))
        for path in self.control.iterdir():
            text = path.read_text(encoding="utf-8")
            self.assertNotIn(LOGIN, text)
            self.assertNotRegex(text, r"Bearer [A-Za-z0-9_-]{20,}")
        inside = set(self.harness()["env_names"])
        self.assertLessEqual({TICKET_VARIABLE, LOGIN_VARIABLE, "ENABLE_TOOL_SEARCH"}, inside)
        self.assertNotIn(PLANTED, inside)
        self.assertNotIn(PLANTED, session["env_names"])

    def test_the_service_is_gone_when_the_session_is_over(self):
        self.plan(stdout=envelope())
        result = self.run_session()
        settings = json.loads(
            (self.control / f"{result.session_id}.settings.json").read_text(encoding="utf-8"))
        address = settings["hooks"]["PreToolUse"][0]["hooks"][0]["url"]
        port = int(address.split(":")[2].split("/")[0])
        with socket.socket() as probe:
            probe.settimeout(5)
            self.assertNotEqual(probe.connect_ex(("127.0.0.1", port)), 0)


class NotStarted(WithDocker):
    def test_without_a_login_nothing_is_started(self):
        with mock.patch.dict(os.environ):
            del os.environ[LOGIN_VARIABLE]
            result = self.run_session()
        row = self.task(result.task_id)
        self.assertEqual((result.status, row["attempts"]), ("blocked", 0))
        self.assertIn(LOGIN_VARIABLE, row["error"])
        self.assertEqual(self.docker_calls(), [])

    def test_an_image_with_an_old_harness_is_refused(self):
        self.plan(version="2.1.100 (Claude Code)")
        result = self.run_session()
        self.assertEqual(result.status, "blocked")
        self.assertIn("older", self.task(result.task_id)["error"])
        self.assertEqual(len(self.docker_calls()), 1)          # the version, and no session

    def test_a_docker_program_that_is_not_there_is_an_error_with_its_reason(self):
        self.container = Container(docker=("no-such-docker-program",), service_host="127.0.0.1")
        result = self.run_session()
        self.assertEqual(result.status, "error")
        self.assertIn("could not be started", self.task(result.task_id)["error"])


class Ended(WithDocker):
    def test_a_session_over_its_time_has_its_container_ended_by_name(self):
        self.plan(stdout=envelope(), sleep="60")
        result = self.run_session(budget=Budget(wall_s=3, silence_s=60))
        self.assertEqual(result.status, "timeout")
        last = self.docker_calls()[-1]["argv"]
        self.assertEqual(last, ["kill", "auditpapers-" + result.session_id])
        self.assertEqual(self.task(result.task_id)["status"], "timeout")


if __name__ == "__main__":
    unittest.main()
