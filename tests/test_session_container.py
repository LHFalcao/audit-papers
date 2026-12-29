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
        # The stand-in has no network of its own: the proxy's name is this machine.
        self.container = Container(docker=(sys.executable, FAKE), service_host="127.0.0.1",
                                   proxy_alias="127.0.0.1")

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

    def fail_docker(self, *failures):
        """Make the stand-in for `docker` fail the calls that hold a word (fake_docker.py)."""
        (self.script / "docker_fail.json").write_text(json.dumps(list(failures)), encoding="utf-8")

    def service_port(self, session_id):
        settings = json.loads(
            (self.control / f"{session_id}.settings.json").read_text(encoding="utf-8"))
        address = settings["hooks"]["PreToolUse"][0]["hooks"][0]["url"]
        return int(address.split(":")[2].split("/")[0])

    def docker_calls(self):
        log = self.script / "docker.json"
        return json.loads(log.read_text(encoding="utf-8")) if log.is_file() else []

    def session_call(self):
        (call,) = [call for call in self.docker_calls() if "--interactive" in call["argv"]]
        return call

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
        with mock.patch.object(container, "_owner", return_value=None):     # as on Windows
            words = self.words()
        given = [words[i + 1] for i, word in enumerate(words) if word == "--env"]
        self.assertEqual(given, [TICKET_VARIABLE, "ENABLE_TOOL_SEARCH=false"])

    def test_a_name_or_a_folder_that_would_change_the_command_is_refused(self):
        for name in ("", "-x", "a b", "a;b"):
            with self.assertRaises(ValueError, msg=name):
                self.words(name=name)
        with self.assertRaises(ValueError):
            self.words(workspace=Path("/host/a,dst=/etc"))

    def test_the_host_s_name_is_given_where_docker_does_not_define_it(self):
        # session-G1: Docker Engine for Linux knows host.docker.internal only when told.
        self.assertIn("--add-host=host.docker.internal:host-gateway", self.words())
        self.assertFalse(any(word.startswith("--add-host") for word in container.run_arguments(
            Container(service_host="172.17.0.1"), name="n", workspace=Path("/w"),
            control=Path("/c"), pass_env=[], set_env={}, command=["claude"])))

    def test_on_a_posix_host_the_session_runs_as_the_owner_with_a_home_it_can_write(self):
        # session-G1: the image's user (10001) cannot write a working copy the owner owns.
        with mock.patch.object(container, "_owner", return_value="1000:1000"):
            words = self.words()
        self.assertEqual(words[words.index("--user") + 1], "1000:1000")
        given = [words[i + 1] for i, word in enumerate(words) if word == "--env"]
        self.assertEqual(given, [f"HOME={container.SESSION_HOME}", TICKET_VARIABLE,
                                 "ENABLE_TOOL_SEARCH=false"])
        with mock.patch.object(container, "_owner", return_value=None):
            self.assertNotIn("--user", self.words())
        with mock.patch.object(container.os, "getuid", return_value=1000, create=True), \
                mock.patch.object(container.os, "getgid", return_value=1001, create=True):
            self.assertEqual(container._owner(), "1000:1001")
        with mock.patch.object(container.os, "getuid", return_value=0, create=True), \
                mock.patch.object(container.os, "getgid", return_value=0, create=True):
            self.assertIsNone(container._owner())                   # never root inside

    def test_the_service_listens_where_the_host_s_name_leads(self):
        with mock.patch.object(container, "_bridge_address", return_value="172.17.0.1"):
            self.assertEqual(container.service_address(Container()), "172.17.0.1")
            self.assertEqual(container.service_address(Container(service_host="127.0.0.1")),
                             "127.0.0.1")
        with mock.patch.object(container, "_bridge_address", return_value=None):
            self.assertEqual(container.service_address(Container()), "127.0.0.1")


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

    def test_what_the_harness_denied_is_recorded_with_its_paths_as_the_host_sees_them(self):
        # session-M1: inside, the harness names files under /work.
        self.plan(stdout=envelope(permission_denials=[
            {"tool_name": "Read", "tool_use_id": "toolu_h1",
             "tool_input": {"file_path": "/work/src/auditpapers/models/dlinear.py"}}]))
        result = self.run_session()
        (row,) = self.db.query("SELECT * FROM tool_call WHERE session_id = ?",
                               (result.session_id,))
        self.assertEqual((row["decision"], row["rule"]), ("blocked", "harness:permission"))
        self.assertEqual(json.loads(row["paths_json"]), ["src/auditpapers/models/dlinear.py"])

    def test_the_harness_sees_its_files_by_their_names_inside_the_container(self):
        self.plan(stdout=envelope())
        result = self.run_session(prompt="the whole prompt")
        self.assertEqual(self.docker_calls()[0]["argv"][-2:], ["claude", "--version"])
        argv = self.session_call()["argv"]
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
        session = self.session_call()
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


class ClosedNetwork(WithDocker):
    def test_the_session_stands_on_a_network_with_no_way_out_but_the_proxy(self):
        self.plan(stdout=envelope())
        result = self.run_session()
        self.assertTrue(result.ok, result)
        net = "auditpapers-net-" + result.session_id
        proxy = "auditpapers-proxy-" + result.session_id
        every = [call["argv"] for call in self.docker_calls()]
        self.assertEqual(every[1], ["network", "create", "--internal", net])
        started = every[2]
        self.assertEqual((started[:2], started[-2:]),
                         (["run", "--detach"], ["node", container.PROXY_PROGRAM]))
        self.assertIn("ALLOW=api.anthropic.com:443", started)
        self.assertNotIn("--network", started)                 # the proxy starts outside
        self.assertNotIn("--mount", started)
        self.assertEqual(every[3], ["network", "connect", "--alias", "127.0.0.1", net, proxy])
        session = self.session_call()["argv"]
        self.assertEqual(session[session.index("--network") + 1], net)
        given = [session[i + 1] for i, word in enumerate(session) if word == "--env"]
        self.assertIn(f"HTTPS_PROXY=http://127.0.0.1:{container.PROXY_PORT}", given)
        self.assertEqual(every[-3:], [["logs", proxy], ["kill", proxy], ["network", "rm", net]])

    def test_on_docker_engine_the_service_is_reached_where_host_gateway_leads(self):
        # session-G1: on Docker Engine for Linux the proxy reaches the host at the bridge's
        # address, through host.docker.internal mapped to host-gateway; a service on
        # 127.0.0.1 is out of its reach. A second loopback address stands in for the bridge.
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.2", 0))
        except OSError:
            self.skipTest("this system has no second loopback address")
        self.container = Container(docker=(sys.executable, FAKE), proxy_alias="127.0.0.2")
        self.plan(stdout=envelope(), events=[
            {"tool_name": "Read", "tool_input": {"file_path": "/work/analyses/a.md"}}])
        with mock.patch.object(container, "_bridge_address", return_value="127.0.0.2"):
            result = self.run_session()
        self.assertTrue(result.ok, result)
        self.assertEqual(self.harness()["hook_codes"], [0])
        proxy = self.docker_calls()[2]["argv"]
        self.assertIn("--add-host=host.docker.internal:host-gateway", proxy)
        settings = json.loads(
            (self.control / f"{result.session_id}.settings.json").read_text(encoding="utf-8"))
        address = settings["hooks"]["PreToolUse"][0]["hooks"][0]["url"]
        port = address.split(":")[2].split("/")[0]
        self.assertTrue(address.startswith("http://127.0.0.2:"), address)
        self.assertIn(f"FORWARD={port}=host.docker.internal:{port}", proxy)

    def test_the_service_is_reached_through_the_proxy_and_its_port_is_the_one_forwarded(self):
        self.plan(stdout=envelope())
        result = self.run_session()
        settings = json.loads(
            (self.control / f"{result.session_id}.settings.json").read_text(encoding="utf-8"))
        address = settings["hooks"]["PreToolUse"][0]["hooks"][0]["url"]
        port = address.split(":")[2].split("/")[0]
        started = self.docker_calls()[2]["argv"]
        self.assertIn(f"FORWARD={port}=127.0.0.1:{port}", started)
        self.assertTrue(address.startswith("http://127.0.0.1:"))

    def test_what_the_proxy_wrote_is_kept_beside_the_session_files(self):
        self.plan(stdout=envelope())
        result = self.run_session()
        kept = (self.control / f"{result.session_id}.proxy.log").read_text(encoding="utf-8")
        self.assertIn("allow api.anthropic.com:443", kept)

    def test_an_open_network_is_asked_for_by_name_and_starts_no_proxy(self):
        self.container = Container(docker=(sys.executable, FAKE), service_host="127.0.0.1",
                                   closed=False)
        self.plan(stdout=envelope())
        self.assertTrue(self.run_session().ok)
        every = [call["argv"] for call in self.docker_calls()]
        self.assertEqual(len(every), 2)
        self.assertNotIn("--network", every[1])

    def test_an_address_the_proxy_cannot_be_given_stops_the_session_before_it_starts(self):
        self.container = Container(docker=(sys.executable, FAKE), service_host="127.0.0.1",
                                   allow=("api.anthropic.com:443,evil.example:443",))
        result = self.run_session()
        self.assertEqual(result.status, "error")
        self.assertEqual(len(self.docker_calls()), 1)          # the version only

    def test_a_proxy_log_that_could_not_be_read_says_so(self):
        """Final review R-0921: a proxy log that `docker logs` could not give was kept as an empty file, with no word that it could not be read."""
        self.fail_docker({"when": "logs", "exit": 1, "stderr": "Error: No such container: proxy"})
        self.plan(stdout=envelope())
        result = self.run_session()
        self.assertTrue(result.ok, result)
        kept = (self.control / f"{result.session_id}.proxy.log").read_text(encoding="utf-8")
        self.assertIn("the proxy's log could not be read", kept)
        self.assertIn("No such container", kept)

    def test_no_docker_run_fetches_an_image_from_a_registry(self):
        """Final review R-0920: the `docker run` of a session, its proxy, its version and the network trial had no `--pull never`, so a missing image was asked of a registry."""
        self.plan(stdout=envelope())
        self.assertTrue(self.run_session().ok)
        with mock.patch.dict(os.environ, {"FAKE_CLI_DIR": str(self.script)}):
            container.network_trial(self.container, extra_env={"FAKE_CLI_DIR": str(self.script)})
        runs = [call["argv"] for call in self.docker_calls() if call["argv"][0] == "run"]
        # The version, the session, the proxy and the trial's tries are all among them.
        for mark in ("--version", "--interactive", "--detach", container.REACH_PROGRAM):
            self.assertTrue(any(mark in words for words in runs), mark)
        for words in runs:
            self.assertIn("--pull", words, words)
            self.assertEqual(words[words.index("--pull") + 1], "never", words)

    def test_the_network_trial_tries_five_things_and_takes_everything_down(self):
        # The stand-in reaches everything, so the trial must say the network is not as designed.
        with mock.patch.dict(os.environ, {"FAKE_CLI_DIR": str(self.script)}):
            found = container.network_trial(self.container,
                                            extra_env={"FAKE_CLI_DIR": str(self.script)})
        self.assertEqual([item["expected"] for item in found["tries"]],
                         [True, True, False, False, False])
        self.assertFalse(found["as_expected"])
        every = [call["argv"] for call in self.docker_calls()]
        self.assertEqual([words[:2] for words in every[:3]],
                         [["network", "create"], ["run", "--detach"], ["network", "connect"]])
        tried = [words for words in every if container.REACH_PROGRAM in words]
        self.assertEqual(len(tried), 5)
        for words in tried:
            self.assertEqual(words[words.index("--network") + 1], every[0][-1])
            self.assertNotIn("--mount", words)
        self.assertEqual([words[0] for words in every[-3:]], ["logs", "kill", "network"])
        self.assertIn("allow api.anthropic.com:443", found["proxy_log"])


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
        self.container = Container(docker=("no-such-docker-program",))
        result = self.run_session()
        self.assertEqual(result.status, "error")
        self.assertIn("could not be started", self.task(result.task_id)["error"])

    def test_what_docker_said_when_a_step_failed_is_in_the_error(self):
        """Final review R-0027: a failed step of Docker was told as 'exit code N' only, and Docker's own sentence on standard error, which says what to do, was dropped."""
        self.fail_docker({"when": "--version", "exit": 125,
                          "stderr": "Unable to find image 'auditpapers-session:1' locally"})
        missing = self.task(self.run_session().task_id)["error"]
        self.assertIn("could not be started: exit code 125", missing)
        self.assertIn("Unable to find image", missing)
        daemon = "Cannot connect to the Docker daemon. Is the docker daemon running?"
        self.fail_docker({"when": "create", "exit": 1, "stderr": daemon})
        stopped = self.task(self.run_session(prompt="Another plan").task_id)["error"]
        self.assertIn("docker network create failed: exit code 1", stopped)
        self.assertIn(daemon, stopped)
        with mock.patch.dict(os.environ, {"FAKE_CLI_DIR": str(self.script)}), \
                self.assertRaises(container.NetworkError) as trial:
            container.network_trial(self.container, extra_env={"FAKE_CLI_DIR": str(self.script)})
        self.assertIn(daemon, str(trial.exception))

    def test_the_outer_lock_refuses_before_docker_is_asked_anything(self):
        working, self.container = self.container, Container(docker=("no-such-docker-program",))
        for _ in range(3):
            self.assertEqual(self.run_session().status, "error")
        self.container = working
        refused = self.run_session()
        self.assertEqual((refused.status, refused.outcome), ("blocked", None))
        self.assertIn("failed 3 time", self.task(refused.task_id)["error"])
        self.assertEqual(self.docker_calls(), [])


class Ended(WithDocker):
    def test_an_interrupted_session_has_its_container_ended_and_leaves_a_task_row(self):
        """Sweep S-018: an interruption left the container running and no task row for the limits to count."""
        real = container.supervisor.run

        def run(argv, **options):
            if "--interactive" in argv:
                raise KeyboardInterrupt
            return real(argv, **options)

        self.plan(stdout=envelope())
        with mock.patch.object(container.supervisor, "run", run), self.assertRaises(KeyboardInterrupt):
            self.run_session()
        kills = [call["argv"] for call in self.docker_calls()
                 if call["argv"][0] == "kill" and "proxy" not in call["argv"][-1]]
        self.assertEqual(len(kills), 1, self.docker_calls())
        self.assertTrue(kills[0][-1].startswith("auditpapers-ses"), kills)
        (row,) = self.db.query("SELECT status, error FROM task")
        self.assertEqual(row["status"], "error")
        self.assertIn("interrupted", row["error"])

    def test_a_session_over_its_time_has_its_container_ended_by_name(self):
        self.plan(stdout=envelope(), sleep="60")
        result = self.run_session(budget=Budget(wall_s=3, silence_s=60))
        self.assertEqual(result.status, "timeout")
        every = [call["argv"] for call in self.docker_calls()]
        self.assertIn(["kill", "auditpapers-" + result.session_id], every)
        self.assertEqual(every[-1], ["network", "rm", "auditpapers-net-" + result.session_id])
        self.assertEqual(self.task(result.task_id)["status"], "timeout")

    def test_a_proxy_log_that_cannot_be_kept_still_leaves_a_task_row_and_stops_the_service(self):
        """Final review R-0924: an OSError while the proxy log was written left a session that ran with no task row, and its service still listening."""
        real = Path.write_text

        def write_text(path, *arguments, **options):
            if path.name.endswith(".proxy.log"):
                raise OSError(28, "No space left on device")
            return real(path, *arguments, **options)

        for number, script, status in ((1, {"stdout": envelope()}, "ok"),
                                       (2, {"stdout": "", "stderr": "segfault", "exit": 139},
                                        "error")):
            self.plan(**script)
            with mock.patch.object(Path, "write_text", write_text):
                result = self.run_session(prompt=f"Add plan number {number}")
            row = self.task(result.task_id)
            self.assertEqual(row["status"], status)
            if status == "error":
                self.assertIn("the proxy log could not be kept: OSError", row["error"])
            with socket.socket() as probe:
                probe.settimeout(5)
                self.assertNotEqual(probe.connect_ex(("127.0.0.1",
                                                      self.service_port(result.session_id))), 0)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM task")["n"], 2)


if __name__ == "__main__":
    unittest.main()
