"""The MCP server on standard input and output, with scripted requests.

No real client is involved: requests are written as the specification shows them, for
both eras of the protocol, in process and once through a real pipe to the command.
"""

import io
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from _util import HUMAN, ROOT, temp_home, world
from click.testing import CliRunner

from auditpapers import answers, store
from auditpapers.cli import main
from auditpapers.db import connect
from auditpapers.tools import Registry, Session, Tool, mcp_stdio
from auditpapers.tools.experiment import register
from auditpapers.tools.mcp_stdio import LEGACY_VERSIONS, MODERN_VERSIONS, Server

MODERN = MODERN_VERSIONS[0]
VERSION_KEY = "io.modelcontextprotocol/protocolVersion"
PROGRAMMER, REVIEWER = "agent:programmer", "agent:reviewer"


def modern(method, request_id=1, version=MODERN, **params):
    meta = {VERSION_KEY: version,
            "io.modelcontextprotocol/clientInfo": {"name": "test-client", "version": "0"},
            "io.modelcontextprotocol/clientCapabilities": {}}
    return {"jsonrpc": "2.0", "id": request_id, "method": method,
            "params": {**params, "_meta": meta}}


def legacy(method, request_id=1, **params):
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params:
        message["params"] = params
    return message


def initialize(version=LEGACY_VERSIONS[0], request_id=0):
    return legacy("initialize", request_id, protocolVersion=version, capabilities={},
                  clientInfo={"name": "test-client", "version": "0"})


class WithServer(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, self.beta = world()
        self.home = Path(".")

    def server(self, role=PROGRAMMER, registry=None, session_id="ses_mcp"):
        session = Session(db=self.db, home=self.home, project_id=self.alpha, role=role,
                          session_id=session_id, run_ref="run_test")
        return Server(registry or register(), session)

    def rows(self):
        return self.db.query("SELECT * FROM tool_call ORDER BY id")


class ModernEra(WithServer):
    def test_discover_describes_the_server_without_any_handshake(self):
        result = self.server().handle(modern("server/discover", "discover-1"))["result"]
        self.assertEqual(result["resultType"], "complete")
        self.assertIn(MODERN, result["supportedVersions"])
        self.assertEqual(result["capabilities"], {"tools": {}})
        info = result["_meta"]["io.modelcontextprotocol/serverInfo"]
        self.assertEqual(info["name"], "auditpapers")
        self.assertIn("project_status", result["instructions"])

    def test_tools_are_listed_for_the_role_of_the_session_in_a_fixed_order(self):
        result = self.server().handle(modern("tools/list"))["result"]
        names = [tool["name"] for tool in result["tools"]]
        self.assertEqual(names, sorted(names))
        self.assertIn("metrics_compute", names)
        self.assertEqual(result["resultType"], "complete")
        for tool in result["tools"]:
            self.assertEqual(set(tool), {"name", "description", "inputSchema"})
            self.assertEqual(tool["inputSchema"]["type"], "object")
        reviewer = self.server(REVIEWER).handle(modern("tools/list"))["result"]["tools"]
        self.assertEqual([tool["name"] for tool in reviewer],
                         ["project_status", "store_get", "store_list"])

    def test_a_call_returns_the_answer_as_text_and_as_structured_content(self):
        reply = self.server().handle(modern("tools/call", 7, name="project_status", arguments={}))
        result = reply["result"]
        self.assertEqual((reply["id"], result["isError"], result["resultType"]),
                         (7, False, "complete"))
        answer = result["structuredContent"]
        self.assertTrue(answers.is_answer(answer))
        self.assertEqual(json.loads(result["content"][0]["text"]), answer)
        self.assertEqual(result["content"][0]["type"], "text")
        decision, outcome = self.rows()
        self.assertEqual((decision["tool"], decision["decision"], outcome["outcome"]),
                         ("project_status", "allowed", "ok"))
        self.assertTrue(decision["call_ref"].startswith("mcp:"))

    def test_a_version_the_server_does_not_speak_is_answered_with_the_ones_it_does(self):
        for method in ("server/discover", "tools/list", "tools/call"):
            error = self.server().handle(modern(method, version="2031-01-01"))["error"]
            self.assertEqual(error["code"], -32022)
            self.assertEqual(error["data"]["requested"], "2031-01-01")
            self.assertIn(MODERN, error["data"]["supported"])
        self.assertEqual(self.rows(), [])

    def test_a_request_that_names_no_version_and_follows_no_handshake_is_refused(self):
        server = self.server()
        for method in ("tools/list", "tools/call", "server/discover"):
            error = server.handle(legacy(method))["error"]
            self.assertIn(error["code"], (-32600, -32601))
        message = server.handle(legacy("tools/list"))["error"]["message"]
        self.assertIn(MODERN, message)
        self.assertIn("initialize", message)
        self.assertEqual(server.handle(legacy("ping"))["result"], {})


class LegacyEra(WithServer):
    def test_initialize_agrees_on_a_version_and_announces_the_tools(self):
        server = self.server()
        result = server.handle(initialize("2025-11-25"))["result"]
        self.assertEqual(result["protocolVersion"], "2025-11-25")
        self.assertEqual(result["capabilities"], {"tools": {}})
        self.assertEqual(result["serverInfo"]["name"], "auditpapers")
        self.assertNotIn("resultType", result)
        self.assertIsNone(server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        older = self.server().handle(initialize("2024-11-05"))["result"]
        self.assertEqual(older["protocolVersion"], "2024-11-05")
        unknown = self.server().handle(initialize("1999-01-01"))["result"]
        self.assertEqual(unknown["protocolVersion"], LEGACY_VERSIONS[0])

    def test_after_the_handshake_requests_need_no_version_and_results_have_the_old_shape(self):
        server = self.server()
        server.handle(initialize())
        listed = server.handle(legacy("tools/list", 2))["result"]
        self.assertNotIn("resultType", listed)
        self.assertGreater(len(listed["tools"]), 3)
        called = server.handle(legacy("tools/call", 3, name="project_status"))["result"]
        self.assertNotIn("resultType", called)
        self.assertFalse(called["isError"])
        self.assertTrue(answers.is_answer(called["structuredContent"]))
        self.assertEqual(server.handle(legacy("ping", 4))["result"], {})
        self.assertEqual(server.handle(legacy("server/discover", 5))["error"]["code"], -32601)

    def test_a_version_older_than_structured_content_gets_text_only(self):
        server = self.server()
        server.handle(initialize("2024-11-05"))
        called = server.handle(legacy("tools/call", 3, name="project_status"))["result"]
        self.assertNotIn("structuredContent", called)
        self.assertTrue(answers.is_answer(json.loads(called["content"][0]["text"])))

    def test_a_modern_request_is_still_served_as_modern_after_a_handshake(self):
        server = self.server()
        server.handle(initialize())
        self.assertEqual(server.handle(modern("tools/list"))["result"]["resultType"], "complete")


class Calls(WithServer):
    def test_an_unknown_tool_is_a_protocol_error_and_a_refusal_is_a_result(self):
        server = self.server(REVIEWER)
        unknown = server.handle(modern("tools/call", name="drop_tables", arguments={}))
        self.assertEqual(unknown["error"]["code"], -32602)
        self.assertIn("drop_tables", unknown["error"]["message"])
        refused = server.handle(modern("tools/call", 2, name="metrics_compute",
                                       arguments={"run_id": "run_x"}))["result"]
        self.assertTrue(refused["isError"])
        self.assertEqual(refused["structuredContent"]["status"], "refused")
        self.assertIn("stop", refused["structuredContent"]["refusal"])
        (row,) = self.rows()
        self.assertEqual((row["decision"], row["rule"]), ("blocked", "tool-role:metrics_compute"))

    def test_a_malformed_call_is_a_protocol_error_and_runs_nothing(self):
        server = self.server()
        for params in ({"arguments": {}}, {"name": ""}, {"name": 5},
                       {"name": "project_status", "arguments": ["a"]},
                       {"name": "project_status", "arguments": "text"}):
            error = server.handle(modern("tools/call", **params))["error"]
            self.assertEqual(error["code"], -32602, params)
        self.assertEqual(self.rows(), [])

    def test_the_same_request_id_in_a_restarted_process_is_a_different_call(self):
        for _ in range(2):                              # a client restarts the server: ids restart
            reply = self.server().handle(modern("tools/call", 1, name="project_status"))
            self.assertFalse(reply["result"]["isError"])
        refs = {row["call_ref"] for row in self.rows()}
        self.assertEqual((len(self.rows()), len(refs)), (4, 2))

    def test_a_number_and_a_text_with_the_same_digits_are_two_request_ids(self):
        """Final review R-1032: the ids 1 and "1" made one call reference, so the second call was not run."""
        server = self.server()
        for request_id in (1, "1"):
            reply = server.handle(modern("tools/call", request_id, name="project_status"))
            self.assertFalse(reply["result"]["isError"], request_id)
        self.assertEqual(len({row["call_ref"] for row in self.rows()}), 2)

    def test_a_fault_inside_the_server_is_an_error_without_details_and_it_keeps_serving(self):
        def explode(session, name, arguments, call_ref):
            raise RuntimeError("database password is hunter2-hunter2")

        server = self.server()
        real, server.registry.call = server.registry.call, explode
        stderr, sys.stderr = sys.stderr, io.StringIO()
        try:
            error = server.handle(modern("tools/call", name="project_status"))["error"]
        finally:
            sys.stderr = stderr
            server.registry.call = real
        self.assertEqual(error["code"], -32603)
        self.assertNotIn("hunter2", json.dumps(error))
        self.assertIn("result", server.handle(modern("tools/list")))


class Wire(WithServer):
    def test_what_is_not_a_request_is_answered_or_ignored_as_json_rpc_says(self):
        server = self.server()
        self.assertEqual(json.loads(server.handle_line(b"{not json"))["error"]["code"], -32700)
        self.assertEqual(json.loads(server.handle_line(b"\xff\xfe"))["error"]["code"], -32700)
        self.assertEqual(json.loads(server.handle_line("[1, 2]"))["error"]["code"], -32600)
        self.assertEqual(json.loads(server.handle_line('{"id": 1}'))["error"]["code"], -32600)
        self.assertEqual(server.handle(modern("resources/list"))["error"]["code"], -32601)
        for silent in ("", "   \n", '{"jsonrpc": "2.0", "method": "notifications/cancelled"}',
                       '{"jsonrpc": "2.0", "method": "tools/list"}',
                       '{"jsonrpc": "2.0", "id": 1, "result": {}}'):
            self.assertIsNone(server.handle_line(silent), silent)

    def test_a_line_nested_too_deep_to_parse_is_a_parse_error_and_the_server_keeps_serving(self):
        """Final review R-0120: a line the JSON parser gave up on for its depth ended the tool server."""
        server = self.server()
        # The parser's refusal is stood in for: the depth it gives up at differs between Python versions.
        with mock.patch.object(mcp_stdio.json, "loads", side_effect=RecursionError("too deep")):
            reply = server.handle_line("[" * 8)
        self.assertEqual((json.loads(reply)["error"]["code"], json.loads(reply)["id"]), (-32700, None))
        self.assertIn("result", json.loads(server.handle_line(json.dumps(modern("tools/list")))))

    def test_every_message_is_one_line_of_plain_ascii(self):
        registry = Registry()
        registry.add(Tool("echo", "Says something with line breaks.",
                          {"type": "object", "additionalProperties": False},
                          frozenset({PROGRAMMER}),
                          lambda session, arguments: answers.ok(
                              "Caf\u00e9 \u2028 ok",
                              data={"text": "line one\nline two\r\n\u2029"})))
        line = self.server(registry=registry).handle_line(
            json.dumps(modern("tools/call", name="echo", arguments={})))
        self.assertNotIn("\n", line)
        self.assertNotIn("\r", line)
        self.assertTrue(line.isascii())
        answer = json.loads(line)["result"]["structuredContent"]
        self.assertEqual(answer["data"]["text"], "line one\nline two\r\n\u2029")

    def test_the_stream_is_served_until_it_closes(self):
        requests = [modern("server/discover", "a"), {"jsonrpc": "2.0", "method": "notifications/x"},
                    modern("tools/list", "b"), modern("tools/call", "c", name="project_status")]
        stdin = io.BytesIO(b"\n".join(json.dumps(r).encode() for r in requests) + b"\n\n")
        stdout = io.BytesIO()
        self.server().serve(stdin, stdout)
        lines = stdout.getvalue().decode("ascii").splitlines()
        self.assertEqual([json.loads(line)["id"] for line in lines], ["a", "b", "c"])


class Command(unittest.TestCase):
    """The command an agent harness starts, through a real pipe."""

    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.project = store.ensure_project(db, "alpha", HUMAN)
        db.close()
        self.env = {**os.environ, "AUDITPAPERS_HOME": str(self.home),
                    "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8"}
        self.env.pop("AUDITPAPERS_DB_URL", None)

    def serve(self, requests, *arguments):
        argv = [sys.executable, "-m", "auditpapers.cli", "mcp", "serve", *arguments]
        payload = "".join(json.dumps(request) + "\n" for request in requests)
        return subprocess.run(argv, input=payload.encode("utf-8"), capture_output=True,
                              env=self.env, cwd=str(ROOT), timeout=120, check=False)

    def test_standard_output_carries_protocol_messages_and_nothing_else(self):
        done = self.serve(
            [modern("server/discover", 1), initialize(request_id=2), legacy("tools/list", 3),
             modern("tools/call", 4, name="project_status", arguments={})],
            "--project", "alpha", "--role", PROGRAMMER, "--session", "ses_cli")
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace"))
        self.assertNotIn(b"\r", done.stdout)
        replies = [json.loads(line) for line in done.stdout.decode("ascii").splitlines()]
        self.assertEqual([reply["id"] for reply in replies], [1, 2, 3, 4])
        self.assertTrue(all("result" in reply for reply in replies))
        answer = replies[3]["result"]["structuredContent"]
        self.assertEqual(answer["ids"]["project"], [self.project])
        db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        rows = db.query("SELECT session_id, role, phase FROM tool_call ORDER BY id")
        db.close()
        self.assertEqual([(row["session_id"], row["role"], row["phase"]) for row in rows],
                         [("ses_cli", PROGRAMMER, "decision"), ("ses_cli", PROGRAMMER, "result")])

    def test_a_session_that_cannot_be_bound_does_not_start(self):
        for arguments in (("--project", "missing", "--role", PROGRAMMER, "--session", "s"),
                          ("--project", "alpha", "--role", "human:owner", "--session", "s"),
                          ("--project", "alpha", "--role", PROGRAMMER, "--session", "a b;c"),
                          ("--project", "alpha", "--role", PROGRAMMER)):
            done = self.serve([modern("tools/list")], *arguments)
            self.assertNotEqual(done.returncode, 0, arguments)
            self.assertEqual(done.stdout, b"", arguments)

    def test_the_tools_of_a_role_can_be_listed_by_the_owner(self):
        runner = CliRunner()
        listed = runner.invoke(main, ["mcp", "tools", "--role", REVIEWER])
        self.assertEqual(listed.exit_code, 0, listed.output)
        self.assertEqual([line.split()[0] for line in listed.output.splitlines()],
                         ["project_status", "store_get", "store_list"])
        nobody = runner.invoke(main, ["mcp", "tools", "--role", "agent:nobody"])
        self.assertIn("no tool", nobody.output)
        self.assertNotEqual(runner.invoke(main, ["mcp", "tools", "--role", "owner"]).exit_code, 0)


if __name__ == "__main__":
    unittest.main()
