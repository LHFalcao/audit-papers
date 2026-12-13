"""The two CLI adapters, exercised against a scripted stand-in executable.

No real CLI is called here. What is tested is the translation: which command line is
built, what goes in on standard input, and how the answer is read back. The shape of
the vendors' output is taken from their documentation (see cli_adapters.py); the
first run against the real programs is a separate, recorded step.
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from _util import ROOT, world

from auditpapers.providers import cli_adapters
from auditpapers.providers.base import (
    ProviderError,
    ProviderTimeout,
    QuotaExceeded,
    RunContext,
)
from auditpapers.providers.cli_adapters import (
    ClaudeCodeProvider,
    CodexProvider,
    Launcher,
    claude_input_tokens,
    drop_nulls,
    resolve_launcher,
    strict_schema,
)
from auditpapers.providers.router import generate_structured

FAKE = str(ROOT / "tests" / "fixtures" / "fake_cli.py")
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}},
          "required": ["answer"], "additionalProperties": False}
PROMPT = 'Say "yes" & nothing else | 100% sure <now>'   # every character a shell would misread


class Scripted(unittest.TestCase):
    """A directory the stand-in reads its script from and writes its record to."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory(prefix="auditpapers-fake-cli-")
        self.addCleanup(self._dir.cleanup)
        self.home = Path(self._dir.name)
        patch = mock.patch.dict(os.environ, {"FAKE_CLI_DIR": str(self.home)})
        patch.start()
        self.addCleanup(patch.stop)
        self.launcher = Launcher((sys.executable, FAKE))

    def script(self, **files):
        for name, text in files.items():
            (self.home / f"{name}.txt").write_text(str(text), encoding="utf-8")

    def record(self):
        return json.loads((self.home / "record.json").read_text(encoding="utf-8"))


def envelope(**fields):
    base = {"type": "result", "subtype": "success", "is_error": False, "result": "",
            "session_id": "s", "usage": {"input_tokens": 11, "output_tokens": 7}}
    return json.dumps({**base, **fields})


class ClaudeCode(Scripted):
    def provider(self, **kwargs):
        return ClaudeCodeProvider(launcher=kwargs.pop("launcher", self.launcher), **kwargs)

    def test_structured_output_is_returned_with_the_usage(self):
        self.script(stdout=envelope(structured_output={"answer": "yes"}))
        raw, usage = self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertEqual(json.loads(raw), {"answer": "yes"})
        self.assertEqual((usage.tokens_in, usage.tokens_out, usage.usd), (11, 7, 0.0))
        self.assertEqual(claude_input_tokens({"input_tokens": 2, "cache_read_input_tokens": 500,
                                              "cache_creation_input_tokens": 40,
                                              "output_tokens": 9}), 542)
        self.assertEqual(claude_input_tokens({}), 0)

    def test_the_prompt_goes_in_on_standard_input_and_never_on_the_command_line(self):
        self.script(stdout=envelope(structured_output={"answer": "yes"}))
        self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        seen = self.record()
        self.assertEqual(seen["stdin"], PROMPT)
        self.assertFalse(any(PROMPT in word for word in seen["argv"]))

    def test_the_session_is_non_interactive_has_no_tools_and_keeps_no_history(self):
        self.script(stdout=envelope(structured_output={"answer": "yes"}))
        self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        argv = self.record()["argv"]
        self.assertEqual(argv[0], "-p")
        for flags in (["--output-format", "json"], ["--permission-mode", "dontAsk"],
                      ["--tools", ""]):
            at = argv.index(flags[0])
            self.assertEqual(argv[at:at + 2], flags)
        for flag in ("--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"):
            self.assertIn(flag, argv)
        for never in ("--bare", "--dangerously-skip-permissions"):
            self.assertNotIn(never, argv)
        self.assertEqual(json.loads(argv[argv.index("--json-schema") + 1]), SCHEMA)

    def test_the_only_tool_allowed_is_the_one_that_carries_the_structured_answer(self):
        # Seen at the first real call: `--disallowedTools "*"` also denied StructuredOutput,
        # the tool through which --json-schema returns the answer, and the run had none.
        self.script(stdout=envelope(structured_output={"answer": "yes"}))
        self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        argv = self.record()["argv"]
        self.assertEqual(argv.count("--allowedTools"), 1)
        self.assertEqual(argv[argv.index("--allowedTools") + 1], "StructuredOutput")
        self.assertNotIn("--disallowedTools", argv)

    def test_without_the_native_schema_every_tool_is_denied(self):
        self.script(stdout=envelope(result=json.dumps({"answer": "yes"})))
        self.provider(native_schema=False).generate(PROMPT, SCHEMA, timeout_s=30)
        argv = self.record()["argv"]
        self.assertNotIn("--json-schema", argv)
        self.assertNotIn("--allowedTools", argv)
        self.assertEqual(argv[argv.index("--disallowedTools") + 1], "*")

    def test_it_runs_in_an_empty_directory_that_is_removed_afterwards(self):
        self.script(stdout=envelope(structured_output={"answer": "yes"}))
        self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        seen = self.record()
        self.assertEqual(seen["cwd_listing"], [])
        self.assertFalse(Path(seen["cwd"]).exists())
        self.assertNotEqual(Path(seen["cwd"]).resolve(), ROOT)

    def test_the_model_is_named_only_when_it_is_not_the_default(self):
        self.script(stdout=envelope(structured_output={"answer": "yes"}))
        self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertNotIn("--model", self.record()["argv"])
        self.provider(model="sonnet").generate(PROMPT, SCHEMA, timeout_s=30)
        argv = self.record()["argv"]
        self.assertEqual(argv[argv.index("--model") + 1], "sonnet")

    def test_without_structured_output_the_text_result_is_handed_to_the_router(self):
        self.script(stdout=envelope(result="I would rather not."))
        raw, _ = self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertEqual(raw, "I would rather not.")

    def test_through_a_batch_file_the_schema_travels_in_the_prompt(self):
        batch = Launcher((sys.executable, FAKE), batch=True)
        self.script(stdout=envelope(result='{"answer": "yes"}'))
        raw, _ = self.provider(launcher=batch).generate("plain prompt", SCHEMA, timeout_s=30)
        seen = self.record()
        self.assertNotIn("--json-schema", seen["argv"])
        self.assertIn(json.dumps(SCHEMA), seen["stdin"])
        self.assertTrue(seen["stdin"].startswith("plain prompt"))
        self.assertEqual(json.loads(raw), {"answer": "yes"})

    def test_a_run_reported_as_an_error_is_an_error(self):
        self.script(stdout=envelope(is_error=True, subtype="error_during_execution",
                                    result="Invalid API key"))
        with self.assertRaises(ProviderError) as caught:
            self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertNotIsInstance(caught.exception, QuotaExceeded)
        self.assertIn("Invalid API key", str(caught.exception))

    def test_a_usage_limit_is_a_quota_error_whichever_way_it_is_reported(self):
        self.script(stdout=envelope(is_error=True, result="Claude usage limit reached"))
        with self.assertRaises(QuotaExceeded):
            self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.script(stdout="", stderr="Error: rate limit exceeded", exit=1)
        with self.assertRaises(QuotaExceeded):
            self.provider().generate(PROMPT, SCHEMA, timeout_s=30)

    def test_a_failed_process_or_an_unreadable_answer_is_an_error(self):
        self.script(stdout="", stderr="boom", exit=2)
        with self.assertRaises(ProviderError) as caught:
            self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertIn("boom", str(caught.exception))
        self.script(stdout="not json at all", stderr="", exit=0)
        with self.assertRaises(ProviderError):
            self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.script(stdout="[1, 2]")
        with self.assertRaises(ProviderError):
            self.provider().generate(PROMPT, SCHEMA, timeout_s=30)

    def test_a_failure_printed_as_the_result_of_the_envelope_is_the_error_message(self):
        # Seen at the first real call: exit code 1, and the reason at the far end of a long
        # envelope on standard output.
        long = {"duration_api_ms": 0, "stop_reason": "stop_sequence", "session_id": "s" * 36,
                "total_cost_usd": 0, "usage": {"input_tokens": 0, "output_tokens": 0},
                "modelUsage": {"filler": "x" * 600}, "is_error": True, "subtype": "success",
                "result": "Not logged in. Please run /login"}
        self.script(stdout=json.dumps(long), stderr="", exit=1)
        with self.assertRaises(ProviderError) as caught:
            self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertNotIsInstance(caught.exception, QuotaExceeded)
        self.assertIn("Not logged in", str(caught.exception))
        self.assertIn("exited with 1", str(caught.exception))

    def test_a_silent_process_is_stopped_at_the_time_limit(self):
        self.script(stdout=envelope(structured_output={"answer": "late"}), sleep=20)
        with self.assertRaises(ProviderTimeout):
            self.provider().generate(PROMPT, SCHEMA, timeout_s=1)

    def test_the_router_accepts_the_answer_and_records_the_call(self):
        db, project, _ = world()
        spec = {"title": "DLinear on ETTh1", "protocol_sha256": "a" * 64, "hypothesis": "h",
                "steps": ["train"], "expected_outputs": ["predictions.parquet"],
                "estimated_cost_usd": 0.0}
        self.script(stdout=envelope(structured_output=spec))
        ctx = RunContext(db=db, run_id="run_test", project_id=project, agent="agent:planner")
        out = generate_structured(ctx, [self.provider()], "plan it", "experiment_spec")
        self.assertEqual((out.provider, out.attempts, out.data["title"]),
                         ("claude-code", 1, "DLinear on ETTh1"))
        entry = db.one("SELECT * FROM cost_entry")
        self.assertEqual((entry["billing"], entry["usd"], entry["tokens_in"]),
                         ("subscription", 0.0, 11))


def events(*lines):
    return "\n".join(json.dumps(line) for line in lines) + "\n"


DONE = {"type": "turn.completed", "usage": {"input_tokens": 200, "cached_input_tokens": 150,
                                             "output_tokens": 9, "reasoning_output_tokens": 0}}


def message(text):
    return {"type": "item.completed", "item": {"id": "item_1", "type": "agent_message",
                                               "text": text}}


class Codex(Scripted):
    def provider(self, **kwargs):
        return CodexProvider(launcher=kwargs.pop("launcher", self.launcher), **kwargs)

    def test_the_final_message_is_read_from_the_file_and_the_usage_from_the_events(self):
        self.script(stdout=events({"type": "thread.started", "thread_id": "t"},
                                  {"type": "turn.started"}, message('{"answer": "draft"}'), DONE),
                    answer='{"answer": "yes"}')
        raw, usage = self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertEqual(json.loads(raw), {"answer": "yes"})
        self.assertEqual((usage.tokens_in, usage.tokens_out, usage.usd), (200, 9, 0.0))

    def test_the_prompt_is_standard_input_and_the_schema_is_a_file(self):
        self.script(stdout=events(message("{}"), DONE), answer='{"answer": "yes"}')
        self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        seen = self.record()
        self.assertEqual(seen["argv"][:2], ["exec", "-"])
        self.assertEqual(seen["stdin"], PROMPT)
        self.assertEqual(json.loads(seen["schema_file"]), SCHEMA)
        self.assertFalse(any(PROMPT in word or '"answer"' in word for word in seen["argv"]))

    def test_the_run_is_read_only_ephemeral_and_ignores_the_user_configuration(self):
        self.script(stdout=events(message("{}"), DONE), answer="{}")
        self.provider(model="some-model").generate(PROMPT, SCHEMA, timeout_s=30)
        argv = self.record()["argv"]
        at = argv.index("--sandbox")
        self.assertEqual(argv[at:at + 2], ["--sandbox", "read-only"])
        for flag in ("--skip-git-repo-check", "--ephemeral", "--ignore-user-config", "--json"):
            self.assertIn(flag, argv)
        for never in ("--trust", "--yolo", "--approve-for-me", "danger-full-access",
                      "workspace-write"):
            self.assertNotIn(never, argv)
        self.assertEqual(argv[argv.index("--model") + 1], "some-model")

    def test_it_runs_in_an_empty_directory_and_leaves_nothing_behind(self):
        self.script(stdout=events(message("{}"), DONE), answer="{}")
        self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        seen = self.record()
        self.assertEqual(seen["cwd_listing"], [])
        self.assertFalse(Path(seen["cwd"]).exists())
        argv = seen["argv"]
        for flag in ("--output-schema", "--output-last-message"):
            self.assertFalse(Path(argv[argv.index(flag) + 1]).exists())

    def test_without_the_file_the_last_agent_message_is_the_answer(self):
        self.script(stdout=events(message("first"), message('{"answer": "yes"}'), DONE))
        raw, _ = self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertEqual(json.loads(raw), {"answer": "yes"})

    def test_without_a_native_schema_the_schema_travels_in_the_prompt(self):
        self.script(stdout=events(message("{}"), DONE), answer='{"answer": "yes"}')
        self.provider(native_schema=False).generate("plain prompt", SCHEMA, timeout_s=30)
        seen = self.record()
        self.assertNotIn("--output-schema", seen["argv"])
        self.assertIn(json.dumps(SCHEMA), seen["stdin"])

    def test_a_failed_turn_is_an_error_and_a_usage_limit_is_a_quota_error(self):
        self.script(stdout=events({"type": "turn.failed", "error": {"message": "model refused"}}))
        with self.assertRaises(ProviderError) as caught:
            self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertNotIsInstance(caught.exception, QuotaExceeded)
        self.assertIn("model refused", str(caught.exception))
        self.script(stdout=events({"type": "error", "message": "You've hit your usage limit."}))
        with self.assertRaises(QuotaExceeded):
            self.provider().generate(PROMPT, SCHEMA, timeout_s=30)

    def test_a_run_that_says_nothing_is_an_error(self):
        self.script(stdout=events({"type": "turn.started"}, DONE) + "stray text\n")
        with self.assertRaises(ProviderError):
            self.provider().generate(PROMPT, SCHEMA, timeout_s=30)


class Launchers(unittest.TestCase):
    """Finding the program behind the batch file npm installs on Windows."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory(prefix="auditpapers-npm-")
        self.addCleanup(self._dir.cleanup)
        self.npm = Path(self._dir.name)
        self.shim = self.npm / "tool.cmd"
        self.shim.write_text("@echo off\n", encoding="utf-8")
        self.package = self.npm / "node_modules" / "@vendor" / "tool"

    def install(self, bin_entry, target=None):
        self.package.mkdir(parents=True)
        (self.package / "package.json").write_text(json.dumps({"bin": bin_entry}), encoding="utf-8")
        if target:
            path = self.package / target
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")

    def resolve(self, which=None):
        found = {"tool": str(self.shim), **(which or {})}
        with mock.patch.object(cli_adapters.shutil, "which", side_effect=found.get):
            return resolve_launcher("tool", "@vendor/tool")

    def test_a_script_entry_is_started_with_node_and_not_through_the_batch_file(self):
        self.install({"tool": "bin/tool.js"}, "bin/tool.js")
        node = self.npm / "node.exe"
        node.write_text("", encoding="utf-8")
        launcher = self.resolve()
        self.assertEqual(launcher.argv, (str(node), str((self.package / "bin/tool.js").resolve())))
        self.assertFalse(launcher.batch)

    def test_node_is_taken_from_the_path_when_it_is_not_beside_the_batch_file(self):
        self.install("cli.mjs", "cli.mjs")
        launcher = self.resolve({"node": "/somewhere/node"})
        self.assertEqual(launcher.argv[0], "/somewhere/node")
        self.assertFalse(launcher.batch)

    def test_a_native_program_entry_is_started_directly(self):
        self.install({"tool": "bin/tool.exe"}, "bin/tool.exe")
        launcher = self.resolve()
        self.assertEqual(launcher.argv, (str((self.package / "bin/tool.exe").resolve()),))
        self.assertFalse(launcher.batch)

    def test_what_cannot_be_resolved_stays_a_batch_file_and_says_so(self):
        self.assertTrue(self.resolve().batch)                      # no package beside it
        self.install({"tool": "bin/tool.js"})                      # entry names a missing file
        self.assertTrue(self.resolve().batch)

    def test_an_entry_that_points_outside_the_package_is_not_followed(self):
        outside = self.npm / "evil.js"
        outside.write_text("", encoding="utf-8")
        self.install({"tool": "../../../evil.js"})
        launcher = self.resolve()
        self.assertTrue(launcher.batch)
        self.assertEqual(launcher.argv, (str(self.shim),))

    def test_a_script_without_any_node_stays_a_batch_file(self):
        self.install("cli.js", "cli.js")
        self.assertTrue(self.resolve().batch)

    def test_a_program_that_is_not_a_batch_file_is_used_as_found(self):
        with mock.patch.object(cli_adapters.shutil, "which", return_value="/usr/bin/tool"):
            launcher = resolve_launcher("tool", "@vendor/tool")
        self.assertEqual((launcher.argv, launcher.batch), ((str(Path("/usr/bin/tool")),), False))

    def test_a_missing_program_is_an_error_that_names_it(self):
        missing = mock.patch.object(cli_adapters.shutil, "which", return_value=None)
        with missing, self.assertRaises(ProviderError) as caught:
            resolve_launcher("tool", "@vendor/tool")
        self.assertIn("tool", str(caught.exception))

    def test_through_a_batch_file_an_argument_the_interpreter_would_misread_is_refused(self):
        for word in ('{"a": 1}', "a&b", "a|b", "100%", "a^b", "<in", "out>", "two\nlines", ""):
            with self.assertRaises(ProviderError, msg=word):
                cli_adapters._check_batch_safe(["tool.cmd", "--flag", word])
        cli_adapters._check_batch_safe(["tool.cmd", "-p", cli_adapters._INSTRUCTION, "*",
                                        r"D:\work dir\tmp\x\schema.json"])

    def test_every_fixed_word_of_both_command_lines_is_safe_through_a_batch_file(self):
        batch = Launcher(("tool.cmd",), batch=True)
        cli_adapters._check_batch_safe(ClaudeCodeProvider(model="sonnet").command({}, batch))
        cli_adapters._check_batch_safe(
            CodexProvider(model="m").command(batch, "schema.json", "answer.txt"))


class StrictSchema(unittest.TestCase):
    """The shape strict structured output asks for, and the way back."""

    def test_every_property_is_required_and_an_optional_one_may_be_null(self):
        from auditpapers import contracts

        report = contracts.schema("review_report")
        strict = strict_schema(report)
        item = strict["properties"]["findings"]["items"]
        self.assertEqual(sorted(item["required"]), sorted(item["properties"]))
        self.assertEqual(item["properties"]["category"]["type"], ["string", "null"])
        self.assertEqual(item["properties"]["rule"]["type"], "string")       # was required
        self.assertNotIn(None, item["properties"]["severity"]["enum"])       # was required
        self.assertFalse(item["additionalProperties"])
        self.assertNotIn("minimum", json.dumps(strict))
        self.assertIn("minimum", json.dumps(report))                         # the contract is whole

    def test_every_contract_of_a_role_can_be_made_strict(self):
        from auditpapers import contracts

        for name in ("experiment_spec", "review_report", "conductor_choice"):
            strict = strict_schema(contracts.schema(name))

            def walk(node):
                if isinstance(node, dict):
                    if isinstance(node.get("properties"), dict):
                        self.assertEqual(sorted(node["required"]), sorted(node["properties"]))
                    for value in node.values():
                        walk(value)
                elif isinstance(node, list):
                    for value in node:
                        walk(value)

            walk(strict)

    def test_nulls_of_optional_properties_are_taken_out_and_the_answer_is_valid_again(self):
        from auditpapers import contracts

        report = contracts.schema("review_report")
        said = {"verdict": "fail", "findings": [
            {"rule": "R1", "severity": "critical", "line": 3, "message": "m", "failure_scenario": "s",
             "category": None},
            {"rule": "R2", "severity": "minor", "line": 9, "message": "n", "failure_scenario": "s",
             "category": "x"}]}
        self.assertTrue(contracts.errors_for("review_report", said))         # null is not a string
        clean = drop_nulls(said, report)
        self.assertEqual(contracts.errors_for("review_report", clean), [])
        self.assertNotIn("category", clean["findings"][0])
        self.assertEqual(clean["findings"][1]["category"], "x")
        self.assertEqual(drop_nulls({"a": None}, {"type": "object"}), {"a": None})


if __name__ == "__main__":
    unittest.main()
