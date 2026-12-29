"""The three CLI adapters, exercised against a scripted stand-in executable.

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

from auditpapers.providers import cli_adapters, environment
from auditpapers.providers.base import (
    ProviderError,
    ProviderTimeout,
    QuotaExceeded,
    RunContext,
)
from auditpapers.providers.cli_adapters import (
    AntigravityProvider,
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
# Names of variables that must not reach a vendor CLI. Spelled in parts: the repository's
# secret scan reads this file and would take a name next to a value for a secret.
PLANTED = ("ANTHROPIC_API_" + "KEY", "ANTHROPIC_AUTH_" + "TOKEN", "ANTHROPIC_BASE_" + "URL",
           "OPENAI_API_" + "KEY", "CODEX_API_" + "KEY", "LITELLM_API_" + "KEY",
           "AUDITPAPERS_DB_" + "URL", "AUDITPAPERS_" + "HOME", "CLAUDE_CODE_USE_" + "BEDROCK")



class CountsThatAreNotNumbers(unittest.TestCase):
    def test_an_input_count_that_is_no_whole_number_counts_as_none(self):
        """Review of the sweep's fixes, R-19: a count worded otherwise ended the reading of a session that ran."""
        from auditpapers.providers.cli_adapters import claude_input_tokens
        self.assertEqual(claude_input_tokens({"input_tokens": "many", "cache_creation_input_tokens": [3],
                                              "cache_read_input_tokens": 7}), 7)
        self.assertEqual(claude_input_tokens({"input_tokens": True, "cache_read_input_tokens": None}), 0)

class Scripted(unittest.TestCase):
    """A directory the stand-in reads its script from and writes its record to.

    The CLI starts with an allow-listed environment, so the stand-in is told where that
    directory is through the one variable the adapter adds by name.
    """

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory(prefix="auditpapers-fake-cli-")
        self.addCleanup(self._dir.cleanup)
        self.home = Path(self._dir.name)
        self.extra = {"FAKE_CLI_DIR": str(self.home)}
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
        return ClaudeCodeProvider(launcher=kwargs.pop("launcher", self.launcher),
                                  extra_env=self.extra, **kwargs)

    def test_structured_output_is_returned_with_the_usage(self):
        self.script(stdout=envelope(structured_output={"answer": "yes"}))
        raw, usage = self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertEqual(json.loads(raw), {"answer": "yes"})
        self.assertEqual((usage.tokens_in, usage.tokens_out, usage.usd), (11, 7, 0.0))
        self.assertEqual(claude_input_tokens({"input_tokens": 2, "cache_read_input_tokens": 500,
                                              "cache_creation_input_tokens": 40,
                                              "output_tokens": 9}), 542)
        self.assertEqual(claude_input_tokens({}), 0)

    def test_a_token_count_given_as_null_is_zero_and_the_answer_is_kept(self):
        """Sweep S-110: `int(None)` lost an answer already produced, and its tokens were not counted."""
        self.script(stdout=envelope(structured_output={"answer": "yes"},
                                    usage={"input_tokens": 11, "output_tokens": None}))
        raw, usage = self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertEqual((json.loads(raw), usage.tokens_in, usage.tokens_out), ({"answer": "yes"}, 11, 0))

    def test_a_token_count_worded_otherwise_is_zero_and_the_answer_is_kept(self):
        """Final review R-0103: a count that was no number ended the reading with a ValueError or an AttributeError."""
        for usage in ({"input_tokens": 11, "output_tokens": "1.2k"}, [1], "many"):
            with self.subTest(usage=usage):
                self.script(stdout=envelope(structured_output={"answer": "yes"}, usage=usage))
                raw, spent = self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
                self.assertEqual((json.loads(raw), spent.tokens_out), ({"answer": "yes"}, 0))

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

    def test_a_structured_output_given_as_null_hands_the_text_result_to_the_router(self):
        """Final review R-0792: a null structured output was returned as the answer 'null',
        and the JSON in the text result was never read, as the agy adapter reads it."""
        self.script(stdout=envelope(structured_output=None, result='{"answer": "yes"}'))
        raw, _ = self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertEqual(json.loads(raw), {"answer": "yes"})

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

    def test_words_about_a_limit_in_what_the_model_wrote_are_not_a_limit(self):
        """Sweep S-145: a failed run whose output quoted 'rate limit' moved the call to the next provider."""
        self.script(stdout=envelope(is_error=True, result="Invalid API key", note="the script handles a rate limit"),
                    exit=1)
        with self.assertRaises(ProviderError) as caught:
            self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertNotIsInstance(caught.exception, QuotaExceeded)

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

    def test_a_key_the_cli_prints_is_redacted_before_its_words_are_cut(self):
        # The error travels on (the step's note, the console, the recorded review). Cut
        # first, a key would keep its first characters, too few for any later redaction
        # to recognize. Each text puts the key across the cut of the path it takes.
        key = "s" + "k-" + "a1B2c3D4e5" * 4                   # made up, spelled in parts

        def across(cut):
            return "x" * (cut - 10) + " key " + key

        for stdout, stderr, code in (("", across(300), 1),                         # stderr
                                     (envelope(is_error=True, result=across(400)), "", 1),
                                     (envelope(is_error=True, result=across(300)), "", 0)):
            self.script(stdout=stdout, stderr=stderr, exit=code)
            with self.assertRaises(ProviderError) as caught:
                self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
            self.assertNotIn(key[:5], str(caught.exception), (stdout[:30], code))
            self.assertIn("xxxx", str(caught.exception))

    def test_a_long_output_is_redacted_from_its_start_only(self):
        # Some patterns take time that grows faster than the length of a long text without
        # spaces: 64,000 characters of 'a.a.a' took half a minute to redact whole.
        from auditpapers.security import redact as redact_module

        seen = []
        real = redact_module.redact
        self.script(stdout="", stderr="a." * 6_000, exit=1)            # longer than what is read
        with mock.patch.object(redact_module, "redact",
                               side_effect=lambda text: seen.append(len(text)) or real(text)), \
                self.assertRaises(ProviderError) as caught:
            self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertIn("a.a.", str(caught.exception))
        self.assertTrue(seen)
        self.assertLessEqual(max(seen), 400 + redact_module.READ_PAST_CUT)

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
        return CodexProvider(launcher=kwargs.pop("launcher", self.launcher),
                             extra_env=self.extra, **kwargs)

    def test_the_final_message_is_read_from_the_file_and_the_usage_from_the_events(self):
        self.script(stdout=events({"type": "thread.started", "thread_id": "t"},
                                  {"type": "turn.started"}, message('{"answer": "draft"}'), DONE),
                    answer='{"answer": "yes"}')
        raw, usage = self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertEqual(json.loads(raw), {"answer": "yes"})
        self.assertEqual((usage.tokens_in, usage.tokens_out, usage.usd), (200, 9, 0.0))

    def test_a_token_count_given_as_null_is_zero_and_the_answer_is_kept(self):
        """Sweep S-110, the same for this CLI."""
        done = {"type": "turn.completed", "usage": {"input_tokens": None, "output_tokens": None}}
        self.script(stdout=events(message("{}"), done), answer='{"answer": "yes"}')
        raw, usage = self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertEqual((json.loads(raw), usage.tokens_in, usage.tokens_out), ({"answer": "yes"}, 0, 0))

    def test_a_token_count_worded_otherwise_is_zero_and_the_answer_is_kept(self):
        """Final review R-0103, the same for this CLI."""
        for usage in ({"input_tokens": "1.2k", "output_tokens": 9}, [1], "many"):
            with self.subTest(usage=usage):
                done = {"type": "turn.completed", "usage": usage}
                self.script(stdout=events(message("{}"), done), answer='{"answer": "yes"}')
                raw, spent = self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
                self.assertEqual((json.loads(raw), spent.tokens_in), ({"answer": "yes"}, 0))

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
        # Sweep S-145: the model's own message is not what the harness said went wrong.
        wrote = {"type": "item.completed", "item": {"type": "agent_message", "text": "retry on a rate limit"}}
        self.script(stdout=events(wrote), stderr="thread panicked", exit=101)
        with self.assertRaises(ProviderError) as caught:
            self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertNotIsInstance(caught.exception, QuotaExceeded)
        # Review of the sweep's fixes, R-16: what standard error said is in the error, not only a fixed sentence.
        self.assertIn("thread panicked", str(caught.exception))
        self.script(stdout=events(wrote, {"type": "error", "message": "rate limit exceeded"}), exit=1)
        with self.assertRaises(QuotaExceeded):
            self.provider().generate(PROMPT, SCHEMA, timeout_s=30)

    def test_a_key_in_a_failed_turn_is_redacted_before_its_words_are_cut(self):
        key = "s" + "k-" + "a1B2c3D4e5" * 4                   # made up, spelled in parts
        said = "x" * 290 + " key " + key                       # across the cut at 300
        self.script(stdout=events({"type": "turn.failed", "error": {"message": said}}))
        with self.assertRaises(ProviderError) as caught:
            self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertNotIn(key[:5], str(caught.exception))
        self.assertIn("xxxx", str(caught.exception))

    def test_a_run_that_says_nothing_is_an_error(self):
        self.script(stdout=events({"type": "turn.started"}, DONE) + "stray text\n")
        with self.assertRaises(ProviderError):
            self.provider().generate(PROMPT, SCHEMA, timeout_s=30)


MODEL = "gemini-4-hydrogen-medium"                 # a slug the vendor's pages show; no call is made
INIT = {"event": "init", "conversation_id": "c", "init": {
    "cwd": "/somewhere", "tools": ["ask_permission", "run_command"], "permission_mode": "request-review",
    "model": MODEL}}
SPENT = {"input_tokens": 10418, "output_tokens": 589, "thinking_tokens": 551, "cache_read_tokens": 8113,
         "total_tokens": 11007}                    # the numbers of the vendor's own example


def ended(status="SUCCESS", **fields):
    return {"event": "result", "result": {"conversation_id": "c", "status": status, "response": "",
                                          "num_turns": 1, "usage": SPENT, **fields}}


def tool_step(**info):
    return {"event": "step_update", "step_update": {"conversation_id": "c", "step_index": 4, "state": "DONE",
                                                    "step_type": "tool", "tool_name": "run_command",
                                                    "tool_info": {"name": "run_command", "parameters": {}, **info}}}


class Antigravity(Scripted):
    """The Antigravity CLI (`agy`): the third family, pinned to a Gemini model by the model's name."""

    def provider(self, **kwargs):
        return AntigravityProvider(model=kwargs.pop("model", MODEL), launcher=kwargs.pop("launcher", self.launcher),
                                   extra_env=self.extra, **kwargs)

    def answered(self, **kwargs):
        self.script(stdout=events(INIT, ended(structured_output={"answer": "yes"}, response='{"answer": "yes"}')))
        return self.provider(**kwargs).generate(PROMPT, SCHEMA, timeout_s=30)

    def refused(self, **kwargs):
        with self.assertRaises(ProviderError) as caught:
            self.provider(**kwargs).generate(PROMPT, SCHEMA, timeout_s=kwargs.pop("timeout_s", 30))
        return caught.exception

    def test_the_prompt_is_one_json_line_on_standard_input_and_never_on_the_command_line(self):
        self.answered()
        seen = self.record()
        self.assertEqual(seen["stdin"].count("\n"), 1)
        self.assertEqual(json.loads(seen["stdin"]), {"event": "user", "message": {"content": PROMPT}})
        self.assertFalse(any(PROMPT in word or "Say" in word for word in seen["argv"]))
        self.assertNotIn("-p", seen["argv"])                    # a prompt given with -p is dropped by the tool
        self.assertNotIn("--print", seen["argv"])

    def test_the_fixed_words_of_the_command_line(self):
        self.answered()
        argv = self.record()["argv"]
        for flags in (["--input-format", "stream-json"], ["--output-format", "stream-json"], ["--model", MODEL],
                      ["--print-timeout", "30s"]):
            at = argv.index(flags[0])
            self.assertEqual(argv[at:at + 2], flags)
        for flag in ("--disable-slash-commands", "--sandbox", "--settings", "--json-schema"):
            self.assertIn(flag, argv)
        for never in ("-c", "--conversation", "--dangerously-skip-permissions", "--add-dir", "--remote-agent",
                      "--agent"):
            self.assertNotIn(never, argv)

    def test_the_settings_of_the_call_ask_for_every_tool_and_deny_each_kind_of_action(self):
        self.answered()
        settings = json.loads(self.record()["settings_file"])
        self.assertEqual(settings["agentMode"], "")              # the documented spelling of the default mode
        self.assertEqual(settings["toolPermission"], "strict")
        self.assertEqual(settings["modelProvider"], "")          # "gemini" would use a metered key
        self.assertIs(settings["useG1Credits"], False)
        self.assertIs(settings["allowNonWorkspaceAccess"], False)
        self.assertNotIn("allow", settings["permissions"])
        self.assertLessEqual({"command(*)", "read_file(*)", "write_file(*)", "read_url(*)", "execute_url(*)",
                              "mcp(*)"}, set(settings["permissions"]["deny"]))
        self.assertEqual(settings, cli_adapters.antigravity_settings())

    def test_the_folder_is_empty_and_the_two_files_sit_beside_it_and_are_removed(self):
        self.answered()
        seen = self.record()
        self.assertEqual(seen["cwd_listing"], [])
        argv = seen["argv"]
        folder = Path(seen["cwd"])
        for flag in ("--settings", "--json-schema"):
            given = Path(argv[argv.index(flag) + 1])
            self.assertEqual(given.parent, folder.parent)
            self.assertNotEqual(given.parent, folder)
            self.assertFalse(given.exists())
        self.assertFalse(folder.exists())
        self.assertEqual(json.loads(seen["json_schema_file"]), SCHEMA)

    def test_the_structured_answer_comes_back_with_the_tokens_of_the_whole_call(self):
        raw, usage = self.answered()
        self.assertEqual(json.loads(raw), {"answer": "yes"})
        # In: what the tool calls input. Out: the rest of its total, so the record adds up to the total.
        self.assertEqual((usage.tokens_in, usage.tokens_out, usage.usd), (10418, 589, 0.0))
        self.assertEqual(cli_adapters.antigravity_tokens({"output_tokens": 5, "thinking_tokens": 7}), (0, 12))
        self.assertEqual(cli_adapters.antigravity_tokens({"input_tokens": 9, "output_tokens": 5, "thinking_tokens": 7,
                                                          "total_tokens": 8}), (9, 12))
        self.assertEqual(cli_adapters.antigravity_tokens({}), (0, 0))

    def test_what_the_first_event_says_of_the_run_is_kept_for_the_caller_to_print(self):
        provider = self.provider()
        self.script(stdout=events(INIT, ended(structured_output={"answer": "yes"})))
        provider.generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertEqual(provider.seen, {"model": MODEL, "permission_mode": "request-review",
                                         "tools": ["ask_permission", "run_command"]})

    def test_without_a_structured_answer_the_text_goes_to_the_router(self):
        self.script(stdout="not json at all\n" + events(INIT, ended(response="I would rather not.")))
        raw, _ = self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertEqual(raw, "I would rather not.")

    def test_without_the_native_schema_the_contract_travels_inside_the_prompt(self):
        self.script(stdout=events(INIT, ended(response='{"answer": "yes"}')))
        raw, _ = self.provider(native_schema=False).generate(PROMPT, SCHEMA, timeout_s=30)
        seen = self.record()
        self.assertNotIn("--json-schema", seen["argv"])
        said = json.loads(seen["stdin"])["message"]["content"]
        self.assertTrue(said.startswith(PROMPT))
        self.assertIn(json.dumps(SCHEMA), said)
        self.assertEqual(json.loads(raw), {"answer": "yes"})

    def test_a_model_that_is_not_a_gemini_one_is_refused_before_anything_starts(self):
        for model in ("default", "", "claude-sonnet-5-5", "gemini-pro-orchestrator", "Gemini-Orchestrator-x",
                      "gpt-5", "gemini-", "gemini-4 neon", "gemini-4;x", "-gemini-4", None):
            with self.subTest(model=model):
                error = self.refused(model=model)
                self.assertIn("gemini", str(error))
                self.assertFalse((self.home / "record.json").exists())
        self.assertIsNone(cli_adapters.antigravity_model_problem(MODEL))
        self.assertIsNone(cli_adapters.antigravity_model_problem("gemini-3.1-pro-high"))

    def test_a_model_other_than_the_one_asked_for_is_an_error(self):
        other = {**INIT, "init": {**INIT["init"], "model": "claude-sonnet-5-5"}}
        self.script(stdout=events(other, ended(structured_output={"answer": "yes"})))
        self.assertIn("claude-sonnet-5-5", str(self.refused()))
        silent = {**INIT, "init": {key: value for key, value in INIT["init"].items() if key != "model"}}
        self.script(stdout=events(silent, ended(structured_output={"answer": "yes"})))
        self.assertIn("did not say which model", str(self.refused()))
        self.script(stdout=events(ended(structured_output={"answer": "yes"})))
        self.assertIn("did not say which model", str(self.refused()))

    def test_a_tool_that_ran_is_an_error_and_the_answer_is_thrown_away(self):
        self.script(stdout=events(INIT, tool_step(output="hello\r\n"), ended(structured_output={"answer": "yes"})))
        error = self.refused()
        self.assertIn("run_command", str(error))
        self.assertIn("discarded", str(error))
        self.script(stdout=events(INIT, tool_step(output=""), ended(structured_output={"answer": "yes"})))
        self.assertIn("run_command", str(self.refused()))           # it ran and printed nothing

    def test_a_tool_asked_for_and_denied_leaves_the_answer_standing(self):
        denied = tool_step(error={"type": "PERMISSION_DENIED", "message": "denied by a rule"})
        self.script(stdout=events(INIT, tool_step(), denied, ended(structured_output={"answer": "yes"})),
                    stderr="notice: run_command needs approval\n")
        raw, _ = self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
        self.assertEqual(json.loads(raw), {"answer": "yes"})

    def test_a_run_that_did_not_end_in_success_names_its_status(self):
        for status in ("ERROR", "CANCELED", "INTERRUPTED", "INVALID", "WAITING", "RUNNING", ""):
            with self.subTest(status=status):
                self.script(stdout=events(INIT, ended(status, error="the model is not available", response="x")))
                error = self.refused()
                self.assertIn(status or "no status", str(error))
                self.assertIn("the model is not available", str(error))

    def test_a_run_with_no_result_is_an_error(self):
        for out in ("", events(INIT), "stray text\n", events(INIT, {"event": "result", "result": "odd"})):
            with self.subTest(out=out):
                self.script(stdout=out)
                self.assertIn("without a result", str(self.refused()))

    def test_a_failed_start_says_what_the_tool_said_and_how_to_log_in(self):
        self.script(stdout="", stderr="Error: authentication required for a headless run", exit=1)
        error = self.refused()
        self.assertIn("authentication required", str(error))
        self.assertIn("agy login", str(error))
        self.script(stdout="", stderr="the keyring is locked", exit=1)
        self.assertIn("agy login", str(self.refused()))
        self.script(stdout=events(INIT, ended("ERROR", error="unknown model; available: a, b")), stderr="", exit=1)
        error = self.refused()
        self.assertIn("unknown model", str(error))
        self.assertNotIn("agy login", str(error))
        self.script(stdout='AGY_ERROR {"message": "the agent failed"}\n', stderr="", exit=3)
        self.assertIn("the agent failed", str(self.refused()))

    def test_a_limit_reached_is_told_apart_from_other_failures(self):
        for said in ("Quota limit reached", "NON_RETRYABLE_QUOTA_EXCEEDED", "RESOURCE_EXHAUSTED: try later"):
            with self.subTest(said=said):
                self.script(stdout="", stderr=said, exit=1)
                with self.assertRaises(QuotaExceeded):
                    self.provider().generate(PROMPT, SCHEMA, timeout_s=30)
                self.script(stdout=events(INIT, ended("ERROR", error=said)), stderr="", exit=0)
                with self.assertRaises(QuotaExceeded):
                    self.provider().generate(PROMPT, SCHEMA, timeout_s=30)

    def test_a_limit_the_model_wrote_in_its_steps_is_not_a_limit_reached(self):
        """Final review R-0795: a failed run whose events held no error was searched whole, the
        model's own words included, so a crash was told as a usage limit reached."""
        step = {"event": "step_update", "step_update": {"conversation_id": "c", "step_index": 1,
                                                        "state": "DONE", "step_type": "planner_response",
                                                        "text": "retry on a rate limit"}}
        self.script(stdout=events(INIT, step), stderr="crash", exit=1)
        error = self.refused()
        self.assertNotIsInstance(error, QuotaExceeded)
        self.assertIn("crash", str(error))

    def test_a_key_or_a_token_in_what_the_tool_said_is_redacted_before_its_words_are_cut(self):
        key = "AI" + "za" + "a1B2c3D4e5" * 4                    # made up, spelled in parts
        token = "ya" + "29." + "a1B2c3D4e5" * 4
        for secret in (key, token):
            with self.subTest(shape=secret[:4]):
                self.script(stdout="", stderr="x" * 290 + " key " + secret, exit=1)    # across the cut at 300
                error = self.refused()
                self.assertNotIn(secret[:8], str(error))
                self.assertIn("xxxx", str(error))
                self.script(stdout=events(INIT, ended("ERROR", error="x" * 290 + " key " + secret)), exit=0)
                self.assertNotIn(secret[:8], str(self.refused()))

    def test_a_silent_process_is_stopped_at_the_time_limit(self):
        self.script(stdout=events(INIT, ended(structured_output={"answer": "late"})), sleep=20)
        with self.assertRaises(ProviderTimeout):
            self.provider().generate(PROMPT, SCHEMA, timeout_s=1)

    def test_a_program_that_is_not_installed_is_an_error_that_names_it(self):
        with mock.patch.object(cli_adapters.shutil, "which", return_value=None):
            error = self.refused(launcher=None)
        self.assertIn("agy", str(error))

    def test_what_it_declares_of_itself(self):
        made = self.provider()
        said = made.capabilities
        self.assertEqual((made.name, made.executable, made.package), ("antigravity", "agy", None))
        self.assertEqual((said.family, said.billing, said.accepts_private_data),
                         ("google", "subscription", False))

    def test_the_router_records_a_subscription_call_with_its_tokens_and_no_price(self):
        db, project, _ = world()
        spec = {"title": "DLinear on ETTh1", "protocol_sha256": "a" * 64, "hypothesis": "h",
                "steps": ["train"], "expected_outputs": ["predictions.parquet"], "estimated_cost_usd": 0.0}
        self.script(stdout=events(INIT, ended(structured_output=spec)))
        ctx = RunContext(db=db, run_id="run_test", project_id=project, agent="agent:planner")
        out = generate_structured(ctx, [self.provider()], "plan it", "experiment_spec")
        self.assertEqual((out.provider, out.attempts, out.data["title"]), ("antigravity", 1, "DLinear on ETTh1"))
        entry = db.one("SELECT * FROM cost_entry")
        self.assertEqual((entry["billing"], entry["usd"], entry["tokens_in"], entry["tokens_out"]),
                         ("subscription", 0.0, 10418, 589))
        self.assertEqual(db.one("SELECT model FROM cost_entry")["model"], MODEL)


# Names the Antigravity CLI would take another login or another endpoint from. Spelled in parts, as above.
GOOGLE_PLANTED = ("GEMINI_API_" + "KEY", "GOOGLE_API_" + "KEY", "GOOGLE_APPLICATION_" + "CREDENTIALS",
                  "GOOGLE_CLOUD_" + "PROJECT", "AGY_ADC_" + "AUTH", "GOOGLE_GEMINI_BASE_" + "URL",
                  "GOOGLE_GENAI_USE_" + "VERTEXAI", "GOOGLE_GENAI_USE_" + "ENTERPRISE",
                  "GOOGLE_CLOUD_QUOTA_" + "PROJECT", "GOOGLE_CLOUD_" + "LOCATION")
BUS = ("DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR")


class Environment(Scripted):
    """What a structured call's process starts with: an allow-list, as a session's does."""

    def setUp(self):
        super().setUp()
        patch = mock.patch.dict(os.environ, dict.fromkeys((*PLANTED, *GOOGLE_PLANTED, *BUS), "planted"))
        patch.start()
        self.addCleanup(patch.stop)

    def test_the_antigravity_cli_gets_the_session_bus_by_name_and_no_key_or_project_of_google(self):
        self.script(stdout=events(INIT, ended(structured_output={"answer": "yes"})))
        AntigravityProvider(model=MODEL, launcher=self.launcher, extra_env=self.extra).generate(
            PROMPT, SCHEMA, timeout_s=30)
        seen = self.record()
        names = set(seen["env_names"])
        for planted in (*PLANTED, *GOOGLE_PLANTED):
            self.assertNotIn(planted, names)
        self.assertLessEqual(set(BUS), names)
        self.assertEqual(seen["updater"], "true")                  # a call does not update the program under the record
        self.assertLessEqual({name.upper() for name in names} - {"FAKE_CLI_DIR", "AGY_CLI_DISABLE_AUTO_UPDATE", *BUS},
                             environment.KEEP)
        with mock.patch.dict(os.environ):
            for name in BUS:
                del os.environ[name]
            AntigravityProvider(model=MODEL, launcher=self.launcher, extra_env=self.extra).generate(
                PROMPT, SCHEMA, timeout_s=30)
            self.assertFalse(set(BUS) & set(self.record()["env_names"]))   # absent here: not invented

    def test_the_session_bus_is_not_in_the_list_every_agent_process_gets(self):
        self.assertFalse({"DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR"} & environment.KEEP)

    def test_keys_and_project_variables_of_the_owner_reach_neither_cli(self):
        claude = ClaudeCodeProvider(launcher=self.launcher, extra_env=self.extra)
        codex = CodexProvider(launcher=self.launcher, extra_env=self.extra)
        for provider, stdout in ((claude, envelope(structured_output={"answer": "yes"})),
                                 (codex, events(message('{"answer": "yes"}'), DONE))):
            with self.subTest(provider=provider.name):
                self.script(stdout=stdout)
                provider.generate(PROMPT, SCHEMA, timeout_s=30)
                names = set(self.record()["env_names"])
                for planted in (*PLANTED, *GOOGLE_PLANTED, *BUS):
                    self.assertNotIn(planted, names)
                self.assertIn("PATH", {name.upper() for name in names})
                self.assertIn("FAKE_CLI_DIR", names)              # added by name, and only so
                self.assertLessEqual({name.upper() for name in names} - {"FAKE_CLI_DIR"},
                                     environment.KEEP)

    def test_the_allow_list_keeps_what_a_cli_needs_to_start_and_find_its_login(self):
        base = dict.fromkeys(("GITHUB_" + "TOKEN", "OPENALEX_API_" + "KEY", "KAGGLE_" + "KEY",
                              "AWS_SECRET_ACCESS_" + "KEY", "HTTPS_" + "PROXY", *PLANTED), "x")
        base.update({"PATH": "/bin", "Path": "/usr/bin", "HOME": "/h", "CLAUDE_CONFIG_DIR": "/c",
                     "CODEX_HOME": "/x"})
        kept = environment.agent_environment(base, {"EXTRA": "1"})
        self.assertEqual(set(kept), {"PATH", "Path", "HOME", "CLAUDE_CONFIG_DIR", "CODEX_HOME",
                                     "EXTRA"})
        with mock.patch.dict(os.environ, {"CODEX_HOME": "/codex-login"}):
            self.assertEqual(environment.agent_environment()["CODEX_HOME"], "/codex-login")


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
        cli_adapters._check_batch_safe(
            AntigravityProvider(model=MODEL).command(batch, "settings.json", "schema.json", 30))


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
        from auditpapers import contracts, roles

        # Every structured role's output contract, read from the role files: a role added
        # later is covered without a change here.
        names = sorted({contract.output for contract in map(roles.load, roles.names())
                        if contract.kind == "structured"})
        self.assertGreaterEqual(len(names), 8, names)
        self.assertTrue({"experiment_spec", "review_report", "conductor_choice",
                         "study_proposal"} <= set(names), names)
        for name in names:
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
