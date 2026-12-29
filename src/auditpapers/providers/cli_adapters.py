"""Adapters for the three subscription CLIs and the API gateway.

STATUS: the Claude Code adapter answered one real structured question on 2026-12-05
(Claude Code 2.1.337, Windows, subscription login). That run found one fault, since
fixed: denying every tool also denied `StructuredOutput`, the tool through which
`--json-schema` returns its answer. The Codex adapter answered the same question the
same day (Codex CLI 0.174.0), with no change needed. That first day was one call each.
Both follow the vendors' documentation as read on 2026-12-05, and their translation is
tested with scripted stand-in executables. The gateway adapter was never executed. The
allow-listed environment of rule 4 came after those two calls: it is tested with the
stand-in, and the Claude Code adapter has since carried real calls under it (2026-12-23, the
three tracks walked on placeholder content); the Codex adapter has made none under it. The Claude Code and
Codex adapters do not read from the CLI's output which model answered: a call is recorded
with the model it asked for, "default" unless one is named. The Antigravity adapter reads
it (`init.model`) and discards an answer of another model.

The Antigravity adapter (`agy`, the third family) answered one real structured question on
2026-12-23 (Antigravity CLI 1.6.3, Linux, the owner's subscription login, model
`gemini-4-neon-high`, typed by the owner as `session first-call`), with no change needed. On the
same day three contracts of the system were sent through it on placeholder content in scratch
homes (the manuscript reviewer's, the screener's and the challenger's), each call answered at the
first send. It follows the
vendor's pages as read on 2026-12-21 and 2026-12-22 and its translation is tested with the
stand-in. What that call settled and what it did not is in the adapter's docstring.

  Claude Code, non-interactive mode and CLI reference:
    https://code.claude.com/docs/en/headless
    https://code.claude.com/docs/en/cli-reference
  Codex, non-interactive mode and command reference:
    https://learn.chatgpt.com/codex/non-interactive-mode
    https://learn.chatgpt.com/codex/developer-commands?surface=cli
  Antigravity CLI, headless mode, settings and permissions:
    https://antigravity.google/docs/cli/headless
    https://antigravity.google/docs/settings
    https://antigravity.google/docs/cli/permissions
  Gateway: an OpenAI-compatible /v1/chat/completions endpoint (for example LiteLLM)

Five rules hold for the CLI adapters:

1. The prompt never travels on the command line: it goes in on standard input. A
   prompt can be longer than a command line may be, and on Windows a CLI installed
   through npm is a batch file, where an argument is re-read by the command
   interpreter and can be mangled or run as a command. A schema goes in a file where
   the CLI takes a path (Codex, agy). Claude Code takes it inline only: it is passed
   inline when the program is started directly, and inside the prompt when the only
   way in is the batch file.
2. A structured generation is a question, not a task: the session gets no tools, and
   it runs in an empty directory so that no project configuration is loaded into it.
   The one exception is Claude Code's `StructuredOutput`, which is how the answer to a
   schema comes back: no built-in tool is loaded and that single tool is allowed.
   User-level configuration is another matter. Codex is told to ignore it
   (`--ignore-user-config`). Claude Code is given no such switch, so the owner's user
   settings, and the plugins and hooks they enable, may still load into every call and
   add to what the model reads, unseen by the recorded prompt version. Whether
   `--setting-sources` can keep them out and still keep the subscription login has not
   been checked with a real call.
3. The answer comes back as text and is validated by the router, not here.
4. The CLI starts with an allow-listed environment (environment.py), as an agent session
   does, plus what the adapter adds by name (`extra_env`). No key, token or project
   variable of the shell reaches it: an exported API key would turn a call billed to the
   subscription into a paid one that no budget authorized and the ledger records as free.
5. What a CLI says when it fails becomes the message of the error only after secrets are
   redacted from it, and before it is cut (security/redact.py): the message travels on to
   the step's note, the console and the records, and a key cut first keeps its start.

The shared rules (budget, data policy, fallback, validation, audit) live in router.py
and are tested there with scripted providers.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess  # nosec B404 - fixed argv, no shell
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..security.redact import redact_and_cut
from .base import Capabilities, ProviderError, ProviderTimeout, QuotaExceeded, Usage
from .environment import agent_environment

# -- shared by the CLI adapters -----------------------------------------------------------------

_QUOTA_HINTS = ("usage limit", "rate limit", "quota", "too many requests", "limit reached",
                "resource_exhausted")
_BATCH_SUFFIXES = (".cmd", ".bat")
_SCRIPT_SUFFIXES = (".js", ".mjs", ".cjs")
# Characters the Windows command interpreter gives a meaning to when it re-reads the
# arguments of a batch file.
_BATCH_UNSAFE = set('&|<>^%"\r\n')

# The one thing said on the command line; the real prompt is on standard input.
_INSTRUCTION = "Follow the instructions given on standard input and answer exactly as they ask."


@dataclass(frozen=True)
class Launcher:
    """How a CLI is started: the first words of its command line."""

    argv: tuple[str, ...]
    batch: bool = False   # True: the arguments pass through the command interpreter


def resolve_launcher(executable: str, package: str | None = None) -> Launcher:
    """Find the CLI on the PATH and, where it is an npm batch file, go around it.

    npm installs a command as a batch file next to `node_modules/<package>/`, and that
    batch file only starts the program named in the package's `bin` entry. Starting
    that program directly keeps the command interpreter out of the way. Where the
    program cannot be found, the batch file is used and reported as such, and the
    adapters then refuse any argument the interpreter could misread.
    """
    found = shutil.which(executable)
    if found is None:
        raise ProviderError(f"{executable} was not found on the PATH")
    path = Path(found)
    if path.suffix.lower() not in _BATCH_SUFFIXES:
        return Launcher((str(path),))
    target = _npm_target(path, executable, package) if package else None
    if target is None:
        return Launcher((str(path),), batch=True)
    if target.suffix.lower() in _SCRIPT_SUFFIXES:
        node = path.with_name("node.exe")
        runner = str(node) if node.is_file() else shutil.which("node")
        if runner is None:
            return Launcher((str(path),), batch=True)
        return Launcher((runner, str(target)))
    return Launcher((str(target),))


def _npm_target(shim: Path, executable: str, package: str) -> Path | None:
    root = shim.parent / "node_modules" / package
    try:
        manifest = json.loads((root / "package.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    entry = manifest.get("bin")
    if isinstance(entry, dict):
        entry = entry.get(executable) or next(iter(entry.values()), None)
    if not isinstance(entry, str):
        return None
    target = (root / entry).resolve()
    if root.resolve() not in target.parents or not target.is_file():
        return None
    if target.suffix.lower() in _BATCH_SUFFIXES:
        return None
    return target


def _check_batch_safe(argv: list[str]) -> None:
    for word in argv[1:]:
        if not word or _BATCH_UNSAFE & set(word):
            raise ProviderError(
                f"{argv[0]} is a batch file and this argument is not safe to pass through "
                f"the command interpreter: {word[:60]!r}")


def said_limit(stdout: str, stderr: str, explain=None) -> bool:
    """Whether a harness that failed said its usage limit was reached.

    A limit is looked for in what the harness itself said: its standard error and the message of
    its envelope. The rest of standard output may be words the model wrote or was shown (a script
    that handles rate limits, a paper about quotas), and a limit read there would move the call to
    the next provider and stop a batch for nothing. Output that is no envelope at all is the
    harness's own text, and is read whole.
    """
    message = (explain or envelope_message)(stdout or "")
    harness = f"{stderr or ''}\n{message if message else stdout or ''}"
    return any(hint in harness.lower() for hint in _QUOTA_HINTS)


def _run(argv: list[str], *, timeout_s: int, explain: Callable[[str], str], cwd: str | None = None,
         stdin: str | None = None, extra_env: dict | None = None) -> str:
    """Run one CLI call and return its standard output; a failure is raised as an error.

    `explain` reads, from the standard output of a run that failed, what the harness itself said
    went wrong; each adapter gives the reader of its own output format.
    """
    # The process gets the allow-listed environment and what the adapter adds by name,
    # never the whole environment of this one (rule 4 above).
    try:
        done = subprocess.run(argv, capture_output=True, timeout=timeout_s, cwd=cwd,  # nosec B603
                              input=stdin, check=False, text=True, encoding="utf-8",
                              errors="replace", env=agent_environment(extra=extra_env))
    except subprocess.TimeoutExpired as error:
        raise ProviderTimeout(f"{argv[0]} did not answer in {timeout_s}s") from error
    except OSError as error:
        raise ProviderError(f"could not start {argv[0]}: {error}") from error
    if done.returncode != 0:
        if said_limit(done.stdout, done.stderr, explain):
            raise QuotaExceeded(f"{argv[0]}: quota reached")
        message = explain(done.stdout or "")
        # What a CLI said enters an error message redacted first, then cut (rule 5).
        if message:
            # With a message of the harness, its standard error is said too: a crash or a login error
            # is written there, and the message alone may be only that no error was among the events.
            on_error = redact_and_cut((done.stderr or "").strip(), 300)
            said = " | ".join(part for part in (message, on_error) if part)
        else:
            text = (done.stdout or "") + (done.stderr or "")
            said = redact_and_cut(text.strip(), 300)
        raise ProviderError(f"{argv[0]} exited with {done.returncode}: {said}")
    return done.stdout


# Claude Code's envelope; also the reader `said_limit` uses when it is given none.
def envelope_message(stdout: str) -> str:
    """What a harness said went wrong, when it failed and still printed its JSON envelope.

    Claude Code prints a failure inside a run (a missing login, for example) as the
    `result` of its envelope and exits with an error code. The envelope is long, so the
    reason is read out of it and not cut out of its beginning.
    """
    try:
        envelope = json.loads(stdout)
    except (json.JSONDecodeError, TypeError):
        return ""
    if not isinstance(envelope, dict):
        return ""
    # `subtype` can read "success" on a failed run, so it is the last resort only.
    for key in ("result", "error", "subtype"):
        if envelope.get(key):
            return redact_and_cut(str(envelope[key]), 400)
    return ""


def _json_lines(out: str) -> list[dict]:
    """The JSON objects among the lines a CLI printed, in their order; any other line is skipped.

    Codex (`--json`) and the Antigravity CLI (`stream-json`) print one event per line, and may
    print lines of their own text among them.
    """
    found = []
    for line in out.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            found.append(event)
    return found


def _with_schema(prompt: str, schema: dict) -> str:
    return (f"{prompt}\n\nAnswer with one JSON object that satisfies this JSON Schema, "
            f"and nothing else:\n{json.dumps(schema)}")


def _fail(name: str, message: str) -> ProviderError:
    if any(hint in message.lower() for hint in _QUOTA_HINTS):
        return QuotaExceeded(f"{name}: quota reached")
    return ProviderError(f"{name}: {redact_and_cut(message.strip(), 300)}")


# -- Claude Code --------------------------------------------------------------------------------

def claude_input_tokens(usage: dict) -> int:
    """All the input a Claude Code call processed.

    Its `input_tokens` counts only what was not cached. A session reads most of its input
    from the cache (first real programmer session, 2026-12-06: 14 uncached, 48,695 written
    to the cache, 223,098 read from it), so the three are added up here.
    """
    counts = (usage.get(name) for name in
              ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    # What is not a whole number counts as none: a harness that words a count otherwise must not end
    # the reading of a call that did run (it left no task row).
    return sum(count for count in counts if isinstance(count, int) and not isinstance(count, bool) and count > 0)


@dataclass
class ClaudeCodeProvider:
    """Claude Code in non-interactive (print) mode. Billed to the subscription.

    Not in bare mode: bare mode does not use the subscription login and runs no hook.
    """

    name: str = "claude-code"
    model: str = "default"
    executable: str = "claude"
    package: str = "@anthropic-ai/claude-code"
    launcher: Launcher | None = None    # set in tests; resolved from the PATH otherwise
    native_schema: bool = True          # pass the schema with --json-schema
    extra_env: dict | None = None       # added by name to the allow-listed environment
    capabilities: Capabilities = field(default_factory=lambda: Capabilities(
        billing="subscription", family="anthropic", accepts_private_data=False,
        auth_context="claude subscription login"))

    def command(self, schema: dict, launcher: Launcher) -> list[str]:
        # Whatever would ask for permission is denied, and no MCP server is loaded.
        argv = [*launcher.argv, "-p", _INSTRUCTION, "--output-format", "json",
                "--permission-mode", "dontAsk",
                "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"]
        if self.model != "default":
            argv += ["--model", self.model]
        if self.native_schema and not launcher.batch:
            # --json-schema returns the answer through the StructuredOutput tool, which
            # `--disallowedTools "*"` would deny as well. No built-in tool is loaded, and
            # that one tool is allowed.
            argv += ["--tools", "", "--allowedTools", "StructuredOutput",
                     "--json-schema", json.dumps(schema)]
        else:
            # Every tool is denied. (An empty argument cannot pass through a batch file.)
            argv += ["--disallowedTools", "*"]
        return argv

    def generate(self, prompt: str, schema: dict, *, timeout_s: int) -> tuple[str, Usage]:
        launcher = self.launcher or resolve_launcher(self.executable, self.package)
        argv = self.command(schema, launcher)
        native = "--json-schema" in argv      # what command() decided for this launcher
        if launcher.batch:
            _check_batch_safe(argv)
        with tempfile.TemporaryDirectory(prefix="auditpapers-claude-") as empty:
            out = _run(argv, timeout_s=timeout_s, cwd=empty,
                       stdin=prompt if native else _with_schema(prompt, schema),
                       extra_env=self.extra_env, explain=envelope_message)
        try:
            envelope = json.loads(out)
        except json.JSONDecodeError as error:
            raise ProviderError("claude: output was not the expected JSON envelope") from error
        if not isinstance(envelope, dict):
            raise ProviderError("claude: output was not the expected JSON envelope")
        if envelope.get("is_error"):
            raise _fail("claude", str(envelope.get("result") or envelope.get("subtype") or ""))
        usage = envelope.get("usage") or {}
        spent = Usage(claude_input_tokens(usage), int(usage.get("output_tokens") or 0))
        if envelope.get("structured_output") is not None:
            return json.dumps(envelope["structured_output"]), spent
        # No structured output (none, or null, read as agy's is): the run ended without one
        # (the model declined, for example), or the schema travelled in the prompt. The
        # router validates the text.
        return str(envelope.get("result", "")), spent


# -- Codex --------------------------------------------------------------------------------------

# Keywords the strict structured-output mode of the OpenAI API does not take. They are
# left out of the schema that is SENT; the answer is still validated against the whole
# contract by the router.
_NOT_IN_STRICT = ("minLength", "maxLength", "pattern", "format", "minimum", "maximum",
                  "exclusiveMinimum", "exclusiveMaximum", "minItems", "maxItems",
                  "uniqueItems", "multipleOf", "minProperties", "maxProperties",
                  "propertyNames", "$schema", "title")


def strict_schema(schema):
    """A contract in the shape strict structured output asks for.

    That mode wants every property of an object listed as required (first real Codex
    review calls, 2026-12-06: all 27 refused for an optional property). So an optional
    property becomes required and nullable, and `drop_nulls` takes the nulls out of the
    answer again.
    """
    if isinstance(schema, list):
        return [strict_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out = {key: strict_schema(value) for key, value in schema.items()
           if key not in _NOT_IN_STRICT}
    properties = schema.get("properties")
    if isinstance(properties, dict):
        wanted = set(schema.get("required") or [])
        out["properties"] = {
            name: strict_schema(sub) if name in wanted else _nullable(strict_schema(sub))
            for name, sub in properties.items()}
        out["required"] = list(properties)
        out["additionalProperties"] = False
    return out


def _nullable(sub):
    if not isinstance(sub, dict):
        return sub
    if "enum" in sub:
        return {**sub, "enum": [*sub["enum"], None]} if None not in sub["enum"] else sub
    kind = sub.get("type")
    if isinstance(kind, str):
        return {**sub, "type": [kind, "null"]}
    if isinstance(kind, list):
        return sub if "null" in kind else {**sub, "type": [*kind, "null"]}
    return {"anyOf": [sub, {"type": "null"}]}


def drop_nulls(value, schema):
    """Take out the nulls `strict_schema` let in for properties the contract leaves optional."""
    if isinstance(value, list) and isinstance(schema, dict):
        return [drop_nulls(item, schema.get("items") or {}) for item in value]
    if not isinstance(value, dict) or not isinstance(schema, dict):
        return value
    properties = schema.get("properties") or {}
    wanted = set(schema.get("required") or [])
    return {name: drop_nulls(item, properties.get(name) or {})
            for name, item in value.items()
            if not (item is None and name in properties and name not in wanted)}


@dataclass
class CodexProvider:
    """Codex in non-interactive mode (`codex exec`). Billed to the subscription."""

    name: str = "codex"
    model: str = "default"
    executable: str = "codex"
    package: str = "@openai/codex"
    launcher: Launcher | None = None
    native_schema: bool = True          # pass the schema with --output-schema
    extra_env: dict | None = None       # added by name to the allow-listed environment
    capabilities: Capabilities = field(default_factory=lambda: Capabilities(
        billing="subscription", family="openai",
        # Set to True only after both training options are switched off in the account,
        # and record that decision in the project notes.
        accepts_private_data=False, auth_context="codex subscription login"))

    def command(self, launcher: Launcher, schema_path: str | None, answer_path: str) -> list[str]:
        argv = [*launcher.argv, "exec", "-",            # "-": the prompt is standard input
                "--sandbox", "read-only",                # model-run commands cannot write
                "--skip-git-repo-check", "--ephemeral", "--ignore-user-config",
                "--color", "never", "--json", "--output-last-message", answer_path]
        if self.model != "default":
            argv += ["--model", self.model]
        if schema_path is not None:
            argv += ["--output-schema", schema_path]
        return argv

    def generate(self, prompt: str, schema: dict, *, timeout_s: int) -> tuple[str, Usage]:
        launcher = self.launcher or resolve_launcher(self.executable, self.package)
        with tempfile.TemporaryDirectory(prefix="auditpapers-codex-") as scratch:
            # The run's working directory holds nothing; its two files sit beside it.
            empty = Path(scratch) / "empty"
            empty.mkdir()
            answer_path = Path(scratch) / "answer.txt"
            schema_path = None
            if self.native_schema:
                schema_path = Path(scratch) / "schema.json"
                schema_path.write_text(json.dumps(strict_schema(schema)), encoding="utf-8")
            argv = self.command(launcher, str(schema_path) if schema_path else None,
                                str(answer_path))
            if launcher.batch:
                _check_batch_safe(argv)
            out = _run(argv, timeout_s=timeout_s, cwd=str(empty),
                       stdin=prompt if self.native_schema else _with_schema(prompt, schema),
                       extra_env=self.extra_env, explain=_codex_said)
            last, spent = _read_codex_events(out)
            if answer_path.is_file():
                last = answer_path.read_text(encoding="utf-8")
        if last is None:
            raise ProviderError("codex: the run ended without a final message")
        if self.native_schema:
            with contextlib.suppress(json.JSONDecodeError):   # not JSON: the router refuses it
                last = json.dumps(drop_nulls(json.loads(last), schema))
        return last, spent


_CODEX_FAILURES = ("turn.failed", "error")


def _codex_error(event: dict, fallback) -> str:
    """The words of a Codex `error` or `turn.failed` event: its error's message, or its message.

    An error given as an object without a message, or a fallback that is one, is printed as JSON.
    """
    detail = event.get("error") or event.get("message") or fallback
    if isinstance(detail, dict):
        detail = detail.get("message") or json.dumps(detail)
    return str(detail)


def _codex_said(out: str) -> str:
    """What `codex exec --json` itself said went wrong: the messages of its `error` and `turn.failed`
    events, or the whole text when it printed no event at all. The model's own messages are events
    of other kinds, and are not what the harness said."""
    events = _json_lines(out)
    said = [_codex_error(event, "") for event in events if event.get("type") in _CODEX_FAILURES]
    if said:
        return redact_and_cut(" ".join(said), 400)
    return "codex printed its events and no error among them" if events else ""


def _read_codex_events(out: str) -> tuple[str | None, Usage]:
    """Final message and usage from the JSON Lines that `codex exec --json` prints.

    The first `error` or `turn.failed` event, in the order printed, ends the reading as an error.
    """
    last, spent = None, Usage()
    for event in _json_lines(out):
        kind = event.get("type")
        if kind in _CODEX_FAILURES:
            raise _fail("codex", _codex_error(event, event))
        if kind == "item.completed":
            item = event.get("item") or {}
            if item.get("type") == "agent_message":
                last = str(item.get("text", ""))
        elif kind == "turn.completed":
            usage = event.get("usage") or {}
            spent = Usage(int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0))
    return last, spent


# -- the Antigravity CLI ------------------------------------------------------------------------

# One rule per kind of action: `*` covers the targets of one action only, and a deny rule wins
# over every mode. `download_url` is in the vendor's table for the app and may be ignored by the
# CLI as a rule it cannot parse: it is kept because it costs nothing, and counted on for nothing.
ANTIGRAVITY_DENY = ("command(*)", "read_file(*)", "write_file(*)", "read_url(*)", "execute_url(*)",
                    "download_url(*)", "mcp(*)")
# Where the login is found on Linux when it is in the system keyring. Passed by name to `agy`
# only, and only when this process has them: an agent session with tools does not get the bus.
_SESSION_BUS = ("DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR")
_GEMINI_MODEL = re.compile(r"gemini-[a-z0-9][a-z0-9.-]*")
_LOGIN_HINTS = ("authentication", "keyring", "not logged in", "login required")


def antigravity_model_problem(model) -> str | None:
    """Why a model name is not taken, or None. The family is pinned by the name, not by the tool.

    `agy` also serves models of other vendors, and its orchestrator pairs two models that may be
    such ones: a reading recorded as "google" must be by a Gemini model and by one model.
    """
    name = model if isinstance(model, str) else ""
    if not _GEMINI_MODEL.fullmatch(name) or "orchestrator" in name:
        return (f"antigravity: the model must be named, a single Gemini model (gemini-...), not an "
                f"orchestrator: {str(model)[:60]!r} is not taken. `agy models` lists the names")
    return None


def antigravity_settings() -> dict:
    """The settings of one call, given with --settings: for that run only, never saved by the tool."""
    return {
        "agentMode": "",                  # the default mode; a headless run otherwise takes `auto`
        "toolPermission": "strict",       # every tool action asks; a headless run cannot ask, so it is denied
        "permissions": {"deny": list(ANTIGRAVITY_DENY)},
        "allowNonWorkspaceAccess": False,
        "modelProvider": "",              # "gemini" would bill a metered key
        "useG1Credits": False,            # no paid credits when the quota ends
    }


def antigravity_tokens(usage: dict) -> tuple[int, int]:
    """(in, out) of a call, from four of the five token counts the tool reports (input, output,
    thinking, total; the cache count is not read). It reports no price.

    In is what the tool calls input. Out is the total minus the input when the total is more
    than the input and holds at least input plus output, so the record adds up to the tool's
    total; otherwise it is output plus thinking. Never less than the output. (In the vendor's
    example the total is input plus output. Whether input holds the cached tokens is not
    established.)
    """
    def count(name: str) -> int:
        try:
            return max(int(usage.get(name) or 0), 0)
        except (TypeError, ValueError):
            return 0

    tokens_in, named = count("input_tokens"), count("output_tokens") + count("thinking_tokens")
    rest = count("total_tokens") - tokens_in
    if rest > 0 and count("total_tokens") >= tokens_in + count("output_tokens"):
        return tokens_in, rest
    return tokens_in, named


def _agy_said(stdout: str) -> str:
    """What `agy` said went wrong when it exited with an error: its result's error, or its error line.

    When it printed events and no error among them, a fixed sentence says so: the rest of its
    events are the model's steps, and a limit the model wrote of is not one the tool reached.
    Only output that is no event at all is the tool's own text, and is read whole.
    """
    found = _json_lines(stdout)
    for event in reversed(found):
        result = event.get("result")
        if event.get("event") == "result" and isinstance(result, dict) and result.get("error"):
            return redact_and_cut(str(result["error"]), 400)
    for line in stdout.splitlines():
        if "AGY_ERROR" in line:
            return redact_and_cut(line.strip(), 400)
    return "agy printed its events and no error among them" if found else ""


@dataclass
class AntigravityProvider:
    """The Antigravity CLI (`agy`) in headless mode, pinned to one Gemini model. Billed to the subscription.

    A question, never a task: no session runs through it. SEEN in the one
    real call (2026-12-23, `agy` 1.6.3, the small schema of `session first-call`): --json-schema
    works with stream input; the structured answer arrives under "strict" with every action denied;
    `init.model` is the name asked for; the login is found with the session bus as the owner's shell
    has it; the run reports permission mode `strict` and still lists some sixty tool names (browser,
    command, file, web search, messages): listed is not allowed, and no tool was asked for in that
    run, so that a denied tool is in fact refused was NOT seen. A question of a few words cost about
    12,000 input tokens: the tool's own prompt. Three contracts' schemas have since passed as they are
    (manuscript reviewer, screener, challenger; placeholder content). NOT ESTABLISHED: whether every
    contract's schema does (`native_schema=False` moves the schema into the prompt); the words of a quota error
    in headless mode; whether a denied tool shows as a step; whether the login is found without the
    session bus. `--sandbox` confines terminal commands only and does nothing, with
    no error, where the host cannot sandbox: it is passed and not counted as containment.
    No switch keeps out the owner's global context file and his user-level MCP servers, hooks,
    plugins and skills: they may add to what the model reads, unseen by the recorded prompt.
    The tool keeps each run as a conversation in its own storage.
    """

    model: str = ""                     # required: there is no default model here
    name: str = "antigravity"
    executable: str = "agy"
    package: str | None = None          # a compiled program, used as found on the PATH
    launcher: Launcher | None = None
    native_schema: bool = True          # pass the schema with --json-schema
    extra_env: dict | None = None
    # What the `init` event of the last run said of itself. Each run resets it (`_read`), and
    # `session first-call` prints it.
    seen: dict = field(default_factory=dict)
    capabilities: Capabilities = field(default_factory=lambda: Capabilities(
        billing="subscription", family="google", accepts_private_data=False,
        auth_context="antigravity account login"))

    def command(self, launcher: Launcher, settings_path: str, schema_path: str | None, timeout_s: int) -> list[str]:
        # No word of the prompt is here, and no -p: a prompt given with a flag is dropped by the tool.
        argv = [*launcher.argv, "--input-format", "stream-json", "--output-format", "stream-json",
                "--model", self.model, "--settings", settings_path, "--disable-slash-commands", "--sandbox",
                # The tool's own timeout and the process limit of `_run` are the same number of
                # seconds. If the tool's fires first, its result is an error and the row says
                # 'error'; if the process limit fires first, the row says 'timeout'.
                "--print-timeout", f"{int(timeout_s)}s"]
        if schema_path is not None:
            argv += ["--json-schema", schema_path]
        return argv

    def environment(self) -> dict:
        extra = {name: os.environ[name] for name in _SESSION_BUS if os.environ.get(name)}
        extra["AGY_CLI_DISABLE_AUTO_UPDATE"] = "true"     # a call does not update the program under the record
        extra.update(self.extra_env or {})
        return extra

    def generate(self, prompt: str, schema: dict, *, timeout_s: int) -> tuple[str, Usage]:
        problem = antigravity_model_problem(self.model)
        if problem:
            raise ProviderError(problem)
        launcher = self.launcher or resolve_launcher(self.executable, self.package)
        with tempfile.TemporaryDirectory(prefix="auditpapers-agy-") as scratch:
            # The run's working directory holds nothing; its two files sit beside it.
            empty = Path(scratch) / "empty"
            empty.mkdir()
            settings_path = Path(scratch) / "settings.json"
            settings_path.write_text(json.dumps(antigravity_settings()), encoding="utf-8")
            schema_path = None
            if self.native_schema:
                schema_path = Path(scratch) / "schema.json"
                schema_path.write_text(json.dumps(schema), encoding="utf-8")
            argv = self.command(launcher, str(settings_path), str(schema_path) if schema_path else None, timeout_s)
            if launcher.batch:
                _check_batch_safe(argv)
            said = prompt if self.native_schema else _with_schema(prompt, schema)
            line = json.dumps({"event": "user", "message": {"content": said}}) + "\n"
            try:
                out = _run(argv, timeout_s=timeout_s, cwd=str(empty), stdin=line, extra_env=self.environment(),
                           explain=_agy_said)
            except (QuotaExceeded, ProviderTimeout):
                raise
            except ProviderError as error:
                if any(hint in str(error).lower() for hint in _LOGIN_HINTS):
                    raise ProviderError(f"{error}. Run `agy login` in your own terminal, then try again") from error
                raise
        return self._read(out)

    def _read(self, out: str) -> tuple[str, Usage]:
        """The answer and the tokens from the events of one run; any sign of a tool that ran is an error."""
        self.seen, result, ran = {}, None, []
        for event in _json_lines(out):
            # An event's body sits under the key named by its kind: {"event": "init", "init": {...}}.
            kind, body = event.get("event"), event.get(str(event.get("event")))
            if not isinstance(body, dict):
                continue
            if kind == "init":
                self.seen = {name: body.get(name) for name in ("model", "permission_mode", "tools")}
            elif kind == "step_update" and body.get("step_type") == "tool":
                info = body.get("tool_info")
                if isinstance(info, dict) and info.get("output") is not None:
                    ran.append(str(body.get("tool_name") or info.get("name") or "a tool")[:60])
            elif kind == "result":
                result = body
        if ran:
            raise ProviderError(f"antigravity: a tool ran in a call that allows none ({', '.join(sorted(set(ran)))}): "
                                "the answer is discarded")
        if result is None:
            raise ProviderError("antigravity: the run ended without a result")
        status = str(result.get("status") or "")
        if status != "SUCCESS":
            raise _fail("antigravity", f"the run ended as {status or 'no status'}: {result.get('error') or ''}")
        answered = self.seen.get("model")
        if answered != self.model:
            which = f"says the model was {str(answered)[:60]!r}" if answered else "did not say which model answered"
            raise ProviderError(f"antigravity: {self.model} was asked for and the run {which}: the answer is discarded")
        usage = result.get("usage")
        spent = Usage(*antigravity_tokens(usage if isinstance(usage, dict) else {}))
        if result.get("structured_output") is not None:
            return json.dumps(result["structured_output"]), spent
        # No structured output: the model declined, or the schema travelled in the prompt.
        return str(result.get("response") or ""), spent


# -- the gateway --------------------------------------------------------------------------------

@dataclass
class GatewayProvider:
    """OpenAI-compatible gateway (for example LiteLLM). Billed per call."""

    model: str
    name: str = "gateway"
    base_url_env: str = "LITELLM_BASE_URL"
    api_key_env: str = "LITELLM_API_KEY"
    usd_per_1k_in: float = 0.0
    usd_per_1k_out: float = 0.0
    capabilities: Capabilities = field(default_factory=lambda: Capabilities(
        billing="api", family="other", accepts_private_data=False, auth_context="gateway api key"))

    def generate(self, prompt: str, schema: dict, *, timeout_s: int) -> tuple[str, Usage]:
        base, key = os.environ.get(self.base_url_env), os.environ.get(self.api_key_env)
        if not base or not key:
            raise ProviderError(
                f"{self.base_url_env} and {self.api_key_env} must be set outside the repository")
        # The address is parsed: a name that only begins with "localhost" is another host, and the
        # key would go to it in clear.
        try:
            where = urllib.parse.urlsplit(base)
            host = where.hostname
        except ValueError:
            where, host = None, None
        local = where is not None and where.scheme == "http" and host in ("localhost", "127.0.0.1", "::1")
        if where is None or not host or not (where.scheme == "https" or local):
            raise ProviderError("the gateway must be reached over https or on localhost")
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": schema.get("title", "output"),
                                                "schema": schema}},
        }).encode("utf-8")
        request = urllib.request.Request(
            base.rstrip("/") + "/v1/chat/completions", data=body, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:  # nosec B310
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            if error.code == 429:
                raise QuotaExceeded("gateway: rate limit or quota reached") from error
            raise ProviderError(f"gateway answered {error.code}") from error
        except TimeoutError as error:
            raise ProviderTimeout(f"gateway did not answer in {timeout_s}s") from error
        except urllib.error.URLError as error:
            if isinstance(error.reason, TimeoutError):
                raise ProviderTimeout(f"gateway did not answer in {timeout_s}s") from error
            raise ProviderError(f"gateway unreachable: {error.reason}") from error
        except ValueError as error:
            raise ProviderError("gateway answered something that is not JSON") from error
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ProviderError("gateway answered without a message") from error
        usage = payload.get("usage") or {}
        tokens_in = int(usage.get("prompt_tokens") or 0)
        tokens_out = int(usage.get("completion_tokens") or 0)
        cost = tokens_in / 1000 * self.usd_per_1k_in + tokens_out / 1000 * self.usd_per_1k_out
        return content, Usage(tokens_in, tokens_out, cost)
