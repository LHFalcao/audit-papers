"""What a session is started with: its settings, its tool server and its command line.

Everything here is written by the code that starts a session and kept outside the
session's working copy, so that the agent cannot read or edit the rules it runs under.

Three layers say the same thing, on purpose. If one fails, the next one still holds:

  1. the harness's own permission rules (generated here): tools removed from the
     session, paths denied, nothing outside the working copy;
  2. the hook (hook.py), which applies the project's policy to every call and records
     the decision, and blocks when it cannot;
  3. the project's tools (tools/), which check the role again and record their calls.

STATUS: the settings keys, the hook entries, the MCP configuration and the flags follow
Claude Code's documentation as read on 2026-12-05 (permissions, hooks, mcp, headless,
cli-reference). Tested for their content. Real host sessions were started with them (see the
STATUS of runner.py); the shapes of `ServiceLink` (a container session) never were. Several
keys need a recent version: `onFailure` 2.1.295, `blockWritesOutsideWorkingDirectories`
2.1.314. MIN_CLAUDE_CODE is the lowest version a session may be started with. The hook
and the tool server are started in isolated mode (`-I`), so that nothing the agent
writes in its working copy is imported by them: tested with a `json.py` and an
`auditpapers/` planted there, through the generated commands and a stand-in harness.

A session may instead be bound to the session service (service.py): give the spec a
`ServiceLink` and both files point at its HTTP endpoints, with no command of this project
in them. That is what a container needs, since it holds neither this package nor the
database. The session's ticket is never written: the files name an environment variable
and the harness reads it when it sends a request. The HTTP shapes follow the hooks and
mcp pages as read on 2026-12-06 and have not been given to a real session.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from . import policy

MIN_CLAUDE_CODE = (2, 1, 314)
# Tools appear as mcp__auditpapers__<tool>. policy.PROJECT_TOOLS must be the prefix of that
# name; a test checks it.
SERVER_NAME = "auditpapers"
HOOK_TIMEOUT_S = 60
TICKET_VARIABLE = "AUDITPAPERS_SESSION_TICKET"
# The harness starts the hook and the tool server in the session's working copy, where
# the agent writes. `python -m` would put that folder first on the import path, so a
# `json.py` or an `auditpapers/` written there would run in place of the real ones, as
# the owner, outside every rail. Isolated mode (-I) leaves the current folder and the
# PYTHON* variables out; the package is still found where it is installed.
ISOLATED = "-I"
_INSTRUCTION = "Follow the instructions given on standard input."
_VARIABLE_NAME = re.compile(r"[A-Z][A-Z0-9_]*\Z")


@dataclass(frozen=True)
class ServiceLink:
    """Where a session finds the session service, and the variable that holds its ticket."""

    url: str                              # as the session reaches it, e.g. http://host:8123
    ticket_variable: str = TICKET_VARIABLE

    def __post_init__(self):
        if not self.url.startswith(("http://", "https://")) or self.url.endswith("/"):
            raise ValueError("the service address is an http(s) URL without a final slash")
        if any(mark in self.url for mark in "$@?#") or any(c.isspace() for c in self.url):
            raise ValueError("the service address carries no credential, variable or query")
        if not _VARIABLE_NAME.match(self.ticket_variable):
            raise ValueError("the ticket variable is a plain environment variable name")


@dataclass(frozen=True)
class SessionSpec:
    """What the files of one session are written from.

    `workspace` and `home` are written into the files as given and must be full paths: the
    hook and the tool server are started inside the working copy, so a relative path would
    point into it. The callers resolve them.
    """

    project: str                          # project name
    role: str                             # 'agent:programmer', ...
    session_id: str
    workspace: Path                       # the session's own working copy
    home: Path                            # where the database and the evidence live
    run_ref: str | None = None
    python: str = sys.executable          # the interpreter that has this package
    service: ServiceLink | None = None    # set: hooks and tools over HTTP, no local command

    def identity(self) -> list[str]:
        """The arguments that tell the hook and the tool server whose session this is."""
        words = ["--project", self.project, "--role", self.role, "--session", self.session_id]
        if self.run_ref:
            words += ["--run-ref", self.run_ref]
        return words


@dataclass(frozen=True)
class SessionFiles:
    """Where the two files of a session were written."""

    settings: Path
    mcp_config: Path


def permission_rules(role: str) -> list[str]:
    """Deny rules of the harness for this role: the coarse copy of the policy."""
    # Removed from the session altogether.
    rules = ["WebFetch", "WebSearch", "Agent", "Workflow", "PowerShell"]
    if role not in policy.SHELL_USERS:
        rules.append("Bash")
    if role not in policy.WRITERS:
        rules += ["Edit", "Write", "NotebookEdit"]
    # A `Read` rule also covers searching and writing the same path. The rules below are
    # relative patterns, which the harness matches at any depth; policy.path_rule does the
    # same for the hook, and a test holds the two together.
    rules += [f"Read({name}/**)" for name in policy.PROTECTED_DIRS]
    rules += [f"Read({name})" for name in policy.SECRET_NAMES]
    rules += [f"Read({area}/**)" for area in policy.REFERENCE_CODE]
    rules += [f"Edit({area}/**)" for area in policy.READ_ONLY]
    rules += [f"Edit({name})" for name in policy.READ_ONLY_FILES]
    return rules


def settings(spec: SessionSpec) -> dict:
    """The settings file of a session: permission rules and the three hooks.

    The hooks are commands of this package, or, with a service link, HTTP endpoints.
    """
    def handler(*words: str, endpoint: str, block_on_failure: bool) -> dict:
        link = spec.service
        if link is not None:
            entry = {"type": "http", "url": f"{link.url}/hook/{endpoint}",
                     "timeout": HOOK_TIMEOUT_S,
                     # In a hook header the harness expands `$VAR` (hooks page).
                     "headers": {"Authorization": f"Bearer ${link.ticket_variable}"},
                     # The only variable the harness may put into a header of this hook.
                     "allowedEnvVars": [link.ticket_variable]}
        else:
            entry = {"type": "command", "command": spec.python, "timeout": HOOK_TIMEOUT_S,
                     # Exec form: no shell reads these arguments.
                     "args": [ISOLATED, "-m", "auditpapers.session.hook", *words,
                              *spec.identity(), "--workspace", str(spec.workspace),
                              "--home", str(spec.home)]}
        if block_on_failure:
            entry["onFailure"] = "block"          # a hook that cannot run blocks the call
        return {"matcher": "*", "hooks": [entry]}

    return {
        "permissions": {
            "defaultMode": "dontAsk",             # what nothing allows is denied, not asked
            "deny": permission_rules(spec.role),
            "blockReadsOutsideWorkingDirectories": True,
            "blockWritesOutsideWorkingDirectories": True,
        },
        "hooks": {
            "PreToolUse": [handler("pre", endpoint="pre", block_on_failure=True)],
            "PostToolUse": [handler("post", endpoint="post", block_on_failure=False)],
            "PostToolUseFailure": [handler("post", "--failed", endpoint="post-failed",
                                           block_on_failure=False)],
        },
    }


def mcp_config(spec: SessionSpec) -> dict:
    """The MCP file of a session: the one server that holds the project's tools."""
    link = spec.service
    if link is not None:
        # An entry with a `url` needs its `type`: without one it is read as a command.
        return {"mcpServers": {SERVER_NAME: {
            "type": "http", "url": link.url + "/mcp",
            # In an MCP header the harness expands `${VAR}` (mcp page), not `$VAR`.
            "headers": {"Authorization": "Bearer ${" + link.ticket_variable + "}"},
        }}}
    return {"mcpServers": {SERVER_NAME: {
        "command": spec.python,
        "args": [ISOLATED, "-m", "auditpapers.cli", "mcp", "serve", *spec.identity(),
                 "--workspace", str(spec.workspace)],
        # The hook takes the home as an argument; `mcp serve` has no such option and reads
        # AUDITPAPERS_HOME.
        "env": {"AUDITPAPERS_HOME": str(spec.home)},
    }}}


def write(spec: SessionSpec, directory: Path) -> SessionFiles:
    """Write the two files of a session into a directory outside its working copy."""
    directory = Path(directory).resolve()
    workspace = Path(spec.workspace).resolve()
    if directory == workspace or workspace in directory.parents:
        raise ValueError("session files must live outside the session's working copy")
    if not workspace.is_dir():
        raise ValueError("the working copy does not exist")
    directory.mkdir(parents=True, exist_ok=True)
    written = SessionFiles(directory / f"{spec.session_id}.settings.json",
                           directory / f"{spec.session_id}.mcp.json")
    written.settings.write_text(json.dumps(settings(spec), indent=2), encoding="utf-8")
    written.mcp_config.write_text(json.dumps(mcp_config(spec), indent=2), encoding="utf-8")
    return written


def claude_arguments(files: SessionFiles, *, model: str | None = None,
                     max_turns: int | None = None) -> list[str]:
    """The arguments of `claude` for an agent session (the prompt goes on standard input).

    Not bare mode: bare mode runs no hook and does not use the subscription login.
    `--setting-sources user` keeps the working copy's own `.claude/` settings and
    `.mcp.json` out: a file an agent managed to write there changes nothing.
    """
    words = ["-p", _INSTRUCTION, "--output-format", "json",
             "--permission-mode", "dontAsk",
             "--settings", str(files.settings),
             "--mcp-config", str(files.mcp_config), "--strict-mcp-config",
             "--setting-sources", "user",
             "--disable-slash-commands"]
    if model:
        words += ["--model", model]
    if max_turns:
        words += ["--max-turns", str(int(max_turns))]
    return words


def version_ok(version_text: str) -> bool:
    """True when `claude --version` reports a version that has every key used here."""
    digits = version_text.strip().split()[0].split(".") if version_text.strip() else []
    try:
        found = tuple(int(part) for part in digits[:3])
    except ValueError:
        return False
    return len(found) == 3 and found >= MIN_CLAUDE_CODE
