"""Running one agent session from start to record.

    run_claude_session(db, home=..., project="...", role="agent:programmer",
                       prompt=..., prompt_sha256=..., workspace=..., control=..., budget=...)

does, in this order, and stops at the first step that fails:

  1. finds the program and refuses a version too old for the settings it will be given;
  2. writes the session's settings and tool-server entry outside its working copy;
  3. starts the harness under the supervisor, in the working copy, with the prompt on
     standard input and an environment reduced to what the harness needs;
  4. reads the harness's answer and keeps it, as received, beside the session files;
  5. records the calls the harness itself denied (see below);
  6. writes one `task` row saying how the session ended, whatever way it ended.

The session's tool calls are recorded while it runs, by the hook and by the tool
layer, under the same session id; the task row counts them.

Not every refusal passes through the hook. The harness applies its own permission
rules first, and a call a deny rule refuses never reaches the hook (seen in the first
real sessions, 2026-12-05: a Read in `private/` and two Writes in `.claude/` were
refused "by your permission settings" and left no record). The harness lists what it
denied in its final answer (`permission_denials`); those are recorded after the
session, as blocked decisions under the rule `harness:permission`, so that an attempt
is counted whichever layer stopped it.

STATUS: twenty-five real Claude Code sessions ran under this code on 2026-12-05
(Claude Code 2.1.337, Windows). The harness's `permission_denials` has the shape read
here (`tool_name`, `tool_use_id`, `tool_input`) and also lists the calls the hook
refused, which are skipped because they already have their record. Starting a session
with tool search off has not been tried on a real session yet.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from .. import callguard, calls, tool_log
from ..db import Database
from ..hashing import sha256_text_normalized
from ..ids import new_id
from ..providers.base import ProviderError, Usage
from ..providers.cli_adapters import (
    _QUOTA_HINTS,
    Launcher,
    _check_batch_safe,
    claude_input_tokens,
    envelope_message,
    resolve_launcher,
)
from . import files, supervisor
from .supervisor import Budget, Outcome

PROVIDER = "claude-code"
PACKAGE = "@anthropic-ai/claude-code"

# What a harness needs from the environment to start, find its login and write temporary
# files. Everything else stays behind: keys, tokens and this project's own variables. An
# API key in particular would move the session from the subscription to paid calls.
_KEEP = frozenset({
    "PATH", "PATHEXT", "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA",
    "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR",
    "COMSPEC", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "USER", "USERNAME",
    "LOGNAME", "SHELL", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME",
    "CLAUDE_CONFIG_DIR", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "OS",
})


def session_environment(base: dict | None = None, extra: dict | None = None) -> dict:
    """The environment a session starts with: an allow-list, plus what the caller adds."""
    source = os.environ if base is None else base
    kept = {name: value for name, value in source.items() if name.upper() in _KEEP}
    kept.update(extra or {})
    return kept


@dataclass(frozen=True)
class SessionResult:
    session_id: str
    task_id: str
    status: str                 # the status written to the task row
    outcome: Outcome | None     # None when the session was never started
    answer: str | None          # the harness's final text, when it finished
    tool_calls: int
    blocked_calls: int
    harness_denials: int = 0    # of the blocked calls, those the harness refused by itself

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _count(db: Database, project_id: str, session_id: str, decision: str | None = None) -> int:
    sql = ("SELECT COUNT(*) AS n FROM tool_call WHERE project_id = ? AND session_id = ? "
           "AND phase = 'decision'")
    params = [project_id, session_id]
    if decision:
        sql += " AND decision = ?"
        params.append(decision)
    return int(db.one(sql, params)["n"])


def run_claude_session(
    db: Database, *, home: Path, project: str, role: str, prompt: str, prompt_sha256: str,
    workspace: Path, control: Path, budget: Budget, contract: str = "session",
    model: str | None = None, max_turns: int | None = None, launcher: Launcher | None = None,
    cycle: str | None = None, attempt_no: int = 1, run_ref: str | None = None,
    extra_env: dict | None = None,
) -> SessionResult:
    """Run one Claude Code session for a role and record how it ended."""
    row = db.one("SELECT id FROM project WHERE name = ?", (project,))
    if row is None:
        raise ValueError(f"project '{project}' not found")
    project_id = row["id"]
    session_id = new_id("ses")
    record = {"project_id": project_id, "role": role, "provider": PROVIDER,
              "model": model or "default", "contract": contract, "prompt_sha256": prompt_sha256,
              "input_sha256": sha256_text_normalized(prompt), "run_ref": run_ref or session_id,
              "session_id": session_id, "cycle": cycle, "attempt_no": attempt_no}

    def not_started(status: str, why: str) -> SessionResult:
        task_id = calls.record_task(db, status=status, error=why, attempts=0, **record)
        return SessionResult(session_id, task_id, status, None, None, 0, 0)

    # The outer lock, before anything is started: a session is the most expensive call.
    try:
        callguard.check(db, project_id=record["project_id"], role=role, contract=contract,
                        prompt_sha256=prompt_sha256, input_sha256=record["input_sha256"],
                        run_ref=record["run_ref"], billing="subscription")
    except callguard.CallLimitReached as error:
        return not_started("blocked", f"{type(error).__name__}: {error}")

    # Tool search off: the project's tools are in the model's context from the start,
    # and need not be loaded through the harness's own search tool.
    environment = session_environment(extra={"ENABLE_TOOL_SEARCH": "false", **(extra_env or {})})
    try:
        launcher = launcher or resolve_launcher("claude", PACKAGE)
    except ProviderError as error:
        return not_started("error", f"the harness could not be started: {error}")
    # The version is asked under the same reduced environment the session will have.
    asked = supervisor.run([*launcher.argv, "--version"], env=environment,
                           budget=Budget(wall_s=60, silence_s=60))
    if not asked.ok:
        why = asked.detail or asked.stderr.strip()[:200] or asked.status
        return not_started("error", f"the harness could not be started: {why}")
    version = asked.stdout.strip()
    if not files.version_ok(version):
        needed = ".".join(str(part) for part in files.MIN_CLAUDE_CODE)
        return not_started("blocked", f"Claude Code '{version[:40]}' is older than {needed}, the "
                                      f"first version with every setting a session relies on")

    spec = files.SessionSpec(project=project, role=role, session_id=session_id,
                             workspace=Path(workspace), home=Path(home), run_ref=run_ref)
    try:
        written = files.write(spec, Path(control))
        argv = [*launcher.argv, *files.claude_arguments(written, model=model, max_turns=max_turns)]
        if launcher.batch:
            _check_batch_safe(argv)
    except (ValueError, OSError, ProviderError) as error:
        return not_started("blocked", f"the session could not be prepared: {error}")

    outcome = supervisor.run(
        argv, budget=budget, cwd=str(spec.workspace), stdin_text=prompt,
        env=environment,
        calls=lambda: _count(db, project_id, session_id))
    status, answer, usage, error = _read(outcome)
    denied = _record_harness_denials(
        db, outcome, written, project_id=project_id, session_id=session_id, role=role,
        run_ref=run_ref or session_id)
    made = _count(db, project_id, session_id)
    blocked = _count(db, project_id, session_id, "blocked")
    output = None
    if status == "ok":
        output = {"result": answer, "tool_calls": made, "blocked_calls": blocked,
                  "harness_denials": denied}
    task_id = calls.record_task(
        db, status=status, output=output, error=error, usage=usage,
        duration_ms=int(outcome.duration_s * 1000), attempts=1, **record)
    return SessionResult(session_id, task_id, status, outcome, answer, made, blocked, denied)


def _record_harness_denials(db: Database, outcome: Outcome, written: files.SessionFiles, *,
                            project_id: str, session_id: str, role: str, run_ref: str) -> int:
    """Keep the harness's answer as received, and record the calls it denied by itself."""
    try:
        envelope = json.loads(outcome.stdout)
    except json.JSONDecodeError:
        return 0
    if not isinstance(envelope, dict):
        return 0
    kept = written.settings.with_name(f"{session_id}.envelope.json")
    kept.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
    denials = envelope.get("permission_denials")
    recorded = 0
    for number, denial in enumerate(denials if isinstance(denials, list) else []):
        if not isinstance(denial, dict):
            continue
        tool = denial.get("tool_name") or denial.get("tool")
        if not isinstance(tool, str) or not tool:
            continue
        call_ref = denial.get("tool_use_id") or denial.get("id") or f"harness:{number}"
        seen = db.one("SELECT 1 AS found FROM tool_call WHERE project_id = ? AND session_id = ? "
                      "AND call_ref = ? AND phase = 'decision'",
                      (project_id, session_id, str(call_ref)))
        if seen:
            continue                       # the hook already recorded this call
        tool_input = denial.get("tool_input") or denial.get("input") or {}
        tool_log.record_tool_decision(
            db, project_id=project_id, session_id=session_id, call_ref=str(call_ref), role=role,
            tool=tool, tool_input=tool_input, decision="blocked", rule="harness:permission",
            run_ref=run_ref)
        recorded += 1
    return recorded


def _read(outcome: Outcome) -> tuple[str, str | None, Usage, str | None]:
    """Task status, final text, usage and error text for a supervised outcome."""
    if outcome.status in ("timeout", "stalled"):
        return "timeout", None, Usage(), f"{outcome.status}: {outcome.detail}"
    if outcome.status == "over_calls":
        return "blocked", None, Usage(), f"over the call limit: {outcome.detail}"
    text = (outcome.stdout + " " + outcome.stderr).lower()
    quota = any(hint in text for hint in _QUOTA_HINTS)
    if outcome.status != "completed":
        said = envelope_message(outcome.stdout)
        detail = " ".join(part for part in (outcome.detail, said) if part) \
            or outcome.stderr.strip()[:300] or outcome.status
        return ("quota" if quota else "error"), None, Usage(), detail
    try:
        envelope = json.loads(outcome.stdout)
    except json.JSONDecodeError:
        return "error", None, Usage(), "the harness did not answer with its JSON envelope"
    if not isinstance(envelope, dict):
        return "error", None, Usage(), "the harness did not answer with its JSON envelope"
    counted = envelope.get("usage") if isinstance(envelope.get("usage"), dict) else {}
    usage = Usage(claude_input_tokens(counted), int(counted.get("output_tokens", 0)))
    answer = str(envelope.get("result", ""))
    if envelope.get("is_error"):
        return ("quota" if quota else "error"), None, usage, answer[:300] or "reported an error"
    return "ok", answer, usage, None
