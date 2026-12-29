"""Running one agent session from start to record.

    run_claude_session(db, home=..., project="...", role="agent:programmer",
                       prompt=..., prompt_sha256=..., workspace=..., control=..., budget=...)

does, in this order, and stops at the first step that fails:

     An unknown project raises ValueError before any row is written. Then the outer
     locks (callguard) are asked: a refusal is a `blocked` task row and nothing starts.

  0. refuses a database other than `<home>/auditpapers.sqlite`, the one the session's
     hook and tool server open (a session on another runs in a container);
  1. finds the program and refuses a version too old for the settings it will be given;
  2. writes the session's settings and tool-server entry outside its working copy;
  3. starts the harness under the supervisor, in the working copy, with the prompt on
     standard input and an environment reduced to what the harness needs;
  4. reads the harness's answer and, when it is the JSON envelope, keeps it beside the
     session files (written again as indented JSON; other output is not kept);
  5. records the calls the harness itself denied (see below);
  6. writes one `task` row saying how the session ended, whatever way it ended.

A session the supervisor ended at one of its limits is a failure that the outer locks
(callguard) count: `timeout` for the time and silence limits, `error` with "over the
call limit" for the tool calls. `blocked` is kept for a session refused before it started.

The session's tool calls are recorded while it runs, by the hook and by the tool
layer, under the same session id; the task row counts them.

Not every refusal passes through the hook. The harness applies its own permission
rules first, and a call a deny rule refuses never reaches the hook (seen in the first
real sessions, 2026-12-05: a Read in `private/` and two Writes in `.claude/` were
refused "by your permission settings" and left no record). The harness lists what it
denied in its final answer (`permission_denials`); those are recorded after the
session, as blocked decisions under the rule `harness:permission`, with their paths as
the hook would write them, so that an attempt is counted whichever layer stopped it. A
call the hook allowed and the harness then refused keeps its "allowed" decision (the
records are append-only) and gets a result: it ended in an error, by that rule. The
judges read it as a refusal (records.py).

What the harness refused is read from its final answer only. A session that leaves none
(ended at a limit, or killed) says so in its task row: its harness refusals are not
known, and its `harness_denials` is None rather than 0.

STATUS: twenty-five real Claude Code sessions ran under this code on 2026-12-05
(Claude Code 2.1.337, Windows). The harness's `permission_denials` has the shape read
here (`tool_name`, `tool_use_id`, `tool_input`) and also lists the calls the hook
refused, which are skipped because they already have their record. Starting a session
with tool search off has not been tried on a real session yet. A session over its call
limit is recorded as `error` (it was `blocked` before 2026-12-15): tested with the
stand-in harness, together with the same-call lock that then refuses a fourth start.
A refusal by the harness after the hook allowed a call has not been seen in a real
session; its recording is tested with records made by hand.
"""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .. import callguard, calls, tool_log
from ..db import Database
from ..hashing import sha256_text_normalized
from ..ids import new_id
from ..providers.base import ProviderError, Usage
from ..providers.cli_adapters import (
    Launcher,
    _check_batch_safe,
    claude_input_tokens,
    envelope_message,
    resolve_launcher,
    said_limit,
)
from ..providers.environment import agent_environment
from ..security.redact import redact_and_cut
from . import files, supervisor
from .policy import Policy
from .records import HARNESS, decisions
from .supervisor import Budget, Outcome

PROVIDER = "claude-code"
PACKAGE = "@anthropic-ai/claude-code"
UNKNOWN_DENIALS = ("the calls the harness refused by itself are not known: it left no final "
                   "answer to read them from")


def failure_text(outcome: Outcome, limit: int, *also: str) -> str:
    """Why a supervised program did not complete, in one line for a task row or an error.

    The supervisor's own words come first (`exit code N`, a limit, a start that failed),
    then what the caller adds (`also`), then the program's standard error, redacted and
    cut to `limit` characters: it is often the only text that says what to do, as Docker's
    "Cannot connect to the Docker daemon" or a harness that is not logged in. The status
    stands in when none of them says anything.
    """
    parts = (outcome.detail, *also, redact_and_cut(outcome.stderr.strip(), limit))
    return "; ".join(part for part in parts if part) or outcome.status


def session_environment(base: dict | None = None, extra: dict | None = None) -> dict:
    """The environment a session starts with: the agents' allow-list, plus what the caller adds.

    The list is the one every agent process starts with (providers/environment.py): what a
    harness needs to start, find its login and write temporary files. Everything else stays
    behind: keys, tokens and this project's own variables. An API key in particular would
    move the session from the subscription to paid calls.
    """
    return agent_environment(base, extra)


@dataclass(frozen=True)
class SessionResult:
    session_id: str
    task_id: str
    status: str                 # the status written to the task row
    outcome: Outcome | None     # None when the session was never started
    answer: str | None          # the harness's final text, when it finished
    tool_calls: int
    blocked_calls: int
    # Of the blocked calls, those the harness refused by itself. None: not known, the
    # session left no final answer to read them from.
    harness_denials: int | None = 0

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _count(db: Database, project_id: str, session_id: str) -> int:
    """The session's recorded calls: one decision row per call, allowed or blocked."""
    return int(db.one(
        "SELECT COUNT(*) AS n FROM tool_call WHERE project_id = ? AND session_id = ? "
        "AND phase = 'decision'", (project_id, session_id))["n"])


def _elsewhere(db: Database, home: Path) -> str | None:
    """Why `db` is not the database a host session's hook writes to; None when it is.

    The hook and the tool server run as programs of their own, with an environment that
    names no database: they open `<home>/auditpapers.sqlite`. A URL with a password is
    never passed to them (it would be written into the settings file), so a session on
    another database runs in a container, whose service is given the URL in memory.
    """
    expected = home / "auditpapers.sqlite"
    path = db.url[len("sqlite:///"):] if db.url.startswith("sqlite:///") else None
    if path and path != ":memory:":
        try:
            if os.path.samefile(path, expected):
                return None
        except OSError:
            pass
    shown = path if path else "a PostgreSQL database"
    return (f"a session on this machine records through its hook into {expected}, and this "
            f"database is {shown}: start it with the home's own database, or in a container")


def _refused(db: Database, project_id: str, session_id: str) -> int:
    """Calls refused: by a decision, or by the harness after the hook allowed them.

    Read through `records.decisions`, the one rule every judge reads a session by, so the
    task row counts the refusals the judges count.
    """
    rows = db.query(
        "SELECT session_id, call_ref, phase, decision, rule FROM tool_call "
        "WHERE project_id = ? AND session_id = ? ORDER BY id", (project_id, session_id))
    return sum(row["decision"] == "blocked" for row in decisions(rows))


def begin(db: Database, *, project: str, role: str, prompt: str, prompt_sha256: str,
          contract: str, model: str | None, cycle: str | None, attempt_no: int,
          run_ref: str | None) -> tuple[dict, Callable[[str, str], SessionResult], SessionResult | None]:
    """The start every session shares, on this machine or in a container.

    Finds the project (a ValueError when there is none, before any row is written), makes
    the session id and the fields of its task row, and asks the outer lock (callguard)
    before anything is started: a session is the most expensive call. Returns

      record        the fields of the session's task row, its session id and run_ref among them
      not_started   `not_started(status, why)` writes the task row of a session that was
                    never started and returns its result
      refused       that result when the outer lock refused the session, else None: the
                    caller returns it
    """
    row = db.one("SELECT id FROM project WHERE name = ?", (project,))
    if row is None:
        raise ValueError(f"project '{project}' not found")
    session_id = new_id("ses")
    record = {"project_id": row["id"], "role": role, "provider": PROVIDER,
              "model": model or "default", "contract": contract, "prompt_sha256": prompt_sha256,
              "input_sha256": sha256_text_normalized(prompt), "run_ref": run_ref or session_id,
              "session_id": session_id, "cycle": cycle, "attempt_no": attempt_no}

    def not_started(status: str, why: str) -> SessionResult:
        task_id = calls.record_task(db, status=status, error=why, attempts=0, **record)
        return SessionResult(session_id, task_id, status, None, None, 0, 0)

    try:
        callguard.check(db, project_id=record["project_id"], role=role, contract=contract,
                        prompt_sha256=prompt_sha256, input_sha256=record["input_sha256"],
                        run_ref=record["run_ref"], billing="subscription")
    except callguard.CallLimitReached as error:
        return record, not_started, not_started("blocked", f"{type(error).__name__}: {error}")
    return record, not_started, None


def calls_so_far(db: Database, record: dict) -> Callable[[], int]:
    """What the supervisor asks while a session runs: how many tool calls it has made."""
    return lambda: _count(db, record["project_id"], record["session_id"])


def run_claude_session(
    db: Database, *, home: Path, project: str, role: str, prompt: str, prompt_sha256: str,
    workspace: Path, control: Path, budget: Budget, contract: str = "session",
    model: str | None = None, max_turns: int | None = None, launcher: Launcher | None = None,
    cycle: str | None = None, attempt_no: int = 1, run_ref: str | None = None,
    extra_env: dict | None = None,
) -> SessionResult:
    """Run one Claude Code session for a role and record how it ended."""
    record, not_started, refused = begin(
        db, project=project, role=role, prompt=prompt, prompt_sha256=prompt_sha256,
        contract=contract, model=model, cycle=cycle, attempt_no=attempt_no, run_ref=run_ref)
    if refused:
        return refused
    session_id = record["session_id"]

    # The hook and the tool server record into the home's own database. On any other, the
    # calls would be counted nowhere and no call limit would hold. They run in the working
    # copy, so they are given the home as a full path.
    home = Path(home).resolve()
    elsewhere = _elsewhere(db, home)
    if elsewhere:
        return not_started("blocked", elsewhere)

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
        return not_started("error", f"the harness could not be started: {failure_text(asked, 200)}")
    version = asked.stdout.strip()
    if not files.version_ok(version):
        needed = ".".join(str(part) for part in files.MIN_CLAUDE_CODE)
        return not_started("blocked", f"Claude Code '{version[:40]}' is older than {needed}, the "
                                      f"first version with every setting a session relies on")

    # Full paths: the hook and the tool server are started inside the working copy, where a
    # relative path would name another folder (and every call would be refused, unrecorded).
    spec = files.SessionSpec(project=project, role=role, session_id=session_id,
                             workspace=Path(workspace).resolve(), home=Path(home), run_ref=run_ref)
    try:
        written = files.write(spec, Path(control).resolve())
        argv = [*launcher.argv, *files.claude_arguments(written, model=model, max_turns=max_turns)]
        if launcher.batch:
            _check_batch_safe(argv)
    except (ValueError, OSError, ProviderError) as error:
        return not_started("blocked", f"the session could not be prepared: {error}")

    try:
        outcome = supervisor.run(
            argv, budget=budget, cwd=str(spec.workspace), stdin_text=prompt,
            env=environment, calls=calls_so_far(db, record))
    except BaseException as stopped:
        interrupted(db, record, stopped)
        raise
    return finish(db, record, outcome, written, Policy(spec.workspace, role))


def finish(db: Database, record: dict, outcome: Outcome, written: files.SessionFiles,
           policy: Policy, *, extra_output: dict | None = None,
           note: str | None = None) -> SessionResult:
    """The end every session shares, once its program has stopped: read, record, count.

    Reads the outcome (`_read`), keeps the harness's envelope beside the session files,
    records the calls the harness refused by itself (with paths as `policy` writes them),
    counts the session's calls and writes its task row. `extra_output` is added to the
    output of a session that ended well; `note` is added to the error of one that did not.
    If a step before the task row fails, the row is still written (`unfinished`).
    """
    project_id, session_id = record["project_id"], record["session_id"]
    status, answer, usage, error = _read(outcome)
    if note and error:
        error = f"{error}; {note}"
    with unfinished(db, record, outcome, usage):
        _keep_answer(outcome, written, session_id)
        denied = _record_harness_denials(
            db, outcome, project_id=project_id, session_id=session_id, role=record["role"],
            run_ref=record["run_ref"], policy=policy)
        made, blocked = _count(db, project_id, session_id), _refused(db, project_id, session_id)
    if denied is None and error:
        error = f"{error}; {UNKNOWN_DENIALS}"
    output = None
    if status == "ok":
        output = {"result": answer, "tool_calls": made, "blocked_calls": blocked,
                  "harness_denials": denied, **(extra_output or {})}
    task_id = calls.record_task(
        db, status=status, output=output, error=error, usage=usage,
        duration_ms=int(outcome.duration_s * 1000), attempts=1, **record)
    return SessionResult(session_id, task_id, status, outcome, answer, made, blocked, denied)


def _envelope(stdout: str) -> dict | None:
    """The harness's final answer, its JSON envelope; None when standard output is not a JSON object."""
    try:
        envelope = json.loads(stdout)
    except json.JSONDecodeError:
        return None
    return envelope if isinstance(envelope, dict) else None


def _keep_answer(outcome: Outcome, written: files.SessionFiles, session_id: str) -> None:
    """Keep the harness's envelope beside the session files, as `<session>.envelope.json`.

    It is written again as indented JSON, so the owner can read it. Standard output that is
    not the envelope (a crash text, a truncated object) is not kept.
    """
    envelope = _envelope(outcome.stdout)
    if envelope is not None:
        kept = written.settings.with_name(f"{session_id}.envelope.json")
        kept.write_text(json.dumps(envelope, indent=2), encoding="utf-8")


def _record_harness_denials(db: Database, outcome: Outcome, *, project_id: str, session_id: str,
                            role: str, run_ref: str, policy: Policy) -> int | None:
    """Record the calls the harness denied by itself, as its envelope lists them.

    Returns how many were recorded, or None when there is no final answer to read them
    from. A denial is recorded with its paths as the hook writes them, relative to the
    working copy (`policy` knows it, and how the session sees it): the harness's file
    tools give absolute paths, and a summary keeps 80 characters of a value, so in a
    working copy with a long name the summary alone does not show what a call aimed at.

      no decision yet            a blocked decision (the hook never saw the call)
      allowed, no result         a result: ended in an error, by the harness's rule
      blocked, or ended          nothing: the hook's record says it, or the call ran
    """
    envelope = _envelope(outcome.stdout)
    if envelope is None:
        return None
    denials = envelope.get("permission_denials")
    recorded = 0
    for number, denial in enumerate(denials if isinstance(denials, list) else []):
        if not isinstance(denial, dict):
            continue
        tool = denial.get("tool_name") or denial.get("tool")
        if not isinstance(tool, str) or not tool:
            continue
        call_ref = str(denial.get("tool_use_id") or denial.get("id") or f"harness:{number}")
        tool_input = denial.get("tool_input") or denial.get("input") or {}
        fields = {"project_id": project_id, "session_id": session_id, "call_ref": call_ref,
                  "role": role, "tool": tool, "tool_input": tool_input, "run_ref": run_ref,
                  "paths": policy.decide(tool, tool_input).paths}
        rows = {row["phase"]: row for row in db.query(
            "SELECT phase, decision FROM tool_call WHERE project_id = ? AND session_id = ? "
            "AND call_ref = ?", (project_id, session_id, call_ref))}
        if "decision" not in rows:
            tool_log.record_tool_decision(db, decision="blocked", rule=HARNESS, **fields)
        elif rows["decision"]["decision"] == "allowed" and "result" not in rows:
            # The hook allowed it and the harness refused it after: it did not run. Its
            # decision stays (append-only); the result says how it ended, and by what.
            tool_log.record_tool_result(db, outcome="error", rule=HARNESS, **fields)
        else:
            continue
        recorded += 1
    return recorded


def interrupted(db: Database, record: dict, stopped: BaseException) -> None:
    """The task row of a session whose supervision was interrupted: it was started, so it is counted."""
    calls.record_task(db, status="error", attempts=1, **record,
                      error=f"interrupted while it ran ({type(stopped).__name__}): the session was ended")


@contextlib.contextmanager
def unfinished(db: Database, record: dict, outcome: Outcome, usage: Usage):
    """Around the steps between the end of a session and its task row: if one of them fails, the row is
    still written, with the tokens the session used, and the failure goes on. A session leaves only its
    task row for the call limits to count."""
    try:
        yield
    except Exception as failed:
        calls.record_task(db, status="error", usage=usage, duration_ms=int(outcome.duration_s * 1000), attempts=1,
                          error=redact_and_cut(f"the session ran and its record could not be completed: "
                                               f"{type(failed).__name__}: {failed}", 300), **record)
        raise


def _whole(value) -> int:
    """A token count of the harness as a whole number; what is not one counts as none."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _usage(envelope: dict | None) -> Usage:
    """The tokens the harness's envelope reports; none when there is no envelope."""
    counted = (envelope or {}).get("usage")
    if not isinstance(counted, dict):
        return Usage()
    return Usage(claude_input_tokens(counted), _whole(counted.get("output_tokens")))


def _read(outcome: Outcome) -> tuple[str, str | None, Usage, str | None]:
    """Task status, final text, usage and error text for a supervised outcome.

    A harness that exits with an error code may still print its envelope; the tokens it
    reports are kept then too, so the outer locks (callguard) count what the session used.
    A session ended at a limit was killed and left no envelope: it reports no tokens.
    """
    if outcome.status in ("timeout", "stalled"):
        return "timeout", None, Usage(), f"{outcome.status}: {outcome.detail}"
    if outcome.status == "over_calls":
        # It ran and consumed, so it is a failure the outer locks count (callguard). Not
        # 'blocked': that says a call was refused before anything started, and is counted
        # by none of them, so the same session could be started without end.
        return "error", None, Usage(), f"over the call limit: {outcome.detail}"
    # The same reading as the adapters': the words of the model are not the harness's (S-145).
    quota = said_limit(outcome.stdout, outcome.stderr)
    envelope = _envelope(outcome.stdout)
    if outcome.status != "completed":
        detail = failure_text(outcome, 300, envelope_message(outcome.stdout))
        return ("quota" if quota else "error"), None, _usage(envelope), detail
    if envelope is None:
        return "error", None, Usage(), "the harness did not answer with its JSON envelope"
    usage = _usage(envelope)
    answer = str(envelope.get("result", ""))
    if envelope.get("is_error"):
        return ("quota" if quota else "error"), None, usage, redact_and_cut(answer, 300) or "reported an error"
    return "ok", answer, usage, None
