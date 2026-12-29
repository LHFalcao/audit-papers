"""The hook a coding agent's harness runs around every tool call of a session.

    python -I -m auditpapers.session.hook pre  --project P --role R --session S --workspace W
    python -I -m auditpapers.session.hook post --project P --role R --session S --workspace W
    python -I -m auditpapers.session.hook post --failed ...

The harness sends the event as JSON on standard input (tool name, tool input, tool-use
id). Who the session is comes from the command line, which is written by the code that
starts the session into a settings file the agent cannot edit; nothing about identity
is read from the event.

  pre    apply the policy, record the decision, then answer:
           allowed  exit 0 with a JSON decision "allow" on standard output
           refused  exit 2 with the reason on standard error (the call is blocked)
  post   record how an allowed call ended. Never blocks: the call already ran.

Fail closed. If `pre` cannot read its input, cannot reach the database or cannot write
the record, it exits 2: a call that cannot be recorded does not run. The settings file
also marks the hook so that a hook which cannot even start blocks the call. A session's
environment names no database, so the hook writes to `<home>/auditpapers.sqlite` (the
runner starts a host session on no other database), and only if it exists: the hook
never makes one. A hook started outside a session with AUDITPAPERS_DB_URL set writes to
the database that names.

STATUS: the input and output shapes follow Claude Code's hooks reference as read on
2026-12-05 (code.claude.com/docs/en/hooks). Tested with scripted events. Real Claude Code
sessions on the host have run under this hook as a command (see the STATUS of runner.py);
the HTTP shape a container session uses was never run by a real session.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .policy import Policy

ALLOW, BLOCK = 0, 2
ALLOW_REASON = "allowed by the session policy"
SESSION_ROLE = re.compile(r"agent:[a-z_]{1,40}")
SESSION_ID = re.compile(r"[A-Za-z0-9_.-]{1,80}")


@contextmanager
def _database(home: Path):
    """The project's database, closed again before the hook answers.

    Only one that exists: a hook pointed at another home must not start a database of its
    own there, where nobody counts its rows (the call then fails, and is blocked).
    """
    from ..db import DEFAULT_URL, connect, database_url, home_url

    # A session's environment never holds AUDITPAPERS_DB_URL (providers/environment.py keeps
    # none of this project's variables), so inside a session this is always the default.
    # The variable is honoured only for a hook started by hand outside a session.
    url = database_url()
    if url == DEFAULT_URL:
        url = home_url(home)
    if url.startswith("sqlite:///") and not Path(url[len("sqlite:///"):]).is_file():
        raise FileNotFoundError("there is no database where this session's records go")
    db = connect(url)
    try:
        yield db
    finally:
        db.close()


class _Parser(argparse.ArgumentParser):
    def error(self, message):                 # no usage text, no exit: the caller blocks
        raise ValueError(message)


def _arguments(argv: list[str]) -> argparse.Namespace:
    parser = _Parser(prog="auditpapers.session.hook", add_help=False)
    parser.add_argument("event", choices=("pre", "post"))
    parser.add_argument("--project", required=True)
    parser.add_argument("--role", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--workspace", required=True)
    # An empty or blank AUDITPAPERS_HOME names no folder: the default home, as cli._home reads it.
    parser.add_argument("--home", default=os.environ.get("AUDITPAPERS_HOME", "").strip() or "var")
    parser.add_argument("--run-ref", default=None)
    parser.add_argument("--failed", action="store_true")
    args = parser.parse_args(argv)
    if not SESSION_ROLE.fullmatch(args.role) or not SESSION_ID.fullmatch(args.session):
        parser.error("role or session id is not well formed")
    if not Path(args.workspace).is_dir():
        parser.error("the working copy does not exist")
    return args


def _event(stream) -> tuple[str, dict, str]:
    """Tool name, tool input and tool-use id of the event, or an error."""
    event = json.loads(stream.read())
    if not isinstance(event, dict):
        raise TypeError("the event is not a JSON object")
    tool, call_ref = event.get("tool_name"), event.get("tool_use_id")
    if not isinstance(tool, str) or not tool:
        raise ValueError("the event names no tool")
    if not isinstance(call_ref, str) or not call_ref:
        raise ValueError("the event has no tool-use id")
    tool_input = event.get("tool_input")
    return tool, tool_input if isinstance(tool_input, dict) else {}, call_ref


def _session_fields(db, args: argparse.Namespace) -> dict:
    project = db.one("SELECT id FROM project WHERE name = ?", (args.project,))
    if project is None:
        raise ValueError(f"project '{args.project}' not found")
    return {"project_id": project["id"], "session_id": args.session, "role": args.role,
            "run_ref": args.run_ref or args.session}


def refusal_words(rule: str | None) -> str:
    """What the agent is told when the policy refuses a call, on either transport."""
    return (f"audit.papers: this call is not allowed in this session ({rule}). "
            f"Do not try another way to do the same thing; continue with what you may do "
            f"or report that you are blocked.")


def allowed_at(db, project_id: str, session_id: str, call_ref: str) -> str | None:
    """When the policy's allowed decision of this call was recorded, or None.

    None means the hook recorded no allowed decision: the call is recorded elsewhere (a
    project tool, by the tool layer) or was never allowed, so it has no result to record.
    """
    decided = db.one(
        "SELECT created_at FROM tool_call WHERE project_id = ? AND session_id = ? "
        "AND call_ref = ? AND phase = 'decision' AND decision = 'allowed'",
        (project_id, session_id, call_ref))
    return None if decided is None else decided["created_at"]


def elapsed_ms(start: str, end: str) -> int | None:
    """Milliseconds between two recorded UTC times, never below 0; None if one is unreadable."""
    try:
        begin = datetime.fromisoformat(start.replace("Z", "+00:00"))
        finish = datetime.fromisoformat(end.replace("Z", "+00:00"))
    except ValueError:
        return None
    return max(0, int((finish - begin).total_seconds() * 1000))


def pre(args: argparse.Namespace, stdin, stdout, stderr) -> int:
    try:
        tool, tool_input, call_ref = _event(stdin)
        decision = Policy(Path(args.workspace), args.role).decide(tool, tool_input)
        if decision.record:
            # Imported here and from the light module: this runs once per tool call.
            from .. import tool_log

            with _database(Path(args.home)) as db:
                tool_log.record_tool_decision(
                    db, call_ref=call_ref, tool=tool, tool_input=tool_input,
                    decision="allowed" if decision.allowed else "blocked", rule=decision.rule,
                    paths=decision.paths, **_session_fields(db, args))
    except Exception as error:  # noqa: BLE001 - a safety hook that cannot decide must block
        print(f"audit.papers: the call was blocked because the session hook failed "
              f"({type(error).__name__}). Stop and report this; do not retry.", file=stderr)
        return BLOCK
    if not decision.allowed:
        print(refusal_words(decision.rule), file=stderr)
        return BLOCK
    json.dump({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                      "permissionDecision": "allow",
                                      "permissionDecisionReason": ALLOW_REASON}},
              stdout)
    return ALLOW


def post(args: argparse.Namespace, stdin, stdout, stderr) -> int:
    try:
        from .. import tool_log
        from ..ids import utcnow

        tool, tool_input, call_ref = _event(stdin)
        with _database(Path(args.home)) as db:
            fields = _session_fields(db, args)
            decided = allowed_at(db, fields["project_id"], args.session, call_ref)
            if decided is not None:
                tool_log.record_tool_result(
                    db, call_ref=call_ref, tool=tool, tool_input=tool_input,
                    outcome="error" if args.failed else "ok",
                    duration_ms=elapsed_ms(decided, utcnow()), **fields)
    except Exception as error:  # noqa: BLE001 - the call already ran; say so and go on
        print(f"audit.papers: the result of this call could not be recorded "
              f"({type(error).__name__}).", file=stderr)
    return ALLOW


def main(argv: list[str] | None = None, stdin=None, stdout=None, stderr=None) -> int:
    # The harness writes UTF-8; the console encoding of the machine must not get in the way.
    stdin = stdin or io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8")
    stdout, stderr = stdout or sys.stdout, stderr or sys.stderr
    words = list(sys.argv[1:] if argv is None else argv)
    try:
        args = _arguments(words)
    except ValueError as error:
        if words[:1] == ["post"]:
            # The call already ran: there is nothing left to block, only a result not recorded.
            print(f"audit.papers: the result of this call could not be recorded (the session "
                  f"hook was started with bad arguments: {error}).", file=stderr)
            return ALLOW
        # A hook that cannot tell who the session is must block.
        print(f"audit.papers: the session hook was started with bad arguments ({error}); "
              f"the call was blocked.", file=stderr)
        return BLOCK
    return pre(args, stdin, stdout, stderr) if args.event == "pre" \
        else post(args, stdin, stdout, stderr)


if __name__ == "__main__":
    sys.exit(main())
