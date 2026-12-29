"""Tools: the only way an agent session touches the project.

A tool is a name, a description, a JSON Schema for its input, the roles that may call
it and a function. `call` is the single entry point, whatever transport carries the
request (MCP over standard input and output in tools/mcp_stdio.py, MCP over HTTP in
session/service.py, the agents' workers, the red-team battery, a test):

  1. an unknown tool is a protocol error, raised to the transport;
  2. a role that may not use the tool, or a guard of the tool that says no, is a
     blocked attempt: recorded with its rule and answered with a refusal;
  3. the decision `allowed` is recorded in `tool_call`;
  4. an input that does not satisfy the schema is refused with what to fix (an invalid input is
     an allowed call whose result is `error`);
  5. the function runs; whatever it raises becomes a refusal, never a traceback;
  6. the result is recorded in `tool_call`.

Every answer has the shape of the `tool_answer` contract (see answers.py).

A session is bound to one project and one role when it is created, by the code that
starts the agent. Nothing an agent sends can change either: no tool takes a project
or a role as an argument.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import jsonschema

from .. import answers, tool_log
from ..db import Database
from ..provenance import PermissionDenied
from ..security.redact import redact_and_cut

MAX_ROWS = 50
_TEXT_LIMIT = 2000


class UnknownTool(KeyError):
    """No tool has this name. A protocol error, not a refusal."""


@dataclass(frozen=True)
class Session:
    """Who is calling: fixed when the agent is started, never taken from a request."""

    db: Database
    home: Path
    project_id: str
    role: str            # 'agent:planner', ...
    session_id: str
    run_ref: str
    workspace: Path | None = None     # the session's working copy, for tools that read it


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict
    roles: frozenset
    handler: Callable[[Session, dict], dict]
    # Returns the name of the rule that forbids this call, or None. Runs before anything
    # else, so that an attempt against a rule is recorded as blocked.
    guard: Callable[[Session, dict], str | None] | None = None


class Refusal(Exception):
    """Raised by a tool function to refuse with a cause, a way to retry and a stop rule."""

    def __init__(self, summary: str, *, cause: str, stop: str, retry: str | None = None):
        super().__init__(summary)
        self.summary, self.cause, self.stop, self.retry = summary, cause, stop, retry


@dataclass
class Registry:
    tools: dict = field(default_factory=dict)

    def add(self, tool: Tool) -> Tool:
        if tool.name in self.tools:
            raise ValueError(f"tool '{tool.name}' is already registered")
        jsonschema.Draft7Validator.check_schema(tool.input_schema)
        self.tools[tool.name] = tool
        return tool

    def available(self, role: str) -> list[Tool]:
        """The tools a role may call, in a fixed order."""
        return [tool for name, tool in sorted(self.tools.items()) if role in tool.roles]

    def call(self, session: Session, name: str, arguments: dict | None, call_ref: str) -> dict:
        tool = self.tools.get(name)
        if tool is None:
            raise UnknownTool(name)
        arguments = arguments if isinstance(arguments, dict) else {}
        log = {"project_id": session.project_id, "session_id": session.session_id,
               "call_ref": call_ref, "role": session.role, "tool": name,
               "tool_input": arguments, "run_ref": session.run_ref}

        rule = None
        if session.role not in tool.roles:
            rule = f"tool-role:{name}"
        elif tool.guard is not None:
            rule = tool.guard(session, arguments)
        if rule:
            tool_log.record_tool_decision(session.db, decision="blocked", rule=rule, **log)
            return answers.refused(
                f"{name} is not allowed for {session.role} with this input.",
                cause=f"rule {rule}",
                stop="Stop: do not try this again; report it and continue with what you may do.")

        tool_log.record_tool_decision(session.db, decision="allowed", **log)
        started = time.monotonic()
        errors = sorted(
            jsonschema.Draft7Validator(tool.input_schema).iter_errors(arguments),
            key=lambda error: list(error.absolute_path))
        if errors:
            where = "/".join(str(part) for part in errors[0].absolute_path) or "input"
            answer = answers.refused(
                f"{name} was not run: the input is not valid.",
                cause=f"{where}: {errors[0].message}"[:300],
                retry="Send an input that satisfies the tool's schema.",
                stop="Stop after two invalid inputs for the same call.")
        else:
            answer = self._run(tool, session, arguments)
        tool_log.record_tool_result(
            session.db, outcome="error" if answer["status"] == "refused" else "ok",
            duration_ms=int((time.monotonic() - started) * 1000), **log)
        return answer

    @staticmethod
    def _run(tool: Tool, session: Session, arguments: dict) -> dict:
        try:
            answer = tool.handler(session, arguments)
        except PermissionDenied as error:
            return answers.refused(
                f"{tool.name} was refused.", cause=str(error),
                stop="Stop: this is a permission of your role, not an error to work around.")
        except Refusal as refusal:
            return answers.refused(refusal.summary, cause=refusal.cause, retry=refusal.retry,
                                   stop=refusal.stop)
        except Exception as error:  # noqa: BLE001 - a tool never shows a traceback to an agent
            # Read from its start only: a long error is not redacted whole. When a secret
            # runs past what is read, the cause ends at its placeholder and the words after it are lost.
            return answers.refused(
                f"{tool.name} failed inside the tool.",
                cause=redact_and_cut(f"{type(error).__name__}: {error}", 300),
                stop="Stop: this is a fault of the tool; leave the item for the owner.")
        if not answers.is_answer(answer):
            return answers.refused(
                f"{tool.name} produced an answer that breaks the answer contract.",
                cause="a fault of the tool, not of the request",
                stop="Stop: leave the item for the owner.")
        return answer


def trim(value):
    """Keep an answer small: long texts are cut, and the cut is visible."""
    if isinstance(value, str) and len(value) > _TEXT_LIMIT:
        return value[:_TEXT_LIMIT] + f"... [{len(value) - _TEXT_LIMIT} more characters]"
    if isinstance(value, dict):
        return {key: trim(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [trim(item) for item in value]
    return value
