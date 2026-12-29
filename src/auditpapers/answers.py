"""The shape of every answer a tool gives an agent.

An agent should never have to guess from an error text. Every tool answers with:

  status    ok, warning or refused
  summary   one line saying what happened
  ids       what was read or written, by kind: {"claim": ["clm_..."]}
  next      what the agent can do now (may be empty)
  data      the payload, when there is one

and a refusal also carries one more key, `refusal`:

  refusal   {cause, retry: {possible, how}, stop}
              cause  why it was refused
              retry  whether trying again can work, and how
              stop   when to stop and leave the item for the owner

The builders below are the only way a tool makes an answer, and each validates what it
built against the `tool_answer` contract: a tool that produces a malformed answer fails
in its own tests, not in front of an agent.
"""

from __future__ import annotations

from . import contracts

CONTRACT = "tool_answer"
# The `maxLength` of `summary` in tool_answer.schema.json: a longer line would not validate.
_SUMMARY_LIMIT = 300


def _one_line(text: str) -> str:
    line = " ".join(str(text).split())
    if not line:
        raise ValueError("an answer needs a summary")
    return line if len(line) <= _SUMMARY_LIMIT else line[: _SUMMARY_LIMIT - 3] + "..."


def _ids(ids: dict | None) -> dict:
    out = {}
    for kind, values in (ids or {}).items():
        values = [values] if isinstance(values, str) else list(values)
        out[str(kind)] = [str(value) for value in values]
    return out


def _answer(status: str, summary: str, ids: dict | None, next_steps, data: dict | None) -> dict:
    answer = {"status": status, "summary": _one_line(summary), "ids": _ids(ids),
              "next": [str(step) for step in (next_steps or ())]}
    if data is not None:
        answer["data"] = data
    return answer


def ok(summary: str, *, ids: dict | None = None, next_steps=(), data: dict | None = None) -> dict:
    """The tool did what was asked."""
    return contracts.validate(CONTRACT, _answer("ok", summary, ids, next_steps, data))


def warning(summary: str, *, ids: dict | None = None, next_steps=(),
            data: dict | None = None) -> dict:
    """The tool did what was asked, and the agent should know something about it."""
    return contracts.validate(CONTRACT, _answer("warning", summary, ids, next_steps, data))


def refused(summary: str, *, cause: str, stop: str, retry: str | None = None,
            ids: dict | None = None, next_steps=()) -> dict:
    """The tool did not do it.

    `retry` says how a new attempt can work; leave it out when no attempt can. `stop` says
    when the agent must give up and leave the item for the owner: it is never optional.
    """
    answer = _answer("refused", summary, ids, next_steps, None)
    answer["refusal"] = {
        "cause": str(cause),
        "retry": {"possible": True, "how": str(retry)} if retry else {"possible": False},
        "stop": str(stop),
    }
    return contracts.validate(CONTRACT, answer)


def is_answer(payload) -> bool:
    """True when the payload is a valid tool answer, whoever built it."""
    return not contracts.errors_for(CONTRACT, payload)
