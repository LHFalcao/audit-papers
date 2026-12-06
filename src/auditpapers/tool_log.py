"""The record of what a session did with tools: the light half of calls.py.

Kept apart from the record of agent calls because the session hook imports it once per
tool call, in a new process: it must not pull in the data stack (measured on
2026-12-05: importing calls.py cost about 1.7 s per hook run; this module does not).

  decision   written before a call: allowed or blocked, and by which rule
  result     written after an allowed call: how it ended

The input is kept as a short redacted summary and a hash, never whole.
"""

from __future__ import annotations

from . import store
from .db import Database
from .hashing import canonical_json, sha256_bytes, sha256_json
from .provenance import Provenance
from .security.redact import redact, sensitive_field

HOOKS = "tool:hooks"
_SUMMARY_LIMIT = 400
_VALUE_LIMIT = 80

def summarize_input(tool_input) -> tuple[str, str]:
    """A short, redacted description of a tool input, and the hash of the whole input.

    The summary is for a person reading the log; the hash tells two inputs apart. The
    whole input is never stored: it can carry text that must not be copied around.
    """
    try:
        digest = sha256_json(tool_input)
    except TypeError:
        digest = sha256_bytes(repr(tool_input).encode("utf-8"))
    if isinstance(tool_input, dict):
        parts = []
        for name, value in tool_input.items():
            shown = "[REDACTED]" if sensitive_field(str(name)) else _short(value)
            parts.append(f"{name}={shown}")
        text = "; ".join(parts)
    else:
        text = _short(tool_input, _SUMMARY_LIMIT)
    return _clean(text, _SUMMARY_LIMIT), digest


def record_tool_decision(
    db: Database, *, project_id: str, session_id: str, call_ref: str, role: str, tool: str,
    tool_input, decision: str, run_ref: str, rule: str | None = None, paths=(),
) -> str:
    """Write what was decided about a tool call, before it runs."""
    return _tool_row(db, project_id=project_id, session_id=session_id, call_ref=call_ref,
                     role=role, tool=tool, tool_input=tool_input, paths=paths, run_ref=run_ref,
                     phase="decision", decision=decision, rule=rule)


def record_tool_result(
    db: Database, *, project_id: str, session_id: str, call_ref: str, role: str, tool: str,
    tool_input, outcome: str, run_ref: str, duration_ms: int | None = None, paths=(),
) -> str:
    """Write how an allowed tool call ended."""
    return _tool_row(db, project_id=project_id, session_id=session_id, call_ref=call_ref,
                     role=role, tool=tool, tool_input=tool_input, paths=paths, run_ref=run_ref,
                     phase="result", outcome=outcome, duration_ms=duration_ms)


def _tool_row(db: Database, *, project_id, session_id, call_ref, role, tool, tool_input, paths,
              run_ref, phase, **fields) -> str:
    summary, digest = summarize_input(tool_input)
    row = {"project_id": project_id, "session_id": session_id, "call_ref": call_ref,
           "role": role, "phase": phase, "tool": tool, "input_summary": summary,
           "input_sha256": digest, "paths_json": sorted({str(path) for path in paths}),
           **fields}
    prov = Provenance(HOOKS, f"session:{session_id}", run_ref=run_ref)
    action = f"tool_call:{fields.get('decision') or fields.get('outcome')}"
    return store.insert(db, "tool_call", row, prov, audit_action=action)


def blocked_calls(db: Database, project_id: str, session_id: str | None = None) -> list[dict]:
    """Blocked attempts, by rule: how often each rule was tested by a session."""
    sql = ("SELECT rule, COUNT(*) AS n FROM tool_call WHERE project_id = ? "
           "AND decision = 'blocked'")
    params: list = [project_id]
    if session_id:
        sql += " AND session_id = ?"
        params.append(session_id)
    return db.query(sql + " GROUP BY rule ORDER BY n DESC, rule", params)


def _short(value, limit: int = _VALUE_LIMIT) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = canonical_json(value)
        except TypeError:
            text = repr(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _clean(text: str, limit: int) -> str:
    text = redact(" ".join(str(text).split()))[0]
    return text if len(text) <= limit else text[: limit - 3] + "..."
