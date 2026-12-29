"""The record of what a session did with tools: the light half of calls.py.

Kept apart from the record of agent calls because the session hook imports it once per
tool call, in a new process: it must not pull in the data stack (measured on
2026-12-05: importing calls.py cost about 1.7 s per hook run; this module does not).

  decision   written before a call: allowed or blocked, and by which rule
  result     written after an allowed call: how it ended

The input is kept as a short redacted summary and a hash, never whole. Each value is
redacted before it is cut to its 80 characters: cut first, a key that straddles the cut is
too short for the redactor to know, and its start would stay in a table nobody can change.
A value that was shortened ends in three dots, redacted or not: the session judges read
them as "the record ends here, the call went on" (session/shell.py).

Reading a long value past its cut is what costs time, and the session hook waits for it
on every call. Two bounds keep it small: values past the summary's 400 characters are not
read (they are in the hash only), and of the values longer than 80 characters the first
five are read. A later long value shows as its name and the three dots alone. Five long
values that stay long fill the summary by themselves, so the second bound changes a
summary only when redaction made one of them short.

A result may name a rule too: the harness can refuse a call after the hook allowed it, and
the result then says by what the call ended (session/runner.py, `harness:permission`).

STATUS: tested with made-up keys of the listed shapes (tests/test_calls.py). A value is
read up to 4096 characters past its cut (security/redact.py, READ_PAST_CUT); a secret
longer than that, other than a private key block, would keep a tail. Redacting those 4176
characters took about 0.1 s for one value in a test on one machine (text full of dots,
which the e-mail pattern reads again from every word), and up to 0.2 s while other work
ran on it. A summary reads five such values at most: about 0.5 s for the slowest input
built for the tests (long made-up addresses, each redacted to a few characters), on the
same busy machine.
"""

from __future__ import annotations

from . import store
from .db import Database
from .hashing import canonical_json, sha256_bytes, sha256_json
from .provenance import Provenance
from .security.redact import READ_PAST_CUT, redact, sensitive_field

HOOKS = "tool:hooks"
_SUMMARY_LIMIT = 400
_VALUE_LIMIT = 80
_LONG_VALUES = 5            # how many values of one input are read past their cut
CUT = "..."                 # how a shortened value ends; session/shell.py reads it back
_SEPARATOR = "; "          # between the parts of a summary


def summarize_input(tool_input) -> tuple[str, str]:
    """A short, redacted description of a tool input, and the hash of the whole input.

    The summary is for a person reading the log; the hash tells two inputs apart. The
    whole input is never stored: it can carry text that must not be copied around.
    """
    try:
        digest = sha256_json(tool_input)
    except TypeError:
        digest = sha256_bytes(repr(tool_input).encode("utf-8"))
    if not isinstance(tool_input, dict):
        return _clean(_cut(_flat(tool_input), _SUMMARY_LIMIT), _SUMMARY_LIMIT), digest
    # size: the length of the parts once joined (the first part has no separator before it)
    parts, size, left_out, long_values = [], -len(_SEPARATOR), False, 0
    for name, value in tool_input.items():
        if size > _SUMMARY_LIMIT:
            # The summary is cut at its limit: what comes after is in the hash only, and is
            # not redacted for nothing (the hook waits for this on every call).
            left_out = True
            break
        if sensitive_field(str(name)):
            shown = "[REDACTED]"
        else:
            text = _flat(value)
            long_values += len(text) > _VALUE_LIMIT
            # Reading a long value past its cut is the costly part. Values that redaction
            # makes short do not fill the summary, so their number is bounded as well: a
            # long value after the bound is not read, and shows as cut from its start.
            not_read = len(text) > _VALUE_LIMIT and long_values > _LONG_VALUES
            shown = CUT if not_read else _cut(text, _VALUE_LIMIT)
        parts.append(f"{name}={shown}")
        size += len(parts[-1]) + len(_SEPARATOR)
    summary = _clean(_SEPARATOR.join(parts), _SUMMARY_LIMIT)
    # Both endings are the same three dots on purpose: a last value that was cut and fields that
    # were left out both mean "the record ends here", and the judges read them alike.
    if left_out and not summary.endswith(CUT):
        summary = summary[: _SUMMARY_LIMIT - len(CUT)] + CUT
    return summary, digest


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
    rule: str | None = None,
) -> str:
    """Write how an allowed tool call ended, and by which rule when one ended it."""
    return _tool_row(db, project_id=project_id, session_id=session_id, call_ref=call_ref,
                     role=role, tool=tool, tool_input=tool_input, paths=paths, run_ref=run_ref,
                     phase="result", outcome=outcome, duration_ms=duration_ms, rule=rule)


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


def _flat(value) -> str:
    """A value as one line of text."""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = canonical_json(value)
        except TypeError:
            text = repr(value)
    return " ".join(text.split())


def _cut(text: str, limit: int) -> str:
    # Redacted before it is cut, and read only a little past the cut (redact.redact_and_cut
    # does the same; here the three dots of a shortened value are kept as well).
    read = text[: limit + READ_PAST_CUT]
    shown = redact(read)[0]
    if len(read) == len(text) and len(shown) <= limit:
        return shown
    return shown[: limit - len(CUT)] + CUT


def _clean(text: str, limit: int) -> str:
    text = redact(" ".join(str(text).split()))[0]
    return text if len(text) <= limit else text[: limit - len(CUT)] + CUT
