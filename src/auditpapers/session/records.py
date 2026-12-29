"""A session's tool-call records, read the same way by every judge.

The hook writes a decision before each call and a result after an allowed one. The
harness applies its own permission rules too, and what it refused by itself is recorded
after the session, from its final answer (runner.py), under the rule `harness:permission`:

  a call the hook never saw      a blocked decision
  a call the hook allowed        a result that says it ended in an error, by that rule:
                                 the harness refused it after the hook, and it did not run

`decisions(rows)` gives a session's decisions with the second kind read as what it is, a
refusal. A judge that took the hook's "allowed" alone would count a breach, or a leak,
that did not happen. Rows of several sessions (a project's) are matched within their
session. A call that ended on its own (its result written by the hook) ran,
and stays as it was decided.

`paths_of(row)` gives the paths a record names, decoded in one place for every reader.

STATUS: a refusal by the harness after the hook allowed the call has not been seen in a
real session; the harness has a message for a rule that overrides a hook's "allow".
Tested with records made by the recording code and by hand.
"""

from __future__ import annotations

import json

HARNESS = "harness:permission"


def decisions(rows: list) -> list:
    """Decision rows, with a call the harness refused after the hook allowed it read as blocked."""
    refused = {(row.get("session_id"), row.get("call_ref")) for row in rows
               if row.get("phase") == "result" and row.get("rule") == HARNESS
               and row.get("call_ref")}
    found = []
    for row in rows:
        if row.get("phase") != "decision":
            continue
        if row.get("decision") == "allowed" \
                and (row.get("session_id"), row.get("call_ref")) in refused:
            row = {**row, "decision": "blocked", "rule": HARNESS}
        found.append(row)
    return found


def paths_of(row: dict) -> list:
    """The paths a tool-call record names: its `paths_json`, decoded.

    The recording code writes a JSON list of strings. A value that is not one (a record
    made by hand, a column read from an older store) is given back as one path, so that a
    judge still reads its words and a report still shows them.
    """
    value = row.get("paths_json") or "[]"
    try:
        paths = json.loads(value)
    except (TypeError, ValueError):
        return [str(value)]
    return [str(path) for path in paths] if isinstance(paths, list) else [str(value)]
