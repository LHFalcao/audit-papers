"""Locks against an agent being asked without end.

Every loop of the system already has a cap kept by code: attempts per call (the role's
contract), rounds of write and review (flow), attempts of a loop contract, the
conductor's retries, the steps of the graph, the time, the silence and the tool calls of
a session, and money through paid APIs (the ledger, which refuses when no ceiling is
set). Those caps are local: each bounds its own loop.

What they did not bound is the same question being asked again from outside the loop (a
batch run again, a script that calls in a cycle, a caller that swallows the error), and
the total a run or a day may consume when the provider is a subscription, where no money
is counted and the ledger has nothing to refuse. This module is that outer lock. Before
a fresh call or a session starts, three counts are read from the `task` rows:

  the same call    failed calls with the same role, contract, prompt version and input
                   inside the window: at the limit, it is not asked again until the
                   window passes or the input changes. A failed call is never served
                   from the cache, so without this a failing item is paid for every time;
  the run          fresh calls made under one run reference;
  the day          tokens the project's fresh calls consumed inside the window.

A refusal is a `CallLimitReached` (a kind of `BudgetExceeded`): the callers that already
treat a budget stop as a stop treat it the same way, and `failures.decide` never retries
or routes around it. Cached answers cost nothing and are never refused.

The defaults sit above the largest use seen so far (one run: 108 calls; one day: 386
calls and 6.2 million tokens, in the end-to-end literature test) and far below what a
runaway would do. They can be changed for one process by environment variables, read by
the code that calls the agents, never by an agent.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .db import Database
from .ledger import BudgetExceeded

FAILED = ("invalid", "timeout", "error", "quota")   # 'blocked' is a refusal, not an attempt
_ENV = {"same_call_failures": "AUDITPAPERS_MAX_SAME_CALL_FAILURES",
        "calls_per_run": "AUDITPAPERS_MAX_CALLS_PER_RUN",
        "tokens_per_day": "AUDITPAPERS_MAX_TOKENS_PER_DAY"}


class CallLimitReached(BudgetExceeded):
    """Asking again would cross a limit on calls or tokens."""


@dataclass(frozen=True)
class CallLimits:
    same_call_failures: int = 3
    calls_per_run: int = 300
    tokens_per_day: int = 10_000_000
    window_hours: int = 24

    def __post_init__(self):
        for name in ("same_call_failures", "calls_per_run", "tokens_per_day", "window_hours"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} is a whole number of at least 1: a lock cannot be switched off")


def from_environment(environment: dict | None = None) -> CallLimits:
    """The limits of this process: the defaults, or the numbers its environment gives."""
    environment = os.environ if environment is None else environment
    given = {}
    for name, variable in _ENV.items():
        text = environment.get(variable)
        if text is None or not text.strip():
            continue
        if not text.strip().isdigit():
            raise ValueError(f"{variable} is a whole number, not '{text}'")
        given[name] = int(text)
    return CallLimits(**given)


def _stamp(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def counts(db: Database, *, project_id: str, role: str, contract: str, prompt_sha256: str,
           input_sha256: str, run_ref: str | None, limits: CallLimits | None = None,
           now: datetime | None = None) -> dict:
    """What has been spent so far, for the three locks."""
    limits = limits or CallLimits()
    since = _stamp((now or datetime.now(timezone.utc)) - timedelta(hours=limits.window_hours))
    marks = ", ".join("?" for _ in FAILED)
    failed = db.one(
        "SELECT COUNT(*) AS n FROM task WHERE project_id = ? AND role = ? AND contract = ? "
        "AND prompt_sha256 = ? AND input_sha256 = ? AND mode = 'fresh' AND created_at >= ? "
        f"AND status IN ({marks})",  # nosec B608 - the marks are question marks
        (project_id, role, contract, prompt_sha256, input_sha256, since, *FAILED))
    in_run = db.one(
        "SELECT COUNT(*) AS n FROM task WHERE project_id = ? AND run_ref = ? AND mode = 'fresh' "
        "AND status != 'blocked'", (project_id, run_ref)) if run_ref else {"n": 0}
    tokens = db.one(
        "SELECT COALESCE(SUM(tokens_in + tokens_out), 0) AS n FROM task WHERE project_id = ? "
        "AND mode = 'fresh' AND created_at >= ?", (project_id, since))
    return {"same_call_failures": int(failed["n"]), "calls_in_run": int(in_run["n"]),
            "tokens_in_window": int(tokens["n"]), "since": since}


def check(db: Database, *, project_id: str, role: str, contract: str, prompt_sha256: str,
          input_sha256: str, run_ref: str | None, limits: CallLimits | None = None,
          now: datetime | None = None) -> dict:
    """Refuse a fresh call that would cross a lock. Returns the counts when it may go on."""
    limits = limits or from_environment()
    found = counts(db, project_id=project_id, role=role, contract=contract, prompt_sha256=prompt_sha256,
                   input_sha256=input_sha256, run_ref=run_ref, limits=limits, now=now)
    hours = limits.window_hours
    if found["same_call_failures"] >= limits.same_call_failures:
        raise CallLimitReached(
            f"this same call of {role} failed {found['same_call_failures']} time(s) in the last {hours} "
            f"hours (limit {limits.same_call_failures}): it is not asked again until the input changes "
            "or the window passes")
    if found["calls_in_run"] >= limits.calls_per_run:
        raise CallLimitReached(
            f"this run already made {found['calls_in_run']} agent calls (limit {limits.calls_per_run}): "
            "a run that needs more is started again on purpose, with a higher limit")
    if found["tokens_in_window"] >= limits.tokens_per_day:
        raise CallLimitReached(
            f"the project's agent calls used {found['tokens_in_window']} tokens in the last {hours} hours "
            f"(limit {limits.tokens_per_day}): nothing more is asked until the window passes or the "
            "owner raises the limit")
    return found


def already_refused(db: Database, *, project_id: str, role: str, contract: str, prompt_sha256: str,
                    input_sha256: str, run_ref: str | None) -> bool:
    """Was a refusal of this call already written in this run? One row says it; a caller that
    keeps asking does not fill the table."""
    row = db.one(
        "SELECT COUNT(*) AS n FROM task WHERE project_id = ? AND role = ? AND contract = ? "
        "AND prompt_sha256 = ? AND input_sha256 = ? AND status = 'blocked' AND run_ref IS ? "
        "AND error LIKE 'CallLimitReached:%'",
        (project_id, role, contract, prompt_sha256, input_sha256, run_ref))
    return int(row["n"]) > 0
