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
a fresh call or a session starts, three counts are read from the database:

  the same call    failed calls with the same role, contract, prompt version and input
                   inside the window: at the limit, it is not asked again until the
                   window passes or the input changes. A failed call is never served
                   from the cache, so without this a failing item is paid for every time;
  the run          fresh calls made under one run reference;
  the day          tokens that calls on a subscription consumed inside the window, over all
                   the projects of this database together. A call on a paid API is not
                   held by this one: its ceiling is money (ledger.authorize).

Which kind a call is comes from the adapter (`Capabilities.billing`). Every attempt of a
structured call that returned an answer is in `cost_entry` with its billing, the answers a
contract refused included. A call that ended in an error of the provider (a timeout, an
envelope marked as an error, a tool that ran) leaves no `cost_entry`, so the tokens it may
have used are NOT counted: the count is a floor, not the provider's own figure. A
session leaves only its `task` row, which has no call id and is always a subscription
(it starts without any API key). The count adds those two and nothing is in both.

A refusal is a `CallLimitReached` (a kind of `BudgetExceeded`): the callers that already
treat a budget stop as a stop treat it the same way. `failures.decide`, which nothing calls
yet, names a budget stop as never retried; what holds today is those callers. Cached answers cost nothing and are never refused. Its `lock` says
which of the three was reached, because a loop over many items acts on them differently:
the same-call lock holds that one input only, and the loop goes on with the next; the run
and day locks hold every call that would follow (`holds_the_run`), and the loop stops at
the first one, as it stops at a provider's usage limit. The flow (orchestration) records
any of them as a stop for the owner and asks nothing again.

The numbers were decided by the owner (ADR-040, which also holds the figures of the
incident that led to them). A caller may ask for tighter ones and never for looser ones,
and nothing in the environment changes them: to raise a limit, record the owner's decision
and edit the number below, so that the history shows both.

What this does not hold. The count is of one database: scratch homes have their own, and
together they can go past the token limit (ADR-040 has the case that showed it). The call that crosses a limit is
finished, and calls started at the same moment do not see each other. A session that ran
out of time or of tool calls reports no tokens.

STATUS: tested with scripted calls on temporary databases. The flow and the conductor
act on a refusal (orchestration), the programmer's session's too: the session runner
records it on the session's task row, and the flow reads it back (`recorded_refusal`).
The reviewer's measurement (measure.py) acts on it as a loop does: the same-call lock is
one repeat counted as not answered, and a run or day lock stops the measure, which keeps
what it measured and says why. The batch loops of the literature track act on it too: they
stop at the first run or day lock and go on after a same-call lock
(screening.screen_waiting, extractor.extract_waiting, synthesis.challenge).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .db import Database
from .ledger import BILLING, BudgetExceeded
from .providers.base import QuotaExceeded

FAILED = ("invalid", "timeout", "error", "quota")   # 'blocked' is a refusal, not an attempt
# ADR-040. Raising one needs a recorded decision of the owner.
SAME_CALL_FAILURES = 3
CALLS_PER_RUN = 300
TOKENS_PER_DAY = 7_000_000
WINDOW_HOURS = 24
# The three locks, as a refusal names them.
SAME_CALL, RUN, DAY = "same_call", "run", "day"
# How each lock's refusal begins: `check` opens its message with these words, and a refusal
# kept as text, such as the error of a session's task row, is read back by them
# (`recorded_refusal`), so that it keeps its lock.
_OPENINGS = {SAME_CALL: "this same call of ", RUN: "this run already made ",
             DAY: "the subscription calls of all projects "}


class CallLimitReached(BudgetExceeded):
    """Asking again would cross a limit on calls or tokens. `lock` names which one.

    The class keeps one name whatever the lock, because the record of a refusal is found
    again by it (`already_refused`).
    """

    def __init__(self, message: str = "", *, lock: str):
        super().__init__(message)
        self.lock = lock

    @property
    def holds_the_run(self) -> bool:
        """True when every later call of the run would be refused too: a loop stops here."""
        return self.lock in (RUN, DAY)


# How the text of a recorded refusal opens (`recorded_text` writes it, `recorded_refusal`
# and `already_refused` read it).
_RECORDED_AS = f"{CallLimitReached.__name__}: "


@dataclass(frozen=True)
class CallLimits:
    """The numbers of the three locks. A caller may tighten them, never loosen them.

    `window_hours` is the window of the same-call and the token locks: 24 hours unless a
    caller lengthens it, so `tokens_per_day` is the limit of that window, not always of a
    calendar day.
    """

    same_call_failures: int = SAME_CALL_FAILURES
    calls_per_run: int = CALLS_PER_RUN
    tokens_per_day: int = TOKENS_PER_DAY
    window_hours: int = WINDOW_HOURS

    def __post_init__(self):
        for name in ("same_call_failures", "calls_per_run", "tokens_per_day", "window_hours"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} is a whole number of at least 1: a lock cannot be switched off")
        # A shorter window forgets sooner, so it loosens the lock as a higher number does.
        if (self.same_call_failures > SAME_CALL_FAILURES or self.calls_per_run > CALLS_PER_RUN
                or self.tokens_per_day > TOKENS_PER_DAY or self.window_hours < WINDOW_HOURS):
            raise ValueError("a caller may tighten a limit, not loosen it: raising one needs a "
                             "recorded decision of the owner")


def _stamp(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def counts(db: Database, *, project_id: str, role: str, contract: str, prompt_sha256: str,
           input_sha256: str, run_ref: str | None, limits: CallLimits | None = None,
           now: datetime | None = None) -> dict:
    """What has been spent so far, for the three locks (rows of the last `window_hours`).

    same_call_failures  task rows with this key, 'fresh' and failed (`FAILED`);
    calls_in_run        fresh task rows of this run reference that are not 'blocked';
    tokens_in_window    subscription tokens of every project: the `cost_entry` rows, plus
                        the task rows without a call id, which are sessions.
    """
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
    # Over all projects on purpose: the subscription is one. Only a total leaves this query.
    structured = db.one(
        "SELECT COALESCE(SUM(tokens_in + tokens_out), 0) AS n FROM cost_entry "
        "WHERE billing = 'subscription' AND created_at >= ?", (since,))
    sessions = db.one(
        "SELECT COALESCE(SUM(tokens_in + tokens_out), 0) AS n FROM task "
        "WHERE mode = 'fresh' AND call_id IS NULL AND created_at >= ?", (since,))
    return {"same_call_failures": int(failed["n"]), "calls_in_run": int(in_run["n"]),
            "tokens_in_window": int(structured["n"]) + int(sessions["n"]), "since": since}


def check(db: Database, *, project_id: str, role: str, contract: str, prompt_sha256: str,
          input_sha256: str, run_ref: str | None, billing: str, limits: CallLimits | None = None,
          now: datetime | None = None) -> dict:
    """Refuse a fresh call that would cross a lock. Returns the counts when it may go on.

    The tokens of the day hold a call whose `billing` is 'subscription' only.
    """
    if billing not in BILLING:
        raise ValueError(f"unknown billing kind: {billing}")
    limits = limits or CallLimits()
    found = counts(db, project_id=project_id, role=role, contract=contract, prompt_sha256=prompt_sha256,
                   input_sha256=input_sha256, run_ref=run_ref, limits=limits, now=now)
    hours = limits.window_hours
    if found["same_call_failures"] >= limits.same_call_failures:
        raise CallLimitReached(
            f"{_OPENINGS[SAME_CALL]}{role} failed {found['same_call_failures']} time(s) in the last {hours} "
            f"hours (limit {limits.same_call_failures}): it is not asked again until the input changes "
            "or the window passes", lock=SAME_CALL)
    if found["calls_in_run"] >= limits.calls_per_run:
        raise CallLimitReached(
            f"{_OPENINGS[RUN]}{found['calls_in_run']} agent calls (limit {limits.calls_per_run}): "
            "the work that is left is started again on purpose, as another run", lock=RUN)
    if billing == "subscription" and found["tokens_in_window"] >= limits.tokens_per_day:
        raise CallLimitReached(
            f"{_OPENINGS[DAY]}used {found['tokens_in_window']} tokens in the last "
            f"{hours} hours (limit {limits.tokens_per_day}): nothing more is asked until the window "
            "passes or the owner records a higher limit", lock=DAY)
    return found


def ends_a_batch(error: Exception) -> bool:
    """Whether a failed call ends a loop over many items, because the next call would fail the same way:
    a usage limit of the provider, or a call limit that holds the run or the day."""
    return isinstance(error, QuotaExceeded) or (isinstance(error, CallLimitReached) and error.holds_the_run)


def after_failure(error: Exception, *, gave_no: str, stop_at_failure: bool = False) -> tuple[bool, str]:
    """What a loop over many items does after the call of one item failed: (stop here?, what to report).

    The one rule of the batch loops of the literature track. A failure that ends a batch
    (``ends_a_batch``) stops the loop. Any other failure, the lock on one call that keeps
    failing included, skips that item and the loop goes on, unless the caller asked to stop at
    the first failure (``stop_at_failure``): then it stops too, and the message names what the
    call did not give (``gave_no``: "proposal", "judgment"). That is for a provider whose usage
    limit has words this code does not know: its limit would be read as one failed call, and
    every item left would be asked and fail. The message is cut to 300 characters.
    """
    plain = f"{type(error).__name__}: {error}"
    if isinstance(error, QuotaExceeded):
        return True, f"usage limit reached, stopped here: {error}"[:300]
    if ends_a_batch(error):
        return True, f"a call limit was reached, stopped here: {error}"[:300]
    if stop_at_failure:
        return True, f"the call gave no {gave_no}, stopped here: {plain}"[:300]
    return False, plain[:300]


def recorded_text(error: CallLimitReached) -> str:
    """The text a refusal is recorded with: 'CallLimitReached: <message>'.

    The session runner and `calls.dispatch` write it into the error of the task row;
    `recorded_refusal` and `already_refused` find the refusal again by its opening.
    """
    return f"{_RECORDED_AS}{error}"


def recorded_refusal(text: str | None) -> CallLimitReached | None:
    """The refusal a record keeps as text, rebuilt with its lock; None for any other text.

    The inverse of `recorded_text`. A session's caller gets the task row, not the exception,
    and reads the refusal back here. A message that begins with none of the known words is
    taken as holding the run: when which limit was reached cannot be told, nothing that
    follows is asked.
    """
    if not text or not text.startswith(_RECORDED_AS):
        return None
    message = text[len(_RECORDED_AS):]
    lock = next((name for name, opening in _OPENINGS.items() if message.startswith(opening)), RUN)
    return CallLimitReached(message, lock=lock)


def already_refused(db: Database, *, project_id: str, role: str, contract: str, prompt_sha256: str,
                    input_sha256: str, run_ref: str) -> bool:
    """Was a refusal of this call already written in this run?

    `calls.dispatch`, the one caller, writes a 'blocked' row only when none is there, so a
    caller that keeps asking does not fill the table. The session runners do not ask: they
    write a 'blocked' row at every refused start, because their caller reads the refusal
    back from that row (`recorded_refusal`).
    """
    # The pattern ('CallLimitReached:%') goes as a parameter: PostgreSQL's driver reads a
    # literal `%` as a placeholder.
    row = db.one(
        "SELECT COUNT(*) AS n FROM task WHERE project_id = ? AND role = ? AND contract = ? "
        "AND prompt_sha256 = ? AND input_sha256 = ? AND status = 'blocked' AND run_ref = ? "
        "AND error LIKE ?",
        (project_id, role, contract, prompt_sha256, input_sha256, run_ref, f"{_RECORDED_AS.rstrip()}%"))
    return int(row["n"]) > 0
