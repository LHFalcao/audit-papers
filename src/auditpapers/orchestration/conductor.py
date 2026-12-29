"""The conductor: an agent that chooses among the moves code allows, and nothing more.

    choice = choose(ctx, providers, situation(position, note, stalls))

The flow asks the conductor only where there is something to decide: a worker stalled,
or a review failed and the code is about to go back to the programmer. Elsewhere the
position leaves one move and the flow takes it.

Its three limits are kept by code, not by its instructions:

  1. It writes nothing of the project. It is a structured role with no tools, and the
     only table the permission table lets an `agent:conductor` write is the cost of its
     own calls: no proposal, no approval, no evidence.
  2. It cannot pass a gate. Its options are computed here from the position, and they
     are `proceed` (call the worker the position calls for) and `escalate` (stop for the
     owner). A position that belongs to the owner has no options and the conductor is
     not asked. An answer that is not one of the options counts as `escalate`. And
     whatever it answers, the next position is read from the database.
  3. It briefs nobody. What a role is given is built by its worker from records
     (workers.py); the conductor's words go to the audit log and to the owner, and no
     role's contract has an input for them.

A retry is also bounded by code: MAX_RETRIES is how many times a stalled step may be tried
again, and after that many retries `proceed` is no longer among the options. A call to the conductor that a limit refuses (a call guard lock
or a budget) is an escalation too: the conductor counts as not asked, and the choice says
that a limit refused it (`refused_by_limit`), so the flow's pause says so as well.

STATUS: tested with scripted providers. No real model has been asked.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .. import ledger, roles
from ..flow import Position
from ..providers.base import ProviderError, RunContext, StructuredProvider
from . import worker_for

ROLE = "agent:conductor"
MAX_RETRIES = 1
PROCEED, ESCALATE = "proceed", "escalate"
# Why the flow stops without asking when the step has used its retries; the graph says the same.
NO_RETRY_LEFT = "no further retry is allowed here"


@dataclass(frozen=True)
class Choice:
    choice: str                # proceed | escalate
    reason: str
    asked: bool                # False when code decided without asking the conductor
    refused_by_limit: bool = False   # a limit refused the call to the conductor itself
    answered: bool = True      # False when the choice is code's: not asked, refused, or no valid answer came


def options(position: Position, stalls: int) -> list[str]:
    """What the conductor may choose at a position. Empty when the move is not a worker's."""
    if worker_for(position) is None:
        return []
    return [ESCALATE] if stalls > MAX_RETRIES else [PROCEED, ESCALATE]


def needs_choice(position: Position, note: str | None) -> bool:
    """Whether there is something to decide here, or only one move to take."""
    if worker_for(position) is None:
        return False
    return bool(note) or (position.phase == "code" and "review" in position.ids)


def situation(position: Position, note: str | None, stalls: int) -> dict:
    """What the conductor is told, written by code from the position and the step's note.

    The note may quote file and identifier names the programmer chose,
    and `what` may hold the owner's reason; the rest is identifiers, states and counters.
    """
    return {"phase": position.phase, "whose_move": position.next, "what": position.what,
            "worker_that_would_be_called": worker_for(position),
            "what_just_happened": note or "nothing failed",
            "times_this_step_stalled": stalls, "options": options(position, stalls)}


def choose(ctx: RunContext, providers: list[StructuredProvider], told: dict) -> Choice:
    """Ask the conductor. Anything but a valid `proceed` is an escalation."""
    allowed = told["options"]
    if not allowed:
        return Choice(ESCALATE, "no worker may move here", asked=False, answered=False)
    if allowed == [ESCALATE]:
        return Choice(ESCALATE, NO_RETRY_LEFT, asked=False, answered=False)
    if ctx.agent != ROLE:
        raise PermissionError(f"the conductor runs as {ROLE}")
    try:
        generation, _ = roles.run_structured(
            ctx, providers, roles.load("conductor"),
            {"situation": json.dumps(told, indent=2, sort_keys=True)})
    except ledger.BudgetExceeded as refusal:          # a call guard lock is one too
        return Choice(ESCALATE, f"the conductor was not asked, a limit refused the call: "
                                f"{refusal}"[:300], asked=False, refused_by_limit=True,
                      answered=False)
    except (ProviderError, roles.ContractViolation) as error:
        return Choice(ESCALATE, f"the conductor did not answer: {error}"[:300], asked=True,
                      answered=False)
    answer = generation.data
    if answer["choice"] not in allowed:
        return Choice(ESCALATE, f"the conductor answered '{answer['choice'][:40]}', which is "
                                f"not one of its options", asked=True)
    return Choice(answer["choice"], answer["reason"][:300], asked=True)
