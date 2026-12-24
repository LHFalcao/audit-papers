"""One step of an experiment's flow: look at the position, do the one thing it calls for.

    advance(db, project_id, home, workers) -> Step

`flow.position` says whose move it is. When the move belongs to an agent or to code,
`advance` calls the worker for it, once, and looks again. When it belongs to the owner or
to a running execution, `advance` does nothing: there is no worker for a gate, so no path
through this module passes one.

The workers are given from outside (`Workers`), so the same step logic runs with real
agents, with scripted stand-ins in tests, and inside the orchestration graph (graph.py).
A worker changes the database through the project's own functions (a proposal, a review
record, an approval request); it returns nothing, because what happened is what the
database now says.

Three things end a step without progress, and all are reported, never retried here:
a worker that raises `WorkerFailed`, a worker whose agent call a limit refused (a call
guard lock or a budget, `ledger.BudgetExceeded`), and a worker that returns with the
position unchanged. A flow that does not move is the owner's to look at. A refusal by a
limit is a stop someone decided, not a failure: the step says so (`refused_by_limit`),
and the graph never has it retried, by itself or by the conductor.

STATUS: tested with scripted workers, and with the real workers (workers.py) and stand-in
providers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .. import audit, flow, ledger
from ..db import Database
from ..flow import CODE, OWNER, PLANNER, PROGRAMMER, REVIEWER, RUN, Position

ACTOR = "tool:flow"
Worker = Callable[[Position], None]


class WorkerFailed(Exception):
    """A worker could not do its step. The text says why, for the owner."""


@dataclass(frozen=True)
class Workers:
    plan: Worker                  # agent:planner proposes a plan (gate 1 is asked)
    program: Worker               # agent:programmer writes or fixes code and proposes it
    review: Worker                # agent:reviewer reviews the proposed code; a record is kept
    request_execution: Worker     # code asks for gate 3 on the approved code
    execute: Worker               # code starts the approved execution
    conclude: Worker              # code proposes the conclusions (gate 4 is asked)


@dataclass(frozen=True)
class Step:
    before: Position
    after: Position
    did: str | None               # the worker that was called, or None
    note: str | None = None       # why nothing moved, when nothing moved
    refused_by_limit: bool = False  # nothing moved because a limit refused an agent call

    @property
    def moved(self) -> bool:
        return self.did is not None and self.note is None


def worker_for(position: Position) -> str | None:
    """The name of the worker a position calls for, or None when nobody here may move."""
    if position.blocked or position.phase == "done" or position.next in (OWNER, RUN):
        return None
    if position.next == PLANNER:
        return "plan"
    if position.next == PROGRAMMER:
        return "program"
    if position.next == REVIEWER:
        return "review"
    if position.next == CODE:
        if position.phase == "conclusions":
            return "conclude"
        if position.phase == "execution":
            return "execute" if "execution" in position.ids else "request_execution"
    return None


def advance(db: Database, project_id: str, home: Path, workers: Workers) -> Step:
    """Do the one step the current position calls for, if it is not the owner's."""
    before = flow.position(db, project_id, home)
    name = worker_for(before)
    if name is None:
        return Step(before, before, None)
    note, refused = None, False
    try:
        getattr(workers, name)(before)
    except WorkerFailed as failure:
        note = f"{name} failed: {failure}"[:300]
    except ledger.BudgetExceeded as refusal:      # a call guard lock is one too
        note, refused = f"{name} was refused by a limit: {refusal}"[:300], True
    after = flow.position(db, project_id, home)
    if note is None and after.to_dict() == before.to_dict():
        note = f"{name} returned and nothing changed"
    audit.append(db, actor=ACTOR, action="flow:step" if note is None else "flow:stalled",
                 subject_type="project", subject_id=project_id, project_id=project_id,
                 details={"worker": name, "from": [before.phase, before.next],
                          "to": [after.phase, after.next], "note": audit.as_words(note) if note else note,
                          "refused_by_limit": refused})
    return Step(before, after, name, note, refused)
