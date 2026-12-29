"""The flow of an experiment as a LangGraph graph (ADR-020).

    graph = build(db, home, workers, checkpointer=...)
    paused = start(graph, project_id, thread_id)      # runs until the owner's move, or the end
    paused = resume(graph, thread_id)                 # after the owner decided, or to look again

Three nodes, and a fourth when a conductor is given:

    look     reads the position from the database (flow.position)
    work     does the one step the position calls for (orchestration.advance)
    wait     interrupts: the move is the owner's, or a run's, or the flow is stuck
    conduct  asks the conductor where there is something to decide (conductor.py): after
             a stall, or when a failed review sends code back. It can answer "proceed" or
             stop the flow for the owner; it has no edge to anything else.

    START -> look -> work -> look -> ... -> wait -> look -> ... -> END (done)

Without a conductor the edges are fixed: a stall goes straight to `wait`. That is the
graph the conductor is to be compared with. A step that a limit refused (a call guard
lock or a budget: `Step.refused_by_limit`) goes straight to `wait` in both graphs: asking
again, or asking the conductor whether to, would only be refused again. When a limit
refuses the call to the conductor itself, the flow stops too, and the pause says so.

What the library is used for: the graph, conditional edges, the checkpointer and
`interrupt`. Its ready-made agents and tool loops are not used: a worker goes through the
project's provider layer and session runner.

The four rules of the architecture, as they are kept here:

  1. The database is the record. The graph state holds the project id, counters, the
     conductor's last choice, the last step's note and whether a limit refused it, and a
     copy of the last position (phase, whose move, ids, the reason of a block): identifiers,
     counters and short texts, never evidence. Every routing decision is made from a
     position read again from the database.
  2. A gate is an approval row. `wait` interrupts and, when resumed, does nothing with
     the value it is given: the flow goes back to `look`, which reads the approval's
     state. Resuming without a decision in the database interrupts again at the same
     place.
  3. Nodes are safe to run twice. `wait` has nothing before its interrupt. `work` calls
     workers whose writes are repeat-safe (proposals and approval requests are
     identified by their content).
  4. A worker calls the provider layer; no model class of the library is used.

STATUS: written from the documentation (interrupts page read on 2026-12-06). The tests
for this file need the library and are skipped where it is not installed.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .. import audit, flow
from ..db import Database
from ..flow import OWNER, RUN
from . import ACTOR, Workers, advance
from .conductor import NO_RETRY_LEFT, PROCEED, needs_choice, options

MAX_STEPS = 40


class FlowState(TypedDict, total=False):
    project_id: str
    steps: int                    # worker steps taken on this thread
    phase: str
    next: str
    ids: dict
    blocked: str | None
    note: str | None              # why the flow stopped without a gate, when it did
    stalls: int                   # stalls since the last wait
    decision: str | None          # the conductor's last choice, as code took it
    refused: bool                 # the last step stopped because a limit refused a call


def build(db: Database, home: Path, workers: Workers, *, checkpointer,
          max_steps: int = MAX_STEPS, conductor=None):
    """Compile the graph over one database, one evidence home and one set of workers.

    `conductor`, when given, is called as conductor(position, note, stalls) and returns an
    object with `choice` and `reason`, and optionally `asked` and `refused_by_limit`
    (conductor.Choice), which the audit entry and the pause repeat.
    """

    def look(state: FlowState) -> dict:
        found = flow.position(db, state["project_id"], home)
        return {"phase": found.phase, "next": found.next, "ids": found.ids,
                "blocked": found.blocked}

    def after_look(state: FlowState) -> str:
        if state["phase"] == "done":
            return END
        if state.get("blocked") or state["next"] in (OWNER, RUN):
            return "wait"
        if state.get("steps", 0) >= max_steps:
            return "wait"
        if conductor is not None:
            found = flow.position(db, state["project_id"], home)
            if needs_choice(found, state.get("note")):
                return "conduct"
        return "work"

    def conduct(state: FlowState) -> dict:
        found = flow.position(db, state["project_id"], home)
        stalls = state.get("stalls", 0)
        refused = False
        if PROCEED not in options(found, stalls):
            decision, reason, asked = "escalate", NO_RETRY_LEFT, False
        else:
            choice = conductor(found, state.get("note"), stalls)
            # Anything but a plain "proceed" stops the flow: there is no other edge.
            decision = PROCEED if choice.choice == PROCEED else "escalate"
            reason = str(choice.reason)[:300]
            # Whether the conductor was asked is the choice's to say: code may have decided
            # without asking it, or a limit may have refused the call to it.
            asked = bool(getattr(choice, "asked", True))
            refused = bool(getattr(choice, "refused_by_limit", False))
        audit.append(db, actor=ACTOR, action=f"flow:conductor-{decision}",
                     subject_type="project", subject_id=state["project_id"],
                     project_id=state["project_id"],
                     details={"phase": found.phase, "next": found.next, "asked": asked,
                              "refused_by_limit": refused, "stalls": stalls,
                              "reason": audit.as_words(reason)})
        if decision == PROCEED:
            return {"decision": decision, "note": None}
        return {"decision": decision, "note": f"the conductor stopped the flow: {reason}",
                "refused": refused}

    def after_conduct(state: FlowState) -> str:
        return "work" if state.get("decision") == PROCEED else "wait"

    def work(state: FlowState) -> dict:
        step = advance(db, state["project_id"], home, workers)
        stalls = state.get("stalls", 0) + 1 if step.note else 0
        return {"steps": state.get("steps", 0) + 1, "note": step.note, "stalls": stalls,
                "refused": step.refused_by_limit}

    def after_work(state: FlowState) -> str:
        # A limit's refusal is never retried, and the conductor is not asked about it.
        if state.get("note") and (state.get("refused") or conductor is None):
            return "wait"
        return "look"

    def wait(state: FlowState) -> dict:
        # Nothing before the interrupt: this node runs again from its first line on resume.
        interrupt({"phase": state["phase"], "next": state["next"], "ids": state["ids"],
                   "blocked": state.get("blocked"), "note": state.get("note"),
                   "steps": state.get("steps", 0),
                   "refused_by_limit": bool(state.get("refused"))})
        # The value given on resume is not read: what was decided is in the database.
        return {"note": None, "steps": 0, "stalls": 0, "decision": None, "refused": False}

    builder = StateGraph(FlowState)
    builder.add_node("look", look)
    builder.add_node("work", work)
    builder.add_node("wait", wait)
    builder.add_edge(START, "look")
    targets = ["work", "wait", END]
    if conductor is not None:
        builder.add_node("conduct", conduct)
        builder.add_conditional_edges("conduct", after_conduct, ["work", "wait"])
        targets.append("conduct")
    builder.add_conditional_edges("look", after_look, targets)
    builder.add_conditional_edges("work", after_work, ["look", "wait"])
    builder.add_edge("wait", "look")
    return builder.compile(checkpointer=checkpointer)


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 4 * MAX_STEPS + 20}


def _paused(result: dict) -> dict | None:
    """What the flow is waiting for, or None when it reached its end."""
    pending = result.get("__interrupt__")
    return dict(pending[0].value) if pending else None


def start(graph, project_id: str, thread_id: str) -> dict | None:
    """Run from the entry point until the owner's move or the end.

    On a thread that already has a state this starts again from `look`: the position is
    read from the database, so nothing is lost and nothing is done twice.
    """
    fresh = {"project_id": project_id, "steps": 0, "stalls": 0, "note": None, "decision": None,
             "refused": False}
    return _paused(graph.invoke(fresh, _config(thread_id)))


def go(graph, project_id: str, thread_id: str) -> dict | None:
    """Go on with a thread, whatever state it was left in.

    A thread that stopped at an interrupt is resumed. A thread that has no state, or whose
    run died inside a step (an interruption, a crash), is started again from the entry
    point: it has no interrupt to resume.
    """
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    waiting = any(getattr(task, "interrupts", ()) for task in getattr(snapshot, "tasks", ()))
    if snapshot.values and waiting:
        return resume(graph, thread_id)
    return start(graph, project_id, thread_id)


def resume(graph, thread_id: str) -> dict | None:
    """Go on after a pause. The owner's decision is read from the database, not passed here."""
    return _paused(graph.invoke(Command(resume=True), _config(thread_id)))


@contextmanager
def sqlite_checkpointer(home: Path):
    """A durable checkpointer in the evidence home. Holds positions, never evidence.

    A context manager: the file is closed on the way out (an open SQLite file cannot be
    moved or removed on Windows).
    """
    from langgraph.checkpoint.sqlite import SqliteSaver

    path = Path(home) / "flow-checkpoints.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), check_same_thread=False)
    try:
        yield SqliteSaver(connection)
    finally:
        connection.close()
