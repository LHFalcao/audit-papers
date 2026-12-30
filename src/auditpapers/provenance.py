"""Provenance and least privilege.

Every write names who made it, from what, in which execution and when.
A write without provenance is refused before it reaches the database.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .ids import utcnow

# The three roles of the cell that plans, writes and reviews the code of an experiment. Every
# module that names one takes it from here; `session/policy.py`, which the hook loads and which
# imports nothing of the package, writes the programmer's name itself.
PLANNER, PROGRAMMER, REVIEWER = "agent:planner", "agent:programmer", "agent:reviewer"

_ACTOR = re.compile(r"^(human|agent|tool):[a-z0-9][a-z0-9_.-]{0,62}$")


class ProvenanceError(ValueError):
    """The write carries no valid provenance."""


class PermissionDenied(PermissionError):
    """The actor is not allowed to perform this operation."""


def _kind(actor: str) -> str:
    """The kind of ``actor`` (human, agent or tool), or PermissionDenied for a string that is no actor.

    The checks below are given a bare string, not a validated Provenance: a read names its reader
    this way. A string of the wrong shape ('human', 'tool:', a name with a newline) is refused
    rather than taken for the kind before its colon.
    """
    if not isinstance(actor, str) or not _ACTOR.fullmatch(actor):
        raise PermissionDenied(f"not an actor: {actor!r}")
    return actor.split(":", 1)[0]


@dataclass(frozen=True)
class Provenance:
    """Who wrote (``actor``), from what (``source``), in which execution (``run_ref``) and when (``at``).

    ``validate`` refuses a write that lacks any of them: an agent or a tool must name its run.
    """

    actor: str
    source: str
    run_ref: str | None = None
    at: str = field(default_factory=utcnow)

    def validate(self) -> Provenance:
        if not isinstance(self.actor, str) or not _ACTOR.fullmatch(self.actor):
            raise ProvenanceError(
                "actor must look like 'human:<id>', 'agent:<role>' or 'tool:<name>'"
            )
        if not isinstance(self.source, str) or not self.source.strip():
            raise ProvenanceError("source is required: name what this write derives from")
        if not self.actor.startswith("human:") and not (self.run_ref or "").strip():
            raise ProvenanceError("run_ref is required for agents and tools")
        if not self.at:
            raise ProvenanceError("timestamp is required")
        return self

    @property
    def kind(self) -> str:
        return _kind(self.actor)

    def columns(self) -> dict:
        return {
            "actor": self.actor,
            "source": self.source,
            "run_ref": self.run_ref,
            "created_at": self.at,
        }


# --- least privilege -------------------------------------------------------
# Tables a tool may write (_TOOL_WRITES) and tables each agent may write (_AGENT_WRITES): anything
# not listed is denied to them. check_write lets a human through for every table; what a person may
# not write is refused by the store (an unknown table, an outcome at birth) and by the guards of
# the database.

_TOOL_WRITES = frozenset(
    {
        "project", "dataset", "protocol", "experiment", "model", "run", "artifact", "metric",
        "claim", "claim_evidence", "relation", "observation", "consolidation", "dependency",
        "analysis", "approval", "approval_event", "submission", "cost_entry", "quarantine_item",
        "lesson", "queue_item",
        # Literature layer. Papers, documents, passages and citation links are written by tools
        # (or by a human); the database refuses an agent on those tables as well.
        "paper", "search_run", "search_hit", "screening_decision", "document", "passage",
        "extraction", "claim_passage", "citation_check",
        # A lead is a suggestion that a paper exists; its resolution is the registry's answer.
        "lead", "lead_resolution",
        # A count of a review is written by the report tool and by nothing else (the table refuses
        # every other actor).
        "review_count",
        # The manuscript (ADR-060). A statement may be an agent's proposal; a binding never is,
        # nor the outline, a build or what a build was made from.
        "manuscript", "manuscript_outline", "manuscript_section", "statement", "binding", "manuscript_build",
        "manuscript_build_binding",
        # The internal review (phase 9). Code records that a profile read a build; the comments are
        # the reviewer's proposals and the answers are the owner's, so neither is listed here.
        "manuscript_review",
        # Evidence about the system itself: agent calls and what their sessions did with tools.
        # Written by the runner and the session hooks; the database refuses an agent here too.
        "task", "tool_call",
    }
)

# A charter is recorded by the person who signs it, beside the decision (ADR-061). A comment of
# the internal review is resolved by the owner and by no one else. A review received from a venue
# is registered by the owner, who also decides each response item and records the resubmission.
_HUMAN_ONLY = frozenset({"decision", "budget", "lesson_tombstone", "charter", "comment_resolution", "keep_out_list",
                         "venue_submission", "review_received", "response_decision", "resubmission"})

_AGENT_WRITES = {
    # Agents propose. They never write evidence, decisions, budgets or approvals' outcomes.
    "agent:planner": frozenset({"observation", "artifact", "approval", "cost_entry"}),
    "agent:programmer": frozenset({"observation", "artifact", "approval", "cost_entry"}),
    "agent:reviewer": frozenset({"observation", "artifact", "claim", "cost_entry"}),
    # No role contract has this name (P-33): the grant serves the tests of the literature layer.
    # The librarian proposes: which papers to keep, what each one reports, what follows from
    # them. It cannot create a paper, a passage or a citation link. A paper it remembers
    # or finds mentioned is a lead: code asks a registry whether it exists.
    "agent:librarian": frozenset(
        {"observation", "screening_decision", "extraction", "claim", "cost_entry", "lead"}
    ),
    # A screener proposes a verdict for one paper at a time. Nothing else is written in its
    # name but the cost of its calls.
    "agent:screener": frozenset({"screening_decision", "cost_entry"}),
    # An extractor proposes what a paper reports for each field of the protocol, with the
    # passage and the words. It writes no passage, no claim and no citation link.
    "agent:extractor": frozenset({"extraction", "cost_entry"}),
    # The synthesizer proposes statements about what papers report. The links to passages
    # and the checks on them are written by code; the challenger's judgment is written by a
    # tool as a model's judgment. Neither writes a citation link or a check itself.
    "agent:synthesizer": frozenset({"claim", "cost_entry"}),
    "agent:challenger": frozenset({"cost_entry"}),
    # The writer proposes statements of a manuscript. The bindings that tie them to evidence
    # are written by code, after it checked each record; the build and its approval are not its.
    "agent:writer": frozenset({"statement", "cost_entry"}),
    # The reviewer of a manuscript proposes comments on a build it was given. That it read the
    # build is recorded by code; what becomes of a comment is the owner's answer.
    "agent:manuscript-reviewer": frozenset({"review_comment", "cost_entry"}),
    # The responder proposes what to do about each point of a review received. Code keeps the
    # items that quote the review word for word; the owner decides each one.
    "agent:responder": frozenset({"response_item", "cost_entry"}),
    # The ideator proposes ideas for a new-method article from statements of the review, each
    # with what it rests on. Code keeps the ones that rest on what it was shown; the owner sends
    # one to gate 1 or none. It reads no table: code builds what it is shown.
    "agent:ideator": frozenset({"idea", "idea_basis", "cost_entry"}),
    # The study planner proposes the design of a study around the owner's hypotheses. The
    # draft goes back to whoever called it: no file, approval or protocol is in its name.
    "agent:study-planner": frozenset({"cost_entry"}),
    # The conductor chooses among moves code allows. The cost of its own calls is the only
    # thing recorded in its name: it proposes nothing and decides nothing.
    "agent:conductor": frozenset({"cost_entry"}),
}

_AGENT_READS = {
    "agent:planner": frozenset({"project", "protocol", "experiment", "dataset", "model", "lesson"}),
    "agent:programmer": frozenset({"project", "protocol", "experiment", "dataset", "artifact", "lesson"}),
    # Blind review: the reviewer reads the specification and the code, not the author's notes.
    "agent:reviewer": frozenset({"project", "protocol", "experiment", "artifact"}),
    # A screener reads the protocol and the paper's record: no decision, no search, no text.
    "agent:screener": frozenset({"project", "protocol", "paper"}),
    # An extractor reads the protocol and the text of the paper: no decision, no other answer.
    "agent:extractor": frozenset({"project", "protocol", "paper", "document", "passage"}),
    "agent:synthesizer": frozenset({"project", "protocol", "paper", "passage", "extraction"}),
    # The study planner is given the owner's request and reads nothing of the project.
    "agent:study-planner": frozenset({"project"}),
    # The challenger is given one statement and one passage, and reads nothing else.
    "agent:challenger": frozenset({"project"}),
    # No role contract has this name (P-33): the grant serves the tests of the literature layer.
    # Screening is blind: the librarian does not read earlier decisions or extractions.
    "agent:librarian": frozenset(
        {"project", "protocol", "paper", "search_run", "search_hit", "document", "passage"}
    ),
}


# The artifact table holds both proposals and evidence (001: original evidence -> artifact,
# metric). An agent writes only the kind of artifact it proposes: a plan, or a review. Tables
# of predictions, figures, reports, logs, models, datasets, papers and packages are evidence,
# and tools write them (README: "Agents propose. They never write evidence").
_AGENT_ARTIFACT_KINDS = {
    "agent:planner": frozenset({"spec"}),
    "agent:programmer": frozenset({"spec"}),
    "agent:reviewer": frozenset({"review"}),
}


def check_artifact_kind(actor: str, kind: object) -> None:
    """Refuse an agent's artifact of a kind that is not its proposal. Tools and humans write any kind."""
    if _kind(actor) != "agent":
        return
    if kind not in _AGENT_ARTIFACT_KINDS.get(actor, frozenset()):
        raise PermissionDenied(f"agent '{actor}' may not write an artifact of kind '{kind}': agents propose, "
                               "and evidence is written by tools")


# The lessons an agent may see, as a SQL condition on the table lesson: a lesson reaches an
# agent only once a human approved it and while no contradiction holds it back. A proposed
# lesson waits for the owner, and a rejected or revoked one is what the owner turned away.
# lessons.applicable, the way lessons are given to an agent, puts this same text in its query.
LESSON_VISIBLE = "status = 'approved' AND in_conflict = 0"

# Rows of a readable table that an agent still does not see. The store adds the condition to
# every read an agent makes of the table.
_AGENT_ROWS = {"lesson": LESSON_VISIBLE}


def agent_rows(actor: str, table: str) -> str | None:
    """The SQL condition an agent's read of ``table`` must also meet, or None."""
    return _AGENT_ROWS.get(table) if _kind(actor) == "agent" else None


def check_write(actor: str, table: str) -> None:
    """Raise PermissionDenied unless ``actor`` may write ``table``. A human passes for every table."""
    kind = _kind(actor)
    if kind == "human":
        return
    if table in _HUMAN_ONLY:
        raise PermissionDenied(f"only a human may write to '{table}' (actor: {actor})")
    if kind == "tool":
        if table in _TOOL_WRITES:
            return
        raise PermissionDenied(f"tool '{actor}' may not write to '{table}'")
    if kind == "agent":
        if table in _AGENT_WRITES.get(actor, frozenset()):
            return
        raise PermissionDenied(f"agent '{actor}' may not write to '{table}'")
    raise PermissionDenied(f"unknown actor kind: {actor}")


def check_read(actor: str, table: str) -> None:
    """Raise PermissionDenied unless ``actor`` may read ``table``. A human or a tool reads any table."""
    kind = _kind(actor)
    if kind in ("human", "tool"):
        return
    if kind == "agent" and table in _AGENT_READS.get(actor, frozenset()):
        return
    raise PermissionDenied(f"'{actor}' may not read '{table}'")
