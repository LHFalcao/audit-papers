"""Ideator: proposes ideas for a new-method article from the statements of its review (phase 2).

What the model is told is the role's contract (roles/ideator.yaml), run by the one runner of
roles. This wrapper is the deterministic part around it:

- it asks no model when the project is not an article whose track has ideation, when no
  statement of the review has all its citations usable, or when one key would name two papers;
- it shows the model those statements as untrusted text, each under a short reference with the
  keys of the papers it cites, and how many ideas it may propose, and nothing else: no idea of
  anyone, no decision or reason of the owner, no title, quote or id of a paper;
- it gives the answer to `ideas.record_proposals`, which keeps the proposals that rest on what
  was shown and repeat no words the owner rejected, and records them in the ideator's name.

One call, always a new one, and no second round: why a proposal was refused is said to the owner
and to nobody else. Nothing is decided here and nothing says whether an idea is new.

STATUS: tested with stand-in providers. A real model answered through this contract in the walk of the
new-method track on 2026-12-23 (placeholder text only, typed by the owner); no real article's statements were read.
"""

from __future__ import annotations

import json

from .. import contracts, ideas, roles
from ..db import Database
from ..providers.base import RunContext, StructuredProvider

ROLE = ideas.ROLE


def _inputs(given: dict) -> dict:
    most = contracts.schema(ideas.CONTRACT)["properties"]["ideas"]["maxItems"]
    return {"statements": json.dumps(given["statements"], ensure_ascii=False),
            "limits": f"Propose at most {most} ideas. Fewer, or none, is an answer."}


def shown(db: Database, project_id: str) -> dict:
    """The inputs of one call: the statements that may be shown, and the limits."""
    return _inputs(ideas.shown(db, project_id))


def propose(ctx: RunContext, providers: list[StructuredProvider]) -> dict:
    """Ask one model for ideas and record the ones code keeps.

    Returns what `ideas.record_proposals` returns, with how many statements were shown and left
    out, the provider that answered, its summary and the instruction-like passages found in what
    the model was shown.
    """
    if ctx.agent != ROLE:
        raise PermissionError(f"the ideator runs as {ROLE}")
    given = ideas.shown(ctx.db, ctx.project_id)                    # before any call: it refuses when nothing can be shown
    generation, hits = roles.run_structured(ctx, providers, roles.load("ideator"), _inputs(given), fresh=True)
    found = ideas.record_proposals(ctx.db, ctx.project_id, generation.data, given, run_ref=ctx.run_id)
    return {**found, "shown": len(given["statements"]), "left_out": given["left_out"], "reviews": given["reviews"],
            "provider": generation.provider, "summary": generation.data["summary"], "injection_hits": hits}
