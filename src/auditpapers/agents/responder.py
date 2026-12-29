"""Responder: reads one review an article received and proposes response items (phase 11).

What the model is told is the role's contract (roles/responder.yaml), run by the one runner of
roles. This wrapper is the deterministic part around it:

- it asks no model when the review is of a submission that was already answered;
- it shows the model the review as untrusted text, the statements, the sections and the
  records of the build that was submitted, as the reviewer of a manuscript is shown them, and
  the names and versions of the protocols the owner signed, which an amendment may name;
- it does not show the comments of the internal review, nor the owner's answers;
- it gives the answer to `response.record_proposals`, which keeps the items that quote the
  review word for word, that touch no sentence that reads like an instruction, and that point at
  something of the submitted build, and records them in the responder's name, as proposals.

The call is always a new one. Nothing is decided here: the owner decides each item.

STATUS: tested with stand-in providers. A real model answered through this contract in the walks of the
three tracks and in tier 0 of the live rehearsals on 2026-12-23 (placeholder text only, typed by the owner);
no real article's review was read.
"""

from __future__ import annotations

import json
from pathlib import Path

from .. import response, roles
from ..db import Database
from ..providers.base import RunContext, StructuredProvider
from . import manuscript_reviewer

ROLE = response.ROLE


def shown(db: Database, project_id: str, review_id: str, home: str | Path) -> dict:
    """The inputs of one reading: the review, and the submitted text with its sections and records."""
    words = response.text(db, project_id, review_id, home)
    build = db.one("SELECT s.build_id FROM review_received r JOIN venue_submission s ON s.id = r.submission_id "
                   "WHERE r.project_id = ? AND r.id = ?", (project_id, review_id))["build_id"]
    text = manuscript_reviewer.shown(db, project_id, build, "statistician")
    return {"review": words, "sections": text["sections"], "text": text["text"], "records": text["records"],
            "protocols": json.dumps(response.protocols(db, project_id), ensure_ascii=False)}


def propose(ctx: RunContext, providers: list[StructuredProvider], review_id: str, home: str | Path) -> dict:
    """Ask one model to read a review and propose response items, and record the ones code keeps.

    Returns what `response.record_proposals` returns, with the provider that answered, its
    summary and the instruction-like passages found in what the model was shown.
    """
    if ctx.agent != ROLE:
        raise PermissionError(f"the responder runs as {ROLE}")
    response.require_open_round(ctx.db, ctx.project_id, review_id)          # before any call: an answered round asks none
    inputs = shown(ctx.db, ctx.project_id, review_id, home)
    generation, hits = roles.run_structured(ctx, providers, roles.load("responder"), inputs, fresh=True)
    found = response.record_proposals(ctx.db, ctx.project_id, review_id, home, generation.data, run_ref=ctx.run_id)
    return {**found, "provider": generation.provider, "summary": generation.data["summary"], "injection_hits": hits}
