"""Reviewer of a manuscript: reads one build through one lens and proposes comments (phase 9).

What the model is told is the role's contract (roles/manuscript-reviewer.yaml), run by the one
runner of roles. This wrapper is the deterministic part around it:

- before any call it checks that every provider that may answer may read this build
  (`manuscript_review.judge_problem`): none of the family that wrote the text, none that read
  this build already;
- it shows the model the statements of the build with their ids, the records they are bound to
  with the value the build printed, the sections of the outline and the lens of the profile; the
  board is also given the appraisal questions of the article's review protocol, so the article
  is judged by the standard it applied to others;
- it does not show who wrote each statement, nor what any other reading said: each judge works
  without seeing the others (ADR-047);
- it gives the answer to `manuscript_review.record_round`, which records the reading in the name
  of code, with the provider and the family that answered, and the comments in the reviewer's
  name, as proposals.

The call is always a new one: a reading is not answered from a stored answer.
Nothing is approved here. The owner answers each comment.

STATUS: tested with stand-in providers. Two real models read one build of placeholder text through this
contract on 2026-12-23 (Claude Code as the statistician, one Gemini model as the board; one call each, typed by
the owner): both answered inside the contract at the first send, and code refused none of their 13 comments.
Both said a claim was "refuted" on grounds they were not shown: since then a claim comes with the arguments the
judge of gate 4 recorded against it (`against`); one Gemini model read that in six readings of another build the
same day and quoted the reasons. In those readings a judge said a sentence bound to a claim rested on no record:
since then each statement comes with the keys of its records (`rests_on`), which one Gemini model read in six readings
in each of the walks of the new-method and survey tracks on 2026-12-23. The passages a statement of a literature review
cites (`cites`) have been shown to stand-ins only.
"""

from __future__ import annotations

import json

from .. import manuscript_review, roles
from ..db import Database
from ..providers.base import RunContext, StructuredProvider
from . import build_content

ROLE = manuscript_review.ROLE


def shown(db: Database, project_id: str, build_id: str, profile: str) -> dict:
    """The inputs of one reading: the lens of the profile, then what the build shows, and the board's rubric."""
    inputs = {"lens": manuscript_review.PROFILES[profile], **build_content.content(db, project_id, build_id)}
    questions = manuscript_review.rubric(db, project_id) if profile == manuscript_review.BOARD else []
    if questions:
        inputs["rubric"] = json.dumps(questions, indent=2, ensure_ascii=False)
    return inputs


def read(ctx: RunContext, providers: list[StructuredProvider], build_id: str, profile: str) -> dict:
    """Ask one judge to read a build as ``profile``, and record the reading and its comments.

    Every provider given is checked before any call, since any of them may be the one that
    answers. Returns what `manuscript_review.record_round` returns, with the provider and the
    family that answered, the summary, whether the board was given appraisal questions, and the
    instruction-like sentences found in what the model was shown.
    """
    if ctx.agent != ROLE:
        raise PermissionError(f"the reviewer of a manuscript runs as {ROLE}")
    db, project_id = ctx.db, ctx.project_id
    for provider in providers:
        refused = manuscript_review.judge_problem(db, project_id, build_id, profile, provider=provider.name,
                                                  family=provider.capabilities.family)
        if refused:
            raise manuscript_review.ReviewError(refused)
    inputs = shown(db, project_id, build_id, profile)
    generation, hits = roles.run_structured(ctx, providers, roles.load("manuscript-reviewer"), inputs, fresh=True)
    answered = next(provider for provider in providers if provider.name == generation.provider)
    found = manuscript_review.record_round(
        db, project_id, build_id, profile, provider=generation.provider, model=generation.model,
        family=answered.capabilities.family, answer=generation.data, run_ref=ctx.run_id)
    return {**found, "provider": generation.provider, "family": answered.capabilities.family,
            "summary": generation.data["summary"], "rubric": "rubric" in inputs, "injection_hits": hits}
