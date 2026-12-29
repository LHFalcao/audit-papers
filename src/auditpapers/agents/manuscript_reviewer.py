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

from .. import conclusions, manuscript, manuscript_review, review_report, roles, synthesis
from ..db import Database
from ..providers.base import RunContext, StructuredProvider
from . import writer

ROLE = manuscript_review.ROLE


def _cites(db: Database, project_id: str, claim_id: str) -> list[dict]:
    """The passages a statement of a review cites: the paper, the relation recorded, the words quoted and
    the owner's own judgment of the citation. A second reader's verdict is a proposal and is not shown as his."""
    out = []
    for link in db.query("SELECT claim_passage_id, paper_title, paper_year, relation, quote FROM v_claim_sources "
                         "WHERE project_id = ? AND claim_id = ? ORDER BY claim_passage_id", (project_id, claim_id)):
        found = synthesis.fourth_check(db, link["claim_passage_id"])
        judged = "not yet"
        if found and found["by"] == "owner":
            judged = "supports" if found["outcome"] == "pass" else "does not support"
        out.append({"paper": link["paper_title"], "year": link["paper_year"], "relation": link["relation"],
                    "words": link["quote"], "the_owner_judged": judged})
    return out


def _described(db: Database, project_id: str, key: str, kind: str, record: str, field: str | None,
               value: str | None) -> dict:
    """What the model is shown of one record a statement is bound to."""
    if kind not in manuscript.KINDS:
        raise ValueError(f"'{kind}' is not a kind of record a statement is bound to")
    if kind == "metric":
        run = db.one("SELECT run_id FROM metric WHERE project_id = ? AND id = ?", (project_id, record))
        return {"key": key, "kind": "metric", "record": record, "value": value, "run": run and run["run_id"],
                "what": writer.about_metric(db, project_id, record)}
    if kind == "analysis":
        return {"key": key, "kind": "test", "record": record, "value": value,
                "what": writer.about_test(db, project_id, record, field)}
    if kind == "claim":
        row = db.one("SELECT text, assessment FROM claim WHERE project_id = ? AND id = ?", (project_id, record))
        cites = _cites(db, project_id, record)
        if cites:
            # A statement of a literature review: its grounds are its citations and the owner's judgment of each.
            # The judge of gate 4 never read it, so an empty "against" would read as "nothing supports it".
            return {"key": key, "kind": "claim", "record": record, "judged": row["assessment"], "cites": cites,
                    "words": row["text"]}
        # The grade with its grounds: "refuted" alone reads as a result contradicted, and the judge of gate 4
        # also refutes for what the run is (synthetic data, a leak). Only the judge's own record is read.
        return {"key": key, "kind": "claim", "record": record, "judged": row["assessment"],
                "against": conclusions.arguments_of(db, project_id, record), "words": row["text"]}
    if kind == "count":
        return {"key": key, "kind": "count", "record": record, "value": value,
                "what": review_report.about(db, project_id, record)}
    return {"key": key, "kind": "citation", **writer.about_citation(db, project_id, record)}


def build_inputs(db: Database, project_id: str, build_id: str) -> dict:
    """What a build shows a reader, whatever the profile: its sections, its statements and their records, as texts."""
    build = db.one("SELECT * FROM manuscript_build WHERE project_id = ? AND id = ?", (project_id, build_id))
    record = json.loads(build["made_from_json"])
    outline = json.loads(db.one("SELECT body_json FROM manuscript_outline WHERE project_id = ? AND id = ?",
                                (project_id, build["outline_id"]))["body_json"])
    statements, records = [], {}
    for item in record["statements"]:
        text = db.one("SELECT text FROM statement WHERE project_id = ? AND id = ?",
                      (project_id, item["statement"]))["text"]
        # The keys of its records go with the statement: a claim prints no macro, so its binding is not in the words.
        statements.append({"statement": item["statement"], "section": item["section"], "text": text,
                           "rests_on": sorted(item["bindings"])})
        for key, (kind, bound, field, value) in item["bindings"].items():
            # A key names one record across a build, so a record is described once, where it first appears.
            if key not in records:
                records[key] = _described(db, project_id, key, kind, bound, field, value)
    return {
        "sections": json.dumps([{"key": section["key"], "title": section["title"], "says": section["says"]}
                                for section in outline["sections"]], indent=2, ensure_ascii=False),
        "text": json.dumps(statements, indent=2, ensure_ascii=False),
        "records": json.dumps(list(records.values()), indent=2, ensure_ascii=False),
    }


def shown(db: Database, project_id: str, build_id: str, profile: str) -> dict:
    """The inputs of one reading: the lens of the profile, then what the build shows, and the board's rubric."""
    inputs = {"lens": manuscript_review.PROFILES[profile], **build_inputs(db, project_id, build_id)}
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
