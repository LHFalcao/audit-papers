"""What a build of a manuscript shows a reader: its sections, its statements and the records they rest on.

The agents that write or read a manuscript describe its records in the same words, so the words are
written once, here, and no agent imports another:

- `about_metric`, `about_test` and `about_citation` say what one record is without its value. The
  writer is given them before it writes; a reader is given them beside the value the build printed.
- `record_shown` is one record as a reader sees it, by its kind: a metric, a number of a test, a claim
  with its grade and its grounds, a count of a literature review, a citation.
- `content` is the whole of one build as three JSON texts (``sections``, ``text``, ``records``): the
  inputs the reviewer of a manuscript and the responder share.

Nothing is written here and no model is asked: every function reads the records of one project.
"""

from __future__ import annotations

import json

from .. import conclusions, literature_report, manuscript, synthesis
from ..db import Database

# The words for each number of a test that a statement may be bound to.
FIELD_WORDS = {"p_value": "the p-value", "adjusted_p_value": "the p-value adjusted for multiple comparisons",
               "statistic": "the test statistic", "mean_difference": "the mean difference of the losses",
               "n": "the number of units the test compared", "alpha": "the significance level"}


def about_metric(db: Database, project_id: str, metric_id: str) -> str:
    """What a metric is, in words and without its value: the measure, the model, the dataset, the cell, the seed."""
    row = db.one("SELECT m.name, m.scale, r.seed, r.plan_key, r.config_json, mo.name AS model, d.name AS dataset "
                 "FROM metric m JOIN run r ON r.id = m.run_id JOIN model mo ON mo.id = r.model_id "
                 "JOIN dataset d ON d.id = r.dataset_id WHERE m.project_id = ? AND m.id = ?", (project_id, metric_id))
    config = json.loads(row["config_json"] or "{}")
    cell = ", ".join(f"{name} {config[name]}" for name in ("lookback", "horizon") if config.get(name) is not None)
    return (f"the {row['name']} ({row['scale']} scale) of {row['model']} on {row['dataset']}"
            + (f", {cell}" if cell else "") + f", seed {row['seed']}")


def about_test(db: Database, project_id: str, analysis_id: str, field: str) -> str:
    """What one number of a test is, in words and without its value, with the kind of the test when not confirmatory."""
    row = db.one("SELECT test, kind, deviation, design_json FROM analysis WHERE project_id = ? AND id = ?",
                 (project_id, analysis_id))
    said = json.loads(row["design_json"] or "{}")
    models = said.get("models") or []
    what = f"{FIELD_WORDS[field]} of the {row['test'].replace('_', ' ')}"
    if said.get("hypothesis"):
        what += f" of hypothesis {said['hypothesis']}"
    if len(models) == 2:
        what += f", {models[0]} against {models[1]}"
    if said.get("metric"):
        what += f" on {said['metric']}"
    if said.get("dataset"):
        what += f", {said['dataset']}" + (f", horizon {said['horizon']}" if said.get("horizon") else "")
    if row["kind"] != "confirmatory":
        # Whoever writes or reads a sentence on this number is told what kind of test it is of:
        # a deviation from the protocol does not reach the article as a confirmatory result.
        what += f" ({row['kind'].upper()}, not a confirmatory test"
        what += f": {' '.join(row['deviation'].split())[:200]})" if row["deviation"] else ")"
    return what


def about_citation(db: Database, project_id: str, claim_passage_id: str) -> dict:
    """What a citation is: the title and year of the paper it quotes, the claim it is for, and the words quoted."""
    row = db.one("SELECT p.title, p.year, c.text AS claim, cp.quote FROM claim_passage cp "
                 "JOIN claim c ON c.id = cp.claim_id JOIN passage g ON g.id = cp.passage_id "
                 "JOIN document d ON d.id = g.document_id JOIN paper p ON p.id = d.paper_id "
                 "WHERE cp.project_id = ? AND cp.id = ?", (project_id, claim_passage_id))
    return {"paper": row["title"], "year": row["year"], "claim": row["claim"], "words": row["quote"]}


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


def record_shown(db: Database, project_id: str, key: str, kind: str, record: str, field: str | None,
               value: str | None) -> dict:
    """What a reader is shown of one record a statement is bound to, under the key the build gave it."""
    if kind not in manuscript.KINDS:
        raise ValueError(f"'{kind}' is not a kind of record a statement is bound to")
    if kind == "metric":
        run = db.one("SELECT run_id FROM metric WHERE project_id = ? AND id = ?", (project_id, record))
        return {"key": key, "kind": "metric", "record": record, "value": value, "run": run and run["run_id"],
                "what": about_metric(db, project_id, record)}
    if kind == "analysis":
        return {"key": key, "kind": "test", "record": record, "value": value,
                "what": about_test(db, project_id, record, field)}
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
                "what": literature_report.about(db, project_id, record)}
    return {"key": key, "kind": "citation", **about_citation(db, project_id, record)}


def content(db: Database, project_id: str, build_id: str) -> dict:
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
                records[key] = record_shown(db, project_id, key, kind, bound, field, value)
    return {
        "sections": json.dumps([{"key": section["key"], "title": section["title"], "says": section["says"]}
                                for section in outline["sections"]], indent=2, ensure_ascii=False),
        "text": json.dumps(statements, indent=2, ensure_ascii=False),
        "records": json.dumps(list(records.values()), indent=2, ensure_ascii=False),
    }
