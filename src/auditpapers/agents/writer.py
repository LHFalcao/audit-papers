"""Writer: proposes the statements of a methods or results section from the records it is given (ADR-060).

What the model is told is the role's contract (roles/writer.yaml), run by the one runner of
roles. This wrapper is the deterministic part around it:

- it gives each record its key, the key the manuscript already uses for it when there is one,
  and describes each record without its value: a comparison reaches the text only through a
  judged claim or a test, never through numbers the model saw;
- it gives the model the section's place in the approved outline and what the section holds;
- it records the proposed statements through `manuscript.add_statement`, which checks every
  rule and writes every binding in the name of code; the statements are written in the
  writer's name, as proposals;
- when one statement is refused, none is kept, and the model is asked once more with what
  was wrong.

Nothing is approved here. The owner reads the build of the manuscript and approves it at gate 4.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from functools import partial

from .. import literature, manuscript, review_report, roles
from ..db import Database
from ..provenance import Provenance
from ..providers.base import RunContext, StructuredProvider

ROLE = "agent:writer"
ROUNDS = 2   # the proposal, and one more when a statement is refused
# The key of each number of a test: t<n>-<suffix>.
FIELD_KEYS = {"p_value": "p", "adjusted_p_value": "padj", "statistic": "stat", "mean_difference": "diff", "n": "n",
              "alpha": "alpha"}
FIELD_WORDS = {"p_value": "the p-value", "adjusted_p_value": "the p-value adjusted for multiple comparisons",
               "statistic": "the test statistic", "mean_difference": "the mean difference of the losses",
               "n": "the number of units the test compared", "alpha": "the significance level"}


class WriterError(ValueError):
    """The writer cannot be asked to write this: a section that is not its, a record that may not be bound."""


class _Refused(Exception):
    """A proposal with a statement the manuscript refused: nothing of it was recorded; `problems` goes back to the model."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


# -- the records the writer is given ---------------------------------------------------------

def paper_key(paper: dict) -> str:
    """The citation key of a paper: its first author's family name, in ASCII letters, and its year.

    The name and year are those the synthesis of the literature uses (``literature.paper_key``,
    the current rule). The two agree on a whole key only for a paper that is alone with its name
    and year: the letter that tells two such papers apart is chosen here among the keys the
    manuscript uses (``records``: none, a, b) and by the synthesis among its evidence (none, b,
    c), so it can differ. A key the manuscript already uses for a paper is kept whatever the rule
    becomes (``records``).
    """
    return literature.paper_key(paper)


def _known(db: Database, project_id: str, manuscript_id: str) -> tuple[dict, dict, set[str]]:
    """What the current statements already bind: by record, by paper; and every key ever bound."""
    by_record, by_paper = {}, {}
    for row in manuscript.bindings_in_force(db, project_id, manuscript_id):
        by_record.setdefault((row["kind"], row["record_id"], row["field"]), row["key"])
        if row["kind"] == "citation":
            by_paper.setdefault(manuscript.paper_of(db, project_id, row["record_id"]), row["key"])
    used = {row["key"] for row in db.query("SELECT DISTINCT key FROM binding WHERE project_id = ? AND manuscript_id = ?",
                                           (project_id, manuscript_id))}
    return by_record, by_paper, used


def _free(prefix: str, used: set[str]) -> str:
    """The first ``<prefix><n>`` that no key in ``used`` is, nor begins as ``<prefix><n>-...`` (a test's keys)."""
    number = 1
    while f"{prefix}{number}" in used or any(key.startswith(f"{prefix}{number}-") for key in used):
        number += 1
    return f"{prefix}{number}"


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


def _about_claim(db: Database, project_id: str, claim_id: str) -> str:
    """What a claim is: how the project judged it, and its words."""
    row = db.one("SELECT text, assessment FROM claim WHERE project_id = ? AND id = ?", (project_id, claim_id))
    return f"a claim the project judged {row['assessment']}: {row['text']}"


def about_citation(db: Database, project_id: str, claim_passage_id: str) -> dict:
    """What a citation is: the title and year of the paper it quotes, the claim it is for, and the words quoted."""
    row = db.one("SELECT p.title, p.year, c.text AS claim, cp.quote FROM claim_passage cp "
                 "JOIN claim c ON c.id = cp.claim_id JOIN passage g ON g.id = cp.passage_id "
                 "JOIN document d ON d.id = g.document_id JOIN paper p ON p.id = d.paper_id "
                 "WHERE cp.project_id = ? AND cp.id = ?", (project_id, claim_passage_id))
    return {"paper": row["title"], "year": row["year"], "claim": row["claim"], "words": row["quote"]}


def _citation_text(db: Database, project_id: str, claim_passage_id: str) -> str:
    """`about_citation` as JSON text, the form every ``about`` of `records` has; `_inputs` reads it back."""
    return json.dumps(about_citation(db, project_id, claim_passage_id))


def records(db: Database, project_id: str, manuscript_id: str, *, metrics: tuple[str, ...] = (),
            tests: tuple[str, ...] = (), claims: tuple[str, ...] = (), citations: tuple[str, ...] = (),
            counts: tuple[str, ...] = ()) -> dict[str, dict]:
    """The records the writer may rest statements on, by key: ``{key: {kind, record, field, about}}``.

    ``tests`` gives every number of each test that can be printed. ``counts`` are counts of a
    review (`review_report`), each under a key ``n<number>``. A record the current
    statements of the manuscript already bind keeps its key. A record that may not be bound now
    is refused here, with the reason: the writer is given nothing the manuscript would refuse.
    """
    by_record, by_paper, used = _known(db, project_id, manuscript_id)
    found: dict[str, dict] = {}
    wrong: list[str] = []

    def take(kind: str, record: str, field: str | None, about: Callable[[], str], key: str) -> None:
        """Keep the record under ``key`` in ``found`` and ``used``, or add to ``wrong`` why it may not be bound.

        ``about`` describes the record and is called only once the record may be bound, so it may
        read rows that a missing record would not have.
        """
        problem = manuscript.record_problem(db, project_id, kind, record, field)
        if problem:
            wrong.append(problem)
            return
        found[key] = {"kind": kind, "record": record, "field": field, "about": about()}
        used.add(key)

    for metric in dict.fromkeys(metrics):
        key = by_record.get(("metric", metric, None)) or _free("m", used)
        take("metric", metric, None, partial(about_metric, db, project_id, metric), key)
    for test in dict.fromkeys(tests):
        # A test keeps the t<n> prefix the manuscript already gave one of its numbers, so all its
        # numbers read as one test (t1-p, t1-diff); a test the manuscript does not bind takes the first free one.
        named = [by_record.get(("analysis", test, field)) for field in manuscript.FIELDS]
        prefix = next((key.rsplit("-", 1)[0] for key in named if key and re.fullmatch(r"t\d+-\w+", key)),
                      None) or _free("t", used)
        printable = [field for field in manuscript.FIELDS
                     if manuscript.record_problem(db, project_id, "analysis", test, field) is None]
        if not printable:
            wrong.append(manuscript.record_problem(db, project_id, "analysis", test, "p_value") or
                         f"the test {test} has no number that can be printed")
        for field in printable:
            key = by_record.get(("analysis", test, field)) or f"{prefix}-{FIELD_KEYS[field]}"
            take("analysis", test, field, partial(about_test, db, project_id, test, field), key)
    for claim in dict.fromkeys(claims):
        key = by_record.get(("claim", claim, None)) or _free("c", used)
        take("claim", claim, None, partial(_about_claim, db, project_id, claim), key)
    for count in dict.fromkeys(counts):
        key = by_record.get(("count", count, None)) or _free("n", used)
        take("count", count, None, partial(review_report.about, db, project_id, count), key)
    papers: dict[str, str] = {}
    for link in dict.fromkeys(citations):
        paper_id = manuscript.paper_of(db, project_id, link)
        if paper_id is None:
            wrong.append(f"{link} is not a citation of this project")
            continue
        if paper_id in papers:
            wrong.append(f"{link} and {papers[paper_id]} cite the same paper: give the writer one passage per paper")
            continue
        papers[paper_id] = link
        paper = db.one("SELECT * FROM paper WHERE id = ?", (paper_id,))
        key = by_paper.get(paper_id)
        if key is None:
            base = paper_key(paper)
            key, letter = base, 0
            while key in used:
                key, letter = f"{base}{chr(ord('a') + letter)}", letter + 1
        take("citation", link, None, partial(_citation_text, db, project_id, link), key)
    if wrong:
        raise WriterError("the writer cannot be given these records: " + "; ".join(dict.fromkeys(wrong)))
    return found


# -- asking and recording ----------------------------------------------------------------------

def _inputs(db: Database, project_id: str, manuscript_id: str, section: dict, outline: dict, keyed: dict,
            to_revise: list[dict]) -> dict:
    written = [{"text": row["text"], "by": row["actor"]}
               for row in manuscript.statements(db, project_id, manuscript_id) if row["section"] == section["key"]]
    # ensure_ascii=False keeps accented letters as written: the injection scan of an untrusted input
    # reads the same words the model reads, and its patterns hold accented letters.
    inputs = {
        "section": json.dumps({"key": section["key"], "title": section["title"], "role": section["role"],
                               "says": section["says"],
                               "other_sections": [{"key": entry["key"], "title": entry["title"]}
                                                  for entry in outline["sections"]
                                                  if entry["key"] != section["key"]]}, indent=2, ensure_ascii=False),
        "records": json.dumps([{"key": key, "kind": item["kind"] if item["kind"] != "analysis" else "test",
                                "what": item["about"]}
                               for key, item in keyed.items() if item["kind"] != "citation"], indent=2,
                              ensure_ascii=False),
    }
    cited = [{"key": key, **json.loads(item["about"])} for key, item in keyed.items() if item["kind"] == "citation"]
    if cited:
        inputs["citations"] = json.dumps(cited, indent=2, ensure_ascii=False)
    if written:
        inputs["written"] = json.dumps(written, indent=2, ensure_ascii=False)
    if to_revise:
        inputs["to_revise"] = json.dumps([{"id": item["statement"], "text": item["text"], "why": item["reason"]}
                                          for item in to_revise], indent=2, ensure_ascii=False)
    return inputs


def _record(db: Database, project_id: str, manuscript_id: str, section: str, proposal: dict, keyed: dict,
            to_revise: list[dict], prov: Provenance, keep_out: tuple[str, ...] = ()) -> list[str]:
    """Record every proposed statement, or none: the problems of each refused one are raised together."""
    revisable = {item["statement"] for item in to_revise}
    problems, recorded = [], []
    with db.tx():
        for number, item in enumerate(proposal["statements"], 1):
            unknown = [key for key in item["bindings"] if key not in keyed]
            if unknown:
                problems.append(f"statement {number}: {', '.join(unknown)} is not a key you were given")
                continue
            revises = item.get("revises")
            if revises is not None and revises not in revisable:
                problems.append(f"statement {number}: {revises} is not a statement you were asked to revise")
                continue
            bound = [{"key": key, "kind": keyed[key]["kind"], "record": keyed[key]["record"],
                      **({"field": keyed[key]["field"]} if keyed[key]["field"] else {})} for key in item["bindings"]]
            try:
                recorded.append(manuscript.add_statement(db, project_id, manuscript_id, section, item["text"], bound,
                                                         prov, supersedes=revises,
                                                         keep_out=keep_out)["statement"])
            except manuscript.ManuscriptError as error:
                problems.append(f"statement {number}: {error}")
        if problems:
            raise _Refused(problems)
    return recorded


def propose(ctx: RunContext, providers: list[StructuredProvider], manuscript_id: str, section: str,
            keyed: dict[str, dict], *, keep_out: tuple[str, ...] = ()) -> dict:
    """Ask the writer for the statements of one section, and record them if every one passes.

    ``keyed``: the records the writer may rest statements on, from `records`. The writer's own
    stale statements of the section are given to it to revise. ``keep_out``: the terms of the
    article's keep-out list, which each proposed statement is checked against; a refusal names
    the term to the model whose text held it. Returns ``recorded`` (the ids recorded; none
    when a statement was still refused after the last round), ``problems`` (those of the last round),
    ``first_problems`` (those of the first round), ``missing`` (what the model said no record
    supports), ``rounds`` (how many times it was asked), ``provider`` (which one answered) and
    ``injection_hits`` (the instruction-like sentences found in what the model was shown).
    """
    if ctx.agent != ROLE:
        raise PermissionError(f"the writer runs as {ROLE}")
    db, project_id = ctx.db, ctx.project_id
    # The refusals of `manuscript._place` and of `manuscript.record_problem`, said before a model is
    # asked: `manuscript.add_statement` would refuse every statement of such a call.
    outline = manuscript.outline(db, project_id, manuscript_id)
    if outline is None:
        raise WriterError("a section is drafted only under an approved outline (ADR-060)")
    entry = next((item for item in outline["sections"] if item["key"] == section), None)
    if entry is None:
        raise WriterError(f"the approved outline has no section '{section}'")
    if entry["role"] not in manuscript.WRITER_ROLES:
        raise WriterError(f"the {entry['role']} is the owner's: the writer proposes statements for the methods and "
                          "the results")
    for key, item in keyed.items():
        problem = manuscript.record_problem(db, project_id, item["kind"], item["record"], item["field"])
        if problem:
            raise WriterError(f"'{key}': {problem}")
    to_revise = [item for item in manuscript.to_revise(db, project_id, manuscript_id)
                 if item["section"] == section and item["actor"].startswith("agent:")]
    contract = roles.load("writer")
    inputs = _inputs(db, project_id, manuscript_id, entry, outline, keyed, to_revise)
    prov = Provenance(ROLE, f"writer:{manuscript_id}:{section}", run_ref=ctx.run_id)
    first, problems, hits, recorded = None, [], [], []
    for round_no in range(1, ROUNDS + 1):
        generation, found = roles.run_structured(ctx, providers, contract, inputs, attempt_no=round_no)
        hits += found
        proposal = generation.data
        try:
            recorded = _record(db, project_id, manuscript_id, section, proposal, keyed, to_revise, prov, keep_out)
            problems = []
        except _Refused as refused:
            problems = refused.problems
        if first is None:
            first = list(problems)
        if not problems:
            break
        inputs |= {"previous": json.dumps(proposal["statements"], indent=2, ensure_ascii=False),
                   "problems": "\n".join(problems)}
    return {"recorded": recorded, "problems": problems, "first_problems": first, "missing": proposal["missing"],
            "rounds": round_no, "provider": generation.provider, "injection_hits": hits}
