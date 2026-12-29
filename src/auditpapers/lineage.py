"""Lineage: from a claim back to predictions, formula, configuration, dataset and code.

``trace`` reads the chain with one query. ``verify`` goes further and re-checks
it against the files: the prediction table still has the recorded hash, the
metric recomputed from it equals the stored value, and the formula is the one
whose hash was recorded.

A claim can also be judged against metrics that are not its evidence: the
ablation of a mechanism claim, for instance, whose value the claim states and
on which its assessment rests. Those are recorded as dependency rows only
(``judged_against`` reads them). ``verify`` re-checks them the same way and says
their problems apart, each starting with "judged against: ".

STATUS: tested on the pilot's claims on synthetic data, with and without the
ablation, against altered, missing and corrected files and a dependency on a
metric that is not recorded.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from . import metrics
from .db import Database
from .hashing import sha256_file, sha256_json
from .provenance import check_read
from .tables import read_table

AGAINST = "judged against: "

# The chain of one metric, with the fields of v_claim_lineage that `verify` reads.
_METRIC_CHAIN = (
    "SELECT m.id AS metric_id, m.name AS metric_name, m.value AS metric_value, m.status AS metric_status, "
    "m.scale AS metric_scale, m.n_obs, m.formula_ref, m.formula_sha256, "
    "a.id AS predictions_artifact_id, a.uri AS predictions_uri, a.sha256 AS predictions_sha256, "
    "a.format AS predictions_format, r.id AS run_id, r.seed, r.config_sha256, r.config_json, r.code_commit, "
    "r.code_tree_sha256, r.code_dirty, r.executor, mo.name AS model_name, mo.role AS model_role "
    "FROM metric m JOIN artifact a ON a.id = m.predictions_artifact_id JOIN run r ON r.id = m.run_id "
    "JOIN model mo ON mo.id = r.model_id "
    "WHERE m.id = ? AND m.project_id = ? AND a.project_id = m.project_id AND a.run_id = r.id "
    "AND r.project_id = m.project_id AND mo.project_id = m.project_id"
)


def trace(db: Database, claim_id: str, *, project_id: str, actor: str = "human:owner") -> list[dict]:
    """The evidence chain of a claim: one row per metric it rests on, from v_claim_lineage.

    The configuration of each run is read back from its JSON into ``config``. The list is empty
    for a claim with no metric as evidence (a claim of a literature review rests on passages:
    ``literature.trace``). ``actor`` is the owner in every call made today; the check refuses an
    agent that has no right to read claims.
    """
    check_read(actor, "claim")
    rows = db.query(
        "SELECT * FROM v_claim_lineage WHERE claim_id = ? AND project_id = ? ORDER BY model_name, seed, metric_name",
        (claim_id, project_id),
    )
    for row in rows:
        row["config"] = json.loads(row.pop("config_json"))
    return rows


def _judged_against_ids(db: Database, claim_id: str, project_id: str) -> list[str]:
    """Ids of the metrics the claim depends on and that are not its evidence, in the order recorded."""
    evidence = {row["metric_id"] for row in db.query(
        "SELECT metric_id FROM claim_evidence WHERE claim_id = ? AND project_id = ? AND metric_id IS NOT NULL",
        (claim_id, project_id))}
    found: list[str] = []
    for row in db.query("SELECT depends_on_id FROM dependency WHERE project_id = ? AND dependent_type = 'claim' "
                        "AND dependent_id = ? AND depends_on_type = 'metric' ORDER BY created_at, id",
                        (project_id, claim_id)):
        if row["depends_on_id"] not in evidence and row["depends_on_id"] not in found:
            found.append(row["depends_on_id"])
    return found


def _metric_chain(db: Database, metric_id: str, project_id: str) -> dict | None:
    """The chain of one metric of the project, its configuration read back; None for any other id."""
    row = db.one(_METRIC_CHAIN, (metric_id, project_id))
    if row is not None:
        row["config"] = json.loads(row.pop("config_json"))
    return row


def judged_against(db: Database, claim_id: str, *, project_id: str, actor: str = "human:owner") -> list[dict]:
    """The metrics a claim is judged against and that are not its evidence, with their chain.

    Read from the claim's dependency rows on metrics, in the order recorded. A dependency on
    a metric that is not a metric of the project is left out here; ``verify`` reports it.
    """
    check_read(actor, "claim")
    rows = []
    for metric_id in _judged_against_ids(db, claim_id, project_id):
        row = _metric_chain(db, metric_id, project_id)
        if row is not None:
            rows.append(row)
    return rows


def _problems(row: dict, home: Path, tables: dict, outdated: str) -> list[str]:
    """What no longer matches the record for one metric of a chain (empty = intact)."""
    label = f"{row['metric_name']} of run {row['run_id']}"
    path = Path(home) / row["predictions_uri"]
    if not path.exists():
        return [f"{label}: prediction table missing ({row['predictions_uri']})"]
    key = (row["predictions_uri"], row["predictions_sha256"])
    if key not in tables:
        if sha256_file(path) != row["predictions_sha256"]:
            return [f"{label}: prediction table hash differs from the recorded one"]
        tables[key] = read_table(path)
    frame = tables[key]
    problems = []
    if len(frame) != row["n_obs"] or not frame["run_id"].eq(row["run_id"]).all():
        problems.append(f"{label}: prediction count or run identity differs")
    if sha256_json(row["config"]) != row["config_sha256"]:
        problems.append(f"{label}: configuration hash differs")
    if row["metric_name"] not in metrics.METRICS:
        problems.append(f"{label}: unknown metric formula")
        return problems
    reference, digest = metrics.formula_ref(row["metric_name"])
    if digest != row["formula_sha256"] or reference != row["formula_ref"]:
        problems.append(f"{label}: formula changed since the metric was recorded ({reference})")
    recomputed = metrics.from_predictions(frame, names=(row["metric_name"],))[row["metric_name"]]["value"]
    if recomputed != row["metric_value"]:
        problems.append(f"{label}: stored {row['metric_value']!r}, recomputed {recomputed!r}")
    if row["metric_status"] != "current":
        problems.append(f"{label}: metric was superseded; {outdated}")
    return problems


def verify(db: Database, claim_id: str, *, project_id: str, home: str | Path) -> list[str]:
    """Re-check the chain against the stored files. Returns the problems found (empty = intact).

    The metrics the claim is judged against are re-checked too; their problems start with
    "judged against: ".
    """
    rows = trace(db, claim_id, project_id=project_id)
    if not rows:
        return [f"claim {claim_id} has no evidence chain"]
    tables: dict = {}
    problems: list[str] = []
    for row in rows:
        problems += _problems(row, Path(home), tables, "the claim rests on an outdated number")
    if rows[0]["claim_stale"]:
        problems.append("claim is marked stale")
    for metric_id in _judged_against_ids(db, claim_id, project_id):
        row = _metric_chain(db, metric_id, project_id)
        if row is None:
            problems.append(f"{AGAINST}metric {metric_id} is not a metric of this project")
            continue
        problems += [AGAINST + problem for problem in _problems(
            row, Path(home), tables, "the claim was judged against an outdated number")]
    return problems


def render(rows: Sequence[dict], against: Sequence[dict] = ()) -> str:
    """What `lineage show` prints: the evidence chain of a claim (the rows of `trace`) and, after
    it, the metrics the claim is judged against (the rows of `judged_against`), when it has any."""
    lines = _chain_lines(rows) if rows else ["(no evidence chain)"]
    if against:
        lines.append("judged against (not evidence; `lineage verify` checks these too):")
    for row in against:
        lines.append(
            f"- {row['metric_name']} = {row['metric_value']:.6f}  ({row['metric_status']}, n={row['n_obs']}, "
            f"scale={row['metric_scale']})  run {row['run_id']}  model={row['model_name']} "
            f"({row['model_role']})  seed={row['seed']}")
    return "\n".join(lines)


def _chain_lines(rows: Sequence[dict]) -> list[str]:
    """The lines of an evidence chain: the claim, its protocol and dataset, then each metric."""
    head = rows[0]
    lines = [
        f"claim      {head['claim_id']}  [{head['claim_assessment']}{', STALE' if head['claim_stale'] else ''}]",
        f"           {head['claim_text']}",
        f"protocol   {head['protocol_sha256']}  signed={bool(head['protocol_signed'])}",
        f"dataset    {head['dataset_name']} ({head['dataset_kind']})  sha256={head['dataset_sha256']}",
        f"           origin: {head['dataset_origin']}",
    ]
    for row in rows:
        commit = row["code_commit"] or "no commit"
        dirty = " dirty" if row["code_dirty"] else ""
        lines += [
            (f"- {row['relation']}: {row['metric_name']} = {row['metric_value']:.6f}  "
            f"({row['metric_status']}, n={row['n_obs']}, scale={row['metric_scale']})"),
            f"    formula     {row['formula_ref']}  sha256={row['formula_sha256'][:16]}",
            f"    predictions {row['predictions_uri']}  sha256={row['predictions_sha256'][:16]}  [{row['predictions_format']}]",
            f"    run         {row['run_id']}  model={row['model_name']}  seed={row['seed']}  executor={row['executor']}",
            f"    config      sha256={row['config_sha256'][:16]}",
            f"    code        {commit}{dirty}  tree={row['code_tree_sha256'][:16]}",
        ]
    return lines
