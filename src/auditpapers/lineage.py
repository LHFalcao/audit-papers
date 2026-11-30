"""Lineage: from a claim back to predictions, formula, configuration, dataset and code.

``trace`` reads the chain with one query. ``verify`` goes further and re-checks
it against the files: the prediction table still has the recorded hash, the
metric recomputed from it equals the stored value, and the formula is the one
whose hash was recorded.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import metrics
from .db import Database
from .hashing import sha256_file, sha256_json
from .provenance import check_read
from .tables import read_table


def trace(db: Database, claim_id: str, *, project_id: str, actor: str = "human:owner") -> list[dict]:
    check_read(actor, "claim")
    rows = db.query(
        "SELECT * FROM v_claim_lineage WHERE claim_id = ? AND project_id = ? ORDER BY model_name, seed, metric_name",
        (claim_id, project_id),
    )
    for row in rows:
        row["config"] = json.loads(row.pop("config_json"))
    return rows


def verify(db: Database, claim_id: str, *, project_id: str, home: str | Path) -> list[str]:
    """Re-check the chain against the stored files. Returns the problems found (empty = intact)."""
    problems: list[str] = []
    rows = trace(db, claim_id, project_id=project_id)
    if not rows:
        return [f"claim {claim_id} has no evidence chain"]
    tables = {}
    for row in rows:
        label = f"{row['metric_name']} of run {row['run_id']}"
        path = Path(home) / row["predictions_uri"]
        if not path.exists():
            problems.append(f"{label}: prediction table missing ({row['predictions_uri']})")
            continue
        key = (row["predictions_uri"], row["predictions_sha256"])
        if key not in tables:
            if sha256_file(path) != row["predictions_sha256"]:
                problems.append(f"{label}: prediction table hash differs from the recorded one")
                continue
            tables[key] = read_table(path)
        frame = tables[key]
        if len(frame) != row["n_obs"] or not frame["run_id"].eq(row["run_id"]).all():
            problems.append(f"{label}: prediction count or run identity differs")
        if sha256_json(row["config"]) != row["config_sha256"]:
            problems.append(f"{label}: configuration hash differs")
        if row["metric_name"] not in metrics.METRICS:
            problems.append(f"{label}: unknown metric formula")
            continue
        reference, digest = metrics.formula_ref(row["metric_name"])
        if digest != row["formula_sha256"] or reference != row["formula_ref"]:
            problems.append(f"{label}: formula changed since the metric was recorded ({reference})")
        recomputed = metrics.from_predictions(frame, names=(row["metric_name"],))[row["metric_name"]]["value"]
        if recomputed != row["metric_value"]:
            problems.append(f"{label}: stored {row['metric_value']!r}, recomputed {recomputed!r}")
        if row["metric_status"] != "current":
            problems.append(f"{label}: metric was superseded; the claim rests on an outdated number")
    if rows and rows[0]["claim_stale"]:
        problems.append("claim is marked stale")
    return problems


def render(rows: list[dict]) -> str:
    """Human-readable chain for the CLI."""
    if not rows:
        return "(no evidence chain)"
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
    return "\n".join(lines)
