"""Corrections and staleness.

A metric is never edited. A correction inserts a superseding row, and every
conclusion, figure and report that depended on the old number is marked stale.
Nothing is deleted, so the old chain stays queryable.
"""

from __future__ import annotations

from pathlib import Path

from . import audit, metrics, store
from .db import Database
from .hashing import sha256_file
from .provenance import Provenance
from .tables import read_table

_STALE_TABLES = {"claim": "claim", "artifact": "artifact"}


def _mark_stale(db: Database, kind: str, row_id: str, reason: str, prov: Provenance) -> bool:
    table = _STALE_TABLES.get(kind)
    if table is None:
        return False
    changed = db.execute(
        f"UPDATE {table} SET stale = 1, stale_reason = ? WHERE id = ? AND stale = 0", (reason, row_id)  # nosec B608
    )
    if changed:
        audit.append(db, actor=prov.actor, action="mark_stale", subject_type=kind, subject_id=row_id,
                     details={"reason": reason, "run_ref": prov.run_ref})
    return bool(changed)


def propagate(db: Database, project_id: str, root_type: str, root_id: str, reason: str, prov: Provenance) -> list[tuple[str, str]]:
    """Mark everything that depends, directly or not, on (root_type, root_id) as stale."""
    marked: list[tuple[str, str]] = []
    queue = [(root_type, root_id)]
    seen = set(queue)
    while queue:
        kind, row_id = queue.pop(0)
        dependents = db.query(
            "SELECT dependent_type, dependent_id FROM dependency "
            "WHERE project_id = ? AND depends_on_type = ? AND depends_on_id = ?",
            (project_id, kind, row_id),
        )
        if kind == "metric":
            dependents += [
                {"dependent_type": "claim", "dependent_id": r["claim_id"]}
                for r in db.query(
                    "SELECT claim_id FROM claim_evidence WHERE project_id = ? AND metric_id = ?",
                    (project_id, row_id),
                )
            ]
        for dep in dependents:
            key = (dep["dependent_type"], dep["dependent_id"])
            if key in seen:
                continue
            seen.add(key)
            if _mark_stale(db, key[0], key[1], reason, prov):
                marked.append(key)
            queue.append(key)
    return marked


def correct_metric(
    db: Database, project_id: str, metric_id: str, new_value: float, reason: str, prov: Provenance,
    *, formula_ref: str | None = None, formula_sha256: str | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    """Supersede a metric and invalidate its dependents. Returns (new metric id, stale items)."""
    prov.validate()
    if not reason.strip():
        raise ValueError("a correction needs a reason")
    with db.tx():
        old = db.one("SELECT * FROM metric WHERE id = ? AND project_id = ?", (metric_id, project_id))
        if old is None:
            raise KeyError(f"metric {metric_id} not found in project {project_id}")
        if old["status"] != "current":
            raise ValueError("only the current metric can be corrected")
        new_id = store.insert(
            db, "metric",
            {
                "project_id": project_id, "run_id": old["run_id"],
                "predictions_artifact_id": old["predictions_artifact_id"], "name": old["name"],
                "value": float(new_value), "scale": old["scale"], "n_obs": old["n_obs"],
                "formula_ref": formula_ref or old["formula_ref"],
                "formula_sha256": formula_sha256 or old["formula_sha256"],
                "supersedes_id": metric_id, "correction_reason": reason,
            },
            prov, audit_action="correct:metric",
        )
        db.execute("UPDATE metric SET status = 'superseded' WHERE id = ?", (metric_id,))
        stale = propagate(db, project_id, "metric", metric_id, f"metric {metric_id} corrected: {reason}", prov)
    return new_id, stale


def recompute_run(db: Database, project_id: str, run_id: str, home: str | Path, prov: Provenance) -> list[dict]:
    """Recompute a run's metrics from its saved predictions with the current formulas.

    A metric whose value or formula changed is superseded and its dependents invalidated.
    """
    corrections = []
    rows = db.query(
        "SELECT m.*, a.uri, a.sha256 AS table_sha256 FROM metric m JOIN artifact a ON a.id = m.predictions_artifact_id "
        "WHERE m.project_id = ? AND m.run_id = ? AND m.status = 'current'",
        (project_id, run_id),
    )
    frames: dict[str, object] = {}
    for row in rows:
        path = Path(home) / row["uri"]
        if sha256_file(path) != row["table_sha256"]:
            raise RuntimeError(f"prediction table of run {run_id} no longer matches its recorded hash")
        if row["uri"] not in frames:
            frames[row["uri"]] = read_table(path)
        fresh = metrics.from_predictions(frames[row["uri"]], names=(row["name"],))[row["name"]]
        same_value = abs(fresh["value"] - row["value"]) <= 1e-12 * max(1.0, abs(fresh["value"]))
        if same_value and fresh["formula_sha256"] == row["formula_sha256"]:
            continue
        reason = "formula changed" if not same_value or fresh["formula_sha256"] != row["formula_sha256"] else "recomputed"
        new_id, stale = correct_metric(
            db, project_id, row["id"], fresh["value"], reason, prov,
            formula_ref=fresh["formula_ref"], formula_sha256=fresh["formula_sha256"],
        )
        corrections.append({"old": row["id"], "new": new_id, "name": row["name"],
                            "old_value": row["value"], "new_value": fresh["value"], "stale": stale})
    return corrections
