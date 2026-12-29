"""The results of a project: the current metrics of its completed final runs, and no other row.

    final_metrics(db, project_id, experiment_id=None, metric=None, real_only=False) -> rows
    summary(rows) -> one row per model and metric: runs, mean, lowest, highest

A view that shows results reads them here, so that it shows what the claims and the
results table are made of. Three kinds of metric rows are not results:

  - a superseded value. A correction (`invalidation.correct_metric`, `metrics recompute`)
    inserts a new row and keeps the old one, so that what was believed at a given time stays
    queryable; only the row whose status is 'current' is the value of record.
  - the test metric of a tuning run. A study's tuning run answers a key of its plan that
    starts with 'tune-' (ADR-054). It records test metrics too, but the choice of the point
    does not look at them, so they are not results (the manuscript refuses to bind one for
    the same reason). The plan key decides, not `config_json.kind`: a run recorded by hand
    does not carry a kind.
  - a metric of a run that did not complete.

A run that answers no plan (the pilot, an agents' experiment, a run recorded before plan
keys existed) is a final run. When two completed runs answer the same key, the first one is
the result, as `conclude` takes it; `study status` reports the repetition.

STATUS: tested on records written by the tests (a correction and a recompute, tuning runs,
a failed run, a repeated key, synthetic and real data). `flow report`, `figures metrics`,
`agentrun.reference_value` and `measure.cell_summary` read their results here.
"""

from __future__ import annotations

import numpy as np

from . import design
from .db import Database

TUNING = design.TUNING_PREFIX     # the prefix of the plan key of a tuning run (design.tuning)


def is_tuning(plan_key: str | None) -> bool:
    """Whether a run with this plan key is a tuning run of a study."""
    return (plan_key or "").startswith(TUNING)


# The run that answers a planned run is the first completed run of its plan key, by the time it
# was made and then by id. The two readers below are the only statement of that rule: one key,
# or every key at once. Both can be narrowed to the runs of one experiment.

def first_completed(db: Database, project_id: str, plan_key: str, experiment_id: str | None = None) -> dict | None:
    """The run that answers this plan key (``id`` and ``experiment_id``), or None when none completed."""
    within, values = _within(experiment_id)
    return db.one("SELECT id, experiment_id FROM run WHERE project_id = ? AND plan_key = ? AND status = 'completed'"  # nosec B608 - constant clause
                  + within + " ORDER BY created_at, id LIMIT 1", (project_id, plan_key, *values))


def first_completed_by_key(db: Database, project_id: str, experiment_id: str | None = None) -> dict[str, str]:
    """The id of the run that answers each plan key that has a completed run."""
    within, values = _within(experiment_id)
    first: dict[str, str] = {}
    for run in db.query("SELECT id, plan_key FROM run WHERE project_id = ? AND status = 'completed' "  # nosec B608 - constant clause
                        "AND plan_key IS NOT NULL" + within + " ORDER BY created_at, id", (project_id, *values)):
        first.setdefault(run["plan_key"], run["id"])
    return first


def _within(experiment_id: str | None) -> tuple[str, tuple]:
    """The clause that keeps the runs of one experiment, with its value; nothing for every experiment.

    The clause is added to the text: a parameter that is only asked whether it is null has no
    type PostgreSQL can tell.
    """
    return (" AND experiment_id = ?", (experiment_id,)) if experiment_id is not None else ("", ())


def final_metrics(db: Database, project_id: str, *, experiment_id: str | None = None, metric: str | None = None,
                  real_only: bool = False) -> list[dict]:
    """The current metrics of the project's completed final runs, by model, then seed, then run.

    Each row: metric_id, metric, value, scale, run_id, seed, plan_key, experiment_id, model,
    dataset_kind. ``experiment_id`` and ``metric`` narrow it; ``real_only`` keeps the runs on
    real data.
    """
    first = first_completed_by_key(db, project_id)
    sql = ("SELECT m.id AS metric_id, m.name AS metric, m.value, m.scale, r.id AS run_id, r.seed, r.plan_key, "
           "r.experiment_id, mo.name AS model, s.kind AS dataset_kind FROM metric m "
           "JOIN run r ON r.id = m.run_id JOIN model mo ON mo.id = r.model_id "
           "JOIN dataset s ON s.id = r.dataset_id "
           "WHERE m.project_id = ? AND r.project_id = m.project_id AND mo.project_id = m.project_id "
           "AND s.project_id = m.project_id AND m.status = 'current' AND r.status = 'completed'")
    params: list = [project_id]
    for clause, value in ((" AND r.experiment_id = ?", experiment_id), (" AND m.name = ?", metric)):
        if value is not None:
            sql += clause
            params.append(value)
    if real_only:
        sql += " AND s.kind = 'real'"
    rows = db.query(sql + " ORDER BY r.created_at, r.id, m.name", params)
    kept = [row for row in rows if not is_tuning(row["plan_key"])
            and (row["plan_key"] is None or first.get(row["plan_key"]) == row["run_id"])]
    return sorted(kept, key=lambda row: (row["model"], row["seed"]))     # stable: runs in the order made


def summary(rows: list[dict]) -> list[dict]:
    """One row per model and metric: how many runs, their mean, the lowest and the highest value."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["model"], row["metric"]), []).append(row)
    found = []
    for (model, name), group in sorted(groups.items()):
        values = [row["value"] for row in group]
        found.append({"model": model, "metric": name, "runs": len({row["run_id"] for row in group}),
                      "mean": float(np.mean(values)), "lowest": min(values), "highest": max(values)})
    return found
