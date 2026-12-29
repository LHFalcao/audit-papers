"""Corrections and staleness.

A metric is never edited. A correction inserts a superseding row, and every
conclusion, figure and report that depended on the old number is marked stale.
Nothing is deleted, so the old chain stays queryable.

A request on what went stale is cancelled (ADR-005: any change cancels the approval): the approval
asked for a build that went stale, whether it still waits or was already approved, and the gate 4
requests still waiting on the conclusions of an experiment one of whose claims went stale.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

from . import approvals, audit, metrics, store
from .db import Database
from .hashing import sha256_file
from .provenance import Provenance
from .tables import read_table

# The actor a recomputation of a run's metrics is recorded under.
ACTOR = "tool:metrics"
# The kinds whose table has a stale column; the kind is the name of the table.
_STALE_KINDS = frozenset({"claim", "artifact", "statement", "manuscript_build"})
# The kinds a change reaches when it touches only what a manuscript says: the manuscript text
# written on the changed row and the builds made from that text. Passed as ``only`` to
# ``propagate`` and ``reach`` by a change that leaves reports and other dependents as they are.
MANUSCRIPT_TEXT = frozenset({"statement", "manuscript_build"})


def _mark_stale(db: Database, kind: str, row_id: str, reason: str, prov: Provenance,
                project_id: str | None = None) -> bool:
    if kind not in _STALE_KINDS:
        return False
    changed = db.execute(
        f"UPDATE {kind} SET stale = 1, stale_reason = ? WHERE id = ? AND stale = 0", (reason, row_id)  # nosec B608
    )
    if changed:
        # The entry is the only record of who marked the row and when: it names the project, so
        # that a reading of the log by project finds it.
        audit.append(db, actor=prov.actor, action="mark_stale", subject_type=kind, subject_id=row_id,
                     project_id=project_id, details={"reason": reason, "run_ref": prov.run_ref})
        if kind == "manuscript_build":
            _cancel_approvals(db, row_id, reason, prov)
        elif kind == "claim":
            _cancel_conclusions(db, row_id, reason, prov)
    return bool(changed)


def _cancel_approvals(db: Database, row_id: str, reason: str, prov: Provenance) -> None:
    """Cancel the approval asked for a build that went stale: it was asked for a text that no longer holds."""
    canceller = Provenance("tool:invalidation", f"manuscript_build:{row_id}", run_ref=prov.run_ref or row_id)
    for row in db.query("SELECT id FROM approval WHERE subject_type = 'manuscript_build' AND subject_id = ? "
                        "AND state IN ('waiting', 'approved')", (row_id,)):
        approvals.invalidate(db, row["id"], f"the build is stale: {reason}", canceller)


def _cancel_conclusions(db: Database, claim_id: str, reason: str, prov: Provenance) -> None:
    """Cancel the gate 4 requests waiting on the conclusions of the experiment of a claim that went stale.

    Such a request hashed the claims that stood when it was made: once one of them is stale,
    what it would approve is no longer what the database holds.
    """
    claim = db.one("SELECT project_id, experiment_id FROM claim WHERE id = ?", (claim_id,))
    if claim is None or claim["experiment_id"] is None:
        return
    canceller = Provenance("tool:invalidation", f"claim:{claim_id}", run_ref=prov.run_ref or claim_id)
    for row in db.query("SELECT id FROM approval WHERE project_id = ? AND gate = 4 AND action = 'approve_conclusions' "
                        "AND subject_type = 'experiment' AND subject_id = ? AND state = 'waiting'",
                        (claim["project_id"], claim["experiment_id"])):
        approvals.invalidate(db, row["id"], f"a claim of these conclusions is stale: {reason}", canceller)


def propagate(db: Database, project_id: str, root_type: str, root_id: str, reason: str, prov: Provenance,
              *, only: Collection[str] | None = None) -> list[tuple[str, str]]:
    """Mark everything that depends, directly or not, on (root_type, root_id) as stale.

    ``only`` names the kinds of dependents the change reaches, for a change that leaves the others
    as true as they were (a claim judged again with another grade reaches the statements written
    on its grade, not a report that lists the claim). A dependent of another kind is neither
    marked nor followed. Without it every dependent is reached, as a correction needs.

    Returns the dependents it marked, in the order they were reached. Call it inside the
    transaction of the change: each mark, its audit entry and the requests it cancels are one
    unit only there, since this function opens no transaction of its own.
    """
    marked = []
    for kind, row_id in _dependents(db, project_id, root_type, root_id, only):
        if _mark_stale(db, kind, row_id, reason, prov, project_id):
            marked.append((kind, row_id))
    return marked


def reach(db: Database, project_id: str, root_type: str, root_id: str,
          *, only: Collection[str] | None = None) -> list[tuple[str, str]]:
    """What ``propagate`` would mark stale now: the dependents that are not stale yet. Reads only."""
    found = []
    for kind, row_id in _dependents(db, project_id, root_type, root_id, only):
        if kind in _STALE_KINDS and db.one(f"SELECT 1 AS fresh FROM {kind} WHERE id = ? AND stale = 0", (row_id,)):  # nosec B608
            found.append((kind, row_id))
    return found


def _dependents(db: Database, project_id: str, root_type: str, root_id: str,
                only: Collection[str] | None) -> list[tuple[str, str]]:
    """Everything that depends, directly or not, on a row, in the order it is reached."""
    reached: list[tuple[str, str]] = []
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
            if key in seen or (only is not None and key[0] not in only):
                continue
            seen.add(key)
            reached.append(key)
            queue.append(key)
    return reached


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


class FormulaGone(RuntimeError):
    """A current metric is named after a formula this code no longer has, so it cannot be recomputed.

    It is a stop like a prediction table that changed (a ``RuntimeError``), with another cause: no
    file is involved, and a caller that tells the owner what to do next must tell the two apart.
    """


def recompute_run(db: Database, project_id: str, run_id: str, home: str | Path, prov: Provenance) -> list[dict]:
    """Recompute a run's metrics from its saved predictions with the current formulas.

    A metric whose value or formula changed is superseded and its dependents invalidated. A metric
    whose name has no formula in this code now stops the call before anything is recomputed
    (``FormulaGone``). Each
    prediction table is hashed and read once. Each correction is its own transaction: a table that
    no longer matches its recorded hash stops the call there, and the corrections made before it
    in the same call stay on record.
    """
    corrections = []
    rows = db.query(
        "SELECT m.*, a.uri, a.sha256 AS table_sha256 FROM metric m JOIN artifact a ON a.id = m.predictions_artifact_id "
        "WHERE m.project_id = ? AND m.run_id = ? AND m.status = 'current'",
        (project_id, run_id),
    )
    unknown = sorted({row["name"] for row in rows} - set(metrics.METRICS))
    if unknown:
        raise FormulaGone(f"metric {', '.join(unknown)} of run {run_id} has no formula in this code now: "
                          "nothing was recomputed and no file was read")
    # Two artifact rows may name one file with different recorded hashes: each pair is checked.
    frames: dict[tuple[str, str], object] = {}
    for row in rows:
        key = (row["uri"], row["table_sha256"])
        if key not in frames:
            path = Path(home) / row["uri"]
            if sha256_file(path) != row["table_sha256"]:
                raise RuntimeError(f"prediction table of run {run_id} no longer matches its recorded hash")
            frames[key] = read_table(path)
        fresh = metrics.from_predictions(frames[key], names=(row["name"],))[row["name"]]
        same_value = fresh["value"] == row["value"]
        if same_value and fresh["formula_sha256"] == row["formula_sha256"]:
            continue
        reason = "formula changed" if fresh["formula_sha256"] != row["formula_sha256"] else "stored value differs"
        new_id, stale = correct_metric(
            db, project_id, row["id"], fresh["value"], reason, prov,
            formula_ref=fresh["formula_ref"], formula_sha256=fresh["formula_sha256"],
        )
        corrections.append({"old": row["id"], "new": new_id, "name": row["name"],
                            "old_value": row["value"], "new_value": fresh["value"], "stale": stale})
    return corrections
