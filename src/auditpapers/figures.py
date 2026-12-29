"""Standard figures, each tied to the runs that produced its data (E5-08).

A figure is an artifact. It is drawn only from saved prediction tables and
stored metrics, and it records a dependency on every metric and prediction
table it shows, so correcting a metric marks the figure stale. The metrics of
a figure are the experiment's results, read by `results.final_metrics`: the
current values of its completed final runs, never the test metric of a tuning run.

matplotlib is optional (extra "figures"). Importing this module without it works;
calling a drawing function raises FiguresUnavailable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import store
from .db import Database
from .hashing import sha256_file
from .provenance import Provenance
from .results import final_metrics
from .tables import read_table

ACTOR = "tool:figures"


class FiguresUnavailable(RuntimeError):
    """matplotlib, an optional extra, is not installed, so no figure can be drawn."""


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise FiguresUnavailable("matplotlib is not installed: `uv sync --extra figures`") from error
    return plt


def _save(plt, fig, folder: Path, stem: str) -> tuple[Path, bool]:
    """Write the figure under a name that holds the hash of its bytes; says whether the file is new.

    A figure drawn again from other records is another file: the file of an earlier figure, whose
    hash an artifact row keeps, is never written over.
    """
    folder.mkdir(parents=True, exist_ok=True)
    drawn = folder / f".{stem}.drawing.png"
    try:
        fig.savefig(drawn, bbox_inches="tight", metadata={"Software": "auditpapers"})
    finally:
        plt.close(fig)
    path = folder / f"{stem}-{sha256_file(drawn)[:16]}.png"
    new = not path.is_file()
    if new:
        drawn.replace(path)
    else:
        drawn.unlink()
    return path, new


def _record_figure(db: Database, project_id: str, home: Path, path: Path, depends_on: list[tuple[str, str]],
                   prov: Provenance, *, new: bool) -> str:
    """Record the figure at `path` and one dependency per row it shows, in one transaction.

    If the record fails and `new` says `_save` has just written the file, the file is removed:
    no row names it, so it is not left behind.
    """
    try:
        with db.tx():
            artifact_id = store.insert(db, "artifact", {
                "project_id": project_id, "run_id": None, "kind": "figure",
                "uri": path.relative_to(home).as_posix(), "sha256": sha256_file(path), "format": "png",
                "bytes": path.stat().st_size,
            }, prov)
            for kind, row_id in depends_on:
                store.insert(db, "dependency", {
                    "project_id": project_id, "dependent_type": "artifact", "dependent_id": artifact_id,
                    "depends_on_type": kind, "depends_on_id": row_id}, prov)
    except BaseException:
        if new:
            path.unlink(missing_ok=True)
        raise
    return artifact_id


def metric_by_run(db: Database, project_id: str, experiment_id: str, home: str | Path, *, metric: str = "mse") -> dict:
    """One point per final run, grouped by model, from the current stored metrics.

    The points are the experiment's results (`results.final_metrics`): a study's tuning runs,
    whose test metrics the choice of the point does not look at, and runs that did not
    complete are not drawn.
    """
    plt = _pyplot()
    home = Path(home)
    rows = final_metrics(db, project_id, experiment_id=experiment_id, metric=metric)
    if not rows:
        raise ValueError(f"experiment {experiment_id} has no current '{metric}' metric of a completed final run")
    models = sorted({r["model"] for r in rows})
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=120)
    for position, name in enumerate(models):
        values = [r["value"] for r in rows if r["model"] == name]
        ax.scatter([position] * len(values), values, s=28, zorder=3)
        ax.hlines(float(np.mean(values)), position - 0.25, position + 0.25, linewidth=1.5)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models)
    ax.set_ylabel(metric.upper())
    ax.set_title(f"{metric.upper()} per run (line: mean) - {experiment_id}", fontsize=9)
    ax.grid(axis="y", linewidth=0.4)
    path, new = _save(plt, fig, home / "figures" / experiment_id, f"{metric}_by_run")
    prov = Provenance(ACTOR, f"experiment:{experiment_id}", run_ref=experiment_id)
    artifact_id = _record_figure(db, project_id, home, path, [("metric", r["metric_id"]) for r in rows], prov, new=new)
    return {"artifact_id": artifact_id, "path": path.as_posix(), "metric_ids": [r["metric_id"] for r in rows]}


def forecast_example(db: Database, project_id: str, run_id: str, home: str | Path, *, channel: str | None = None,
                     origin: int | None = None) -> dict:
    """Forecast against the truth for one origin and one channel, read from the saved prediction table."""
    plt = _pyplot()
    home = Path(home)
    row = db.one("SELECT id, uri, sha256 FROM artifact WHERE project_id = ? AND run_id = ? AND kind = 'predictions'",
                 (project_id, run_id))
    if row is None:
        raise ValueError(f"run {run_id} has no prediction table in this project")
    table_path = home / row["uri"]
    if not table_path.is_file():
        raise RuntimeError("prediction table is no longer in the home: the figure is not drawn")
    if sha256_file(table_path) != row["sha256"]:
        raise RuntimeError("prediction table no longer matches its recorded hash: the figure is not drawn")
    frame = read_table(table_path)
    # With no channel: that of the table's last row, the last channel of the run (OT for an ETT file).
    channel = channel or str(frame["channel"].iloc[-1])
    origin = int(frame["t0"].min()) if origin is None else int(origin)
    part = frame[(frame["channel"] == channel) & (frame["t0"] == origin)].sort_values("step")
    if part.empty:
        raise ValueError(f"no predictions for channel {channel} at origin {origin}")
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=120)
    ax.plot(part["step"], part["y_true"], label="observed", linewidth=1.4)
    ax.plot(part["step"], part["y_pred"], label="forecast", linewidth=1.4, linestyle="--")
    ax.set_xlabel("step ahead")
    ax.set_ylabel(f"{channel} (standardized)")
    ax.set_title(f"{run_id} - origin {origin}", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(linewidth=0.4)
    path, new = _save(plt, fig, home / "figures" / run_id, f"forecast_{channel}_{origin}")
    prov = Provenance(ACTOR, f"run:{run_id}", run_ref=run_id)
    artifact_id = _record_figure(db, project_id, home, path, [("artifact", row["id"])], prov, new=new)
    return {"artifact_id": artifact_id, "path": path.as_posix(), "predictions_artifact_id": row["id"]}
