"""One run made on this machine: predict, save the table, compute the metrics from the file.

The path every locally made run takes: the pilot (`pilot.run_pilot`), a study's grid
(`gridrun`) and an agents' execution (`agentrun.execute`, whose model ran in a job of its
own and whose predictions are handed over here):

  a run whose metrics would carry another scale than the one they are computed on (`SCALE`)
    is refused before anything is written
  the run row is written first, as `running`
  the predictions are checked against their contract; a table that fails is quarantined
  the table is written, hashed, and read back: the metrics come from the file on disk
  the run manifest is written beside it
  the saved predictions go through the temporal-leakage check
  nothing is written for the run's results before every step above passed: the table's
    artifact, its metrics, the manifest's artifact and the end of the run (`completed`) are one
    transaction, so a failed run leaves no metric
  a run that raised ends `failed` and the error goes on; the entry `run:failed` of the audit
    log keeps why (`reason`), an interruption included

The steps after the contract are `record`, which a training job that came back takes too
(`deeprun.record`: its table is checked there, and refused without a quarantine).

Nothing here concludes: no claim, no analysis, no comparison with a published value.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import audit, contracts, leakage, metrics, store
from .data.windows import Prepared, Split
from .db import Database
from .hashing import sha256_file, sha256_json
from .ids import new_id, utcnow
from .predictions import predictions_frame
from .provenance import Provenance
from .tables import read_table, write_table

# The audit log keeps a text of up to this many characters as words, and a longer one as its hash.
REASON_CHARS = audit.MAX_STRING
# The scale the metrics are computed on (`metrics.SCALE`): the table holds the series scaled with the
# statistics of its training rows (`data.windows.prepare`). No code here turns predictions back to the
# original scale.
SCALE = metrics.SCALE

def failure_text(error: BaseException) -> str:
    """Why something failed, in one sentence, whole: neither redacted nor cut.

    An error that is not an `Exception` (Ctrl+C, a closed window, an exit asked for) is an
    interruption; any other is named, with its message when it has one.
    """
    if not isinstance(error, Exception):
        return f"interrupted ({type(error).__name__})"
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


def reason(error: BaseException) -> str:
    """Why a run failed, short enough for the audit log to keep it as words."""
    return as_words(failure_text(error))


def as_words(said: str) -> str:
    """``said`` as the audit log keeps it in words (audit.as_words, cut to `REASON_CHARS`)."""
    return audit.as_words(said, REASON_CHARS)


@dataclass(frozen=True)
class Setting:
    """What the runs of one experiment share: where they are written and what they are scored on."""

    home: Path
    actor: str
    source: str                    # the provenance source of every row, e.g. `protocol:<sha256>`
    project_id: str
    experiment_id: str
    dataset_id: str
    dataset_sha256: str
    protocol_sha256: str
    code: dict                     # `codestate.code_state`
    env: dict                      # `codestate.environment`
    values: np.ndarray             # the series as loaded, before scaling: the leak check reads it
    split: Split                   # the split the leak check is run against
    prepared: Prepared             # `data.windows.prepare`: scaler, split, windows
    test_origins: np.ndarray
    y_test: np.ndarray
    channels: list[str]
    lookback: int
    horizon: int
    metric_names: tuple[str, ...]
    metric_scale: str
    leak_variant: str | None       # a leak planted on purpose, written in the run manifest
    error: type[Exception]         # what a table that cannot be trusted is raised as


def end_run(db: Database, run_id: str, status: str, *, actor: str, project_id: str, details: dict) -> None:
    """The end of a run and its entry in the audit log, both or neither.

    The status changes in place, so the entry is the only trace of the change: a status with no
    entry (a kill or a busy database between the two statements) is what this keeps from happening.
    """
    if status not in ("completed", "failed"):
        raise ValueError(f"a run ends completed or failed, not {status}")
    with db.tx():
        db.execute("UPDATE run SET status = ?, finished_at = ? WHERE id = ?", (status, utcnow(), run_id))
        audit.append(db, actor=actor, action=f"run:{status}", subject_type="run", subject_id=run_id,
                     project_id=project_id, details=details)


def end_failed(db: Database, run_id: str, actor: str, project_id: str, error: BaseException) -> None:
    """Record a run as failed on the way out of an error, which stays the error that is raised.

    A failure that cannot itself be written (a busy database) is not raised in its place, and
    leaves the run `running`.
    """
    with contextlib.suppress(Exception):
        end_run(db, run_id, "failed", actor=actor, project_id=project_id, details={"reason": reason(error)})


def execute(db: Database, setting: Setting, *, model_name: str, model_id: str, seed: int, config: dict,
            predict: Callable[[], tuple[np.ndarray, dict | None]], executor: str = "local-cpu",
            plan_key: str | None = None) -> dict:
    """Make one run and record it. Returns what was written, the saved table and the leak findings.

    ``predict`` returns the predictions for ``setting.test_origins`` and what the training
    said of itself (``None`` for a model that is not trained). ``plan_key`` is the planned
    run of a study this run answers; a run that answers no plan carries none.
    """
    s = setting
    if s.metric_scale != SCALE:
        raise s.error(f"the metrics are computed on the {SCALE} series: labelled '{s.metric_scale}', they would "
                      "only relabel those numbers; nothing is run")
    run_id = new_id("run")
    config_sha = sha256_json(config)
    run_prov = Provenance(s.actor, s.source, run_ref=run_id)
    row = {
        "id": run_id, "project_id": s.project_id, "experiment_id": s.experiment_id,
        "model_id": model_id, "dataset_id": s.dataset_id, "status": "running", "seed": seed,
        "config_json": config, "config_sha256": config_sha, "code_commit": s.code["commit"],
        "code_tree_sha256": s.code["tree_sha256"], "code_dirty": s.code["dirty"], "env_json": s.env,
        "executor": executor, "started_at": utcnow(), "finished_at": None,
    }
    if plan_key is not None:
        row["plan_key"] = plan_key
    store.insert(db, "run", row, run_prov)
    try:
        y_pred, train_info = predict()
        frame = predictions_frame(run_id, model_name, s.test_origins, s.y_test, y_pred, s.channels)
        errors = contracts.prediction_errors(frame, horizon=s.horizon)
        if errors:
            refused = contracts.quarantine_payload(s.home / "quarantine", "predictions", frame, errors,
                                                   home=s.home)
            store.insert(db, "quarantine_item", {"project_id": s.project_id, **refused}, run_prov)
            raise s.error(f"predictions of {run_id} failed their contract and were quarantined: {errors}")
        done = record(db, s, run_id=run_id, frame=frame, model_name=model_name, seed=seed, config=config,
                      config_sha=config_sha, train_info=train_info)
    except BaseException as error:
        end_failed(db, run_id, s.actor, s.project_id, error)
        raise
    return {"run_id": run_id, "model": model_name, "seed": seed, "config_sha256": config_sha,
            "training": train_info, **done}


def record(db: Database, setting: Setting, *, run_id: str, frame, model_name: str, seed: int, config: dict,
           config_sha: str, train_info: dict | None) -> dict:
    """Record the results of a run whose row is written and whose predictions passed their contract.

    The one place a run's numbers are written, for a run made here (`execute`) and for a
    training job that came back (`deeprun.record`): the table is written, hashed and read back,
    the metrics come from the file, the run manifest is written beside it, the saved predictions
    go through the leak check, and then one transaction holds the table's artifact, the metrics,
    the manifest's artifact and the end of the run. The caller writes the run row before, checks
    ``frame`` against its contract, and ends the run as failed if this raises.

    Returns ``predictions_sha256``, ``predictions_uri``, ``predictions_format``, ``metrics`` and
    ``metric_ids`` by name, ``frame`` (the saved table as read back) and ``leak_findings``.
    """
    s = setting
    prov = Provenance(s.actor, s.source, run_ref=run_id)
    path, fmt = write_table(frame, s.home / "runs" / run_id / "predictions")
    table_sha = sha256_file(path)
    uri = path.relative_to(s.home).as_posix()
    # Metrics come from the file on disk, never from the arrays in memory or a training log;
    # the file is hashed again after the read, so a table that changed meanwhile is refused.
    saved = read_table(path)
    if sha256_file(path) != table_sha:
        raise s.error("prediction table changed between write and read")
    computed = metrics.from_predictions(saved, names=s.metric_names)
    run_manifest = contracts.validate("run_manifest", {
        "run_id": run_id, "model": model_name, "seed": seed, "config": config,
        "config_sha256": config_sha, "dataset_sha256": s.dataset_sha256,
        "protocol_sha256": s.protocol_sha256, "code": s.code, "environment": s.env,
        "scaler": s.prepared.scaler.to_dict(), "split": s.prepared.split.to_dict(),
        "predictions": {"uri": uri, "sha256": table_sha, "format": fmt, "rows": len(saved)},
        "training": train_info, "leak_variant": s.leak_variant,
    })
    manifest_path = s.home / "runs" / run_id / "manifest.json"
    manifest_path.write_text(json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    leak_findings = leakage.check_predictions(saved, s.values, s.split, s.lookback, s.horizon, s.channels)
    # Everything that can fail is done: the table, its metrics and the manifest are recorded
    # together or not at all, so a run that failed leaves no metric that reads as current.
    metric_ids = {}
    with db.tx():
        artifact_id = store.insert(db, "artifact", {
            "project_id": s.project_id, "run_id": run_id, "kind": "predictions", "uri": uri,
            "sha256": table_sha, "format": fmt, "bytes": path.stat().st_size,
        }, prov)
        for name, item in computed.items():
            metric_ids[name] = store.insert(db, "metric", {
                "project_id": s.project_id, "run_id": run_id, "predictions_artifact_id": artifact_id,
                "name": name, "value": item["value"], "scale": s.metric_scale,
                "n_obs": item["n_obs"], "formula_ref": item["formula_ref"],
                "formula_sha256": item["formula_sha256"],
            }, prov)
        store.insert(db, "artifact", {
            "project_id": s.project_id, "run_id": run_id, "kind": "log",
            "uri": manifest_path.relative_to(s.home).as_posix(), "sha256": sha256_file(manifest_path),
            "format": "json", "bytes": manifest_path.stat().st_size,
        }, prov)
        # The end of the run is written with its metrics: a run cannot keep current metrics
        # and never have ended (a busy database between the two would have left that).
        end_run(db, run_id, "completed", actor=s.actor, project_id=s.project_id,
                details={"predictions_sha256": table_sha})
    return {"predictions_sha256": table_sha, "predictions_uri": uri, "predictions_format": fmt,
            "metrics": {k: v["value"] for k, v in computed.items()}, "metric_ids": metric_ids,
            "frame": saved, "leak_findings": leak_findings}
