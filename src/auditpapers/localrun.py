"""One run made on this machine: predict, save the table, compute the metrics from the file.

This is the path the pilot takes for every model it runs (`pilot.run_pilot`), taken out of
it unchanged so that a run of a study's grid is recorded the same way:

  a run whose metrics would carry another scale than the one they are computed on (`SCALE`)
    is refused before anything is written
  the run row is written first, as `running`
  the predictions are checked against their contract; a table that fails is quarantined
  the table is written, hashed, and read back: the metrics come from the file on disk
  the run manifest is written beside it
  the saved predictions go through the temporal-leakage check
  the run ends `completed`, or `failed` if anything above raised, and the error goes on; the
    entry `run:failed` of the audit log keeps why (`reason`), an interruption included

Nothing here concludes: no claim, no analysis, no comparison with a published value.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import audit, contracts, leakage, metrics, store
from .db import Database
from .hashing import sha256_file, sha256_json
from .ids import new_id, utcnow
from .predictions import predictions_frame
from .provenance import Provenance
from .security.redact import redact_and_cut
from .tables import read_table, write_table

# The audit log keeps a text of up to this many characters as words, and a longer one as its hash.
REASON_CHARS = audit.MAX_STRING
# The scale the metrics are computed on: the table holds the series scaled with the statistics of its
# training rows (`data.windows.prepare`). No code here turns predictions back to the original scale.
SCALE = "standardized"
_MARK = "[REDACTED"                # how the mark a redaction leaves begins: [REDACTED] or [REDACTED:<rule>]


def reason(error: BaseException) -> str:
    """Why a run failed, short enough for the audit log to keep it as words."""
    if not isinstance(error, Exception):            # Ctrl+C, a closed window, an exit asked for
        said = f"interrupted ({type(error).__name__})"
    else:
        said = f"{type(error).__name__}: {error}" if str(error) else type(error).__name__
    return as_words(said)


def as_words(said: str) -> str:
    """``said`` as the audit log keeps it in words: redacted first, then cut to `REASON_CHARS`.

    In that order (security/redact.py): a secret the cut falls in is too short to be recognized once
    cut, and its first characters would stay in the log. A cut that falls inside the mark a redaction
    left drops the mark too: the log redacts again what it is given, and half a mark after the name
    of a credential would be marked again, longer than the log keeps as words.
    """
    cut = redact_and_cut(said, REASON_CHARS)
    mark = cut.rfind("[")
    left = cut[mark:] if mark >= 0 else ""
    half = "]" not in left and (left.startswith(_MARK) or _MARK.startswith(left))
    return cut[:mark].rstrip() if left and half else cut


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
    split: Any                     # the split the leak check is run against
    prepared: Any                  # `data.windows.prepare`: scaler, split, windows
    test_origins: np.ndarray
    y_test: np.ndarray
    channels: list[str]
    lookback: int
    horizon: int
    metric_names: tuple[str, ...]
    metric_scale: str
    leak_variant: str | None       # a leak planted on purpose, written in the run manifest
    error: type[Exception]         # what a table that cannot be trusted is raised as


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
            record = contracts.quarantine_payload(s.home / "quarantine", "predictions", frame, errors)
            store.insert(db, "quarantine_item", {"project_id": s.project_id, **record}, run_prov)
            raise s.error(f"predictions of {run_id} failed their contract and were quarantined: {errors}")
        path, fmt = write_table(frame, s.home / "runs" / run_id / "predictions")
        table_sha = sha256_file(path)
        uri = path.relative_to(s.home).as_posix()
        artifact_id = store.insert(db, "artifact", {
            "project_id": s.project_id, "run_id": run_id, "kind": "predictions", "uri": uri,
            "sha256": table_sha, "format": fmt, "bytes": path.stat().st_size,
        }, run_prov)
        # Metrics come from the file on disk, never from the arrays in memory or a training log.
        if sha256_file(path) != table_sha:
            raise s.error("prediction table changed between write and read")
        saved = read_table(path)
        computed = metrics.from_predictions(saved, names=s.metric_names)
        metric_ids = {}
        for name, item in computed.items():
            metric_ids[name] = store.insert(db, "metric", {
                "project_id": s.project_id, "run_id": run_id, "predictions_artifact_id": artifact_id,
                "name": name, "value": item["value"], "scale": s.metric_scale,
                "n_obs": item["n_obs"], "formula_ref": item["formula_ref"],
                "formula_sha256": item["formula_sha256"],
            }, run_prov)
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
        store.insert(db, "artifact", {
            "project_id": s.project_id, "run_id": run_id, "kind": "log",
            "uri": manifest_path.relative_to(s.home).as_posix(), "sha256": sha256_file(manifest_path),
            "format": "json", "bytes": manifest_path.stat().st_size,
        }, run_prov)
        leak_findings = leakage.check_predictions(saved, s.values, s.split, s.lookback, s.horizon, s.channels)
    except BaseException as error:
        db.execute("UPDATE run SET status = 'failed', finished_at = ? WHERE id = ?", (utcnow(), run_id))
        audit.append(db, actor=s.actor, action="run:failed", subject_type="run", subject_id=run_id,
                     project_id=s.project_id, details={"reason": reason(error)})
        raise
    db.execute("UPDATE run SET status = 'completed', finished_at = ? WHERE id = ?", (utcnow(), run_id))
    audit.append(db, actor=s.actor, action="run:completed", subject_type="run", subject_id=run_id,
                 project_id=s.project_id, details={"predictions_sha256": table_sha})
    return {"run_id": run_id, "model": model_name, "seed": seed, "predictions_sha256": table_sha,
            "predictions_uri": uri, "predictions_format": fmt, "config_sha256": config_sha,
            "metrics": {k: v["value"] for k, v in computed.items()}, "metric_ids": metric_ids,
            "training": train_info, "frame": saved, "leak_findings": leak_findings}
