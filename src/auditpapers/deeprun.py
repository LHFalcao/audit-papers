"""A training job that came back, recorded as a run.

`training.patchtst_return` checks whether a return can be trusted (the job trained on the
windows cut here, and its predictions are numbers of the right shape) and gives the arrays
`record` scores. It loads an ETT file, so only a PatchTST job on an ETT dataset can be
recorded here; the channel names are `ETT_COLUMNS` for that reason. `record` writes what
that check found where a run of the pilot is written: a run row, the predictions as the
project's prediction table, the metrics computed here from that table, and the returned
files beside them. From then on a metric of a deep model is traced and recomputed like any
other (`lineage`, `invalidation.recompute_run`).

What a run row means here:
  code_tree_sha256  the code that trained (the package's code folder, the hash of the job)
  code_commit       the commit of this project that checked and scored the return
  code_dirty        whether this project's tree had changes when it checked and scored
  env_json          `trained_on` (what the job said of its machine) and `scored_on` (here)
  config_json       the job file as it was sent, and the key of the job
  executor          where it trained, as the caller names it
  plan_key          the planned run of a study it answers, when the caller names one

In the run manifest, `code.tree_sha256` is the job's code, as in the column, unlike a local
run where it is this package: the scoring code is known by its commit and dirty flag only.

A return that fails its check is recorded too, as a failed run with the reason and no
metric: a seed that is missing from a grid has to be visible. Nothing is concluded here:
no claim is written, and a number is compared with a published one only by a protocol
whose targets a human confirmed.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from . import audit, contracts, leakage, localrun, metrics, store, training
from . import protocol as protocol_mod
from .codestate import code_state, environment
from .data.ett import ETT_COLUMNS
from .db import Database
from .executors.base import ExecutorError
from .hashing import sha256_file, sha256_json, sha256_tree
from .ids import new_id, utcnow
from .predictions import predictions_frame
from .provenance import Provenance
from .tables import read_table, write_table

ACTOR = "tool:deeprun"
MODEL = "PatchTST"
EXPERIMENT = "deep-runs"
METRICS = ("mse", "mae")


def _get_or_create(db: Database, table: str, match: dict, row: dict, prov: Provenance) -> str:
    clauses = " AND ".join(f"{k} = ?" for k in match)
    found = db.one(f"SELECT id FROM {table} WHERE {clauses}", list(match.values()))  # nosec B608
    return found["id"] if found else store.insert(db, table, {**match, **row}, prov)


def _keep(db: Database, home: Path, project_id: str, run_id: str, path: Path, prov: Provenance) -> None:
    """One file under the home, as a log artifact of the run."""
    store.insert(db, "artifact", {
        "project_id": project_id, "run_id": run_id, "kind": "log", "uri": path.relative_to(home).as_posix(),
        "sha256": sha256_file(path), "format": path.suffix.lstrip("."), "bytes": path.stat().st_size,
    }, prov)


def record(db: Database, home: str | Path, returned_dir: str | Path, package_root: str | Path, *,
           dataset_manifest: str | Path, protocol_dir: str | Path, executor: str, key: str,
           repo_root: str | Path | None = None, model_name: str = MODEL, experiment: str = EXPERIMENT,
           plan_key: str | None = None, contract: str = "protocol", role: str = "paper",
           metric_names: tuple[str, ...] = METRICS) -> dict:
    """Record one return of the training job. The same return is recorded once.

    ``returned_dir``      the folder of the files the job returned (`training.OUTPUTS`)
    ``package_root``      the package that was sent: its `data/job.json` and the code folder
                          whose hash is the run's `code_tree_sha256`
    ``dataset_manifest``  the manifest of the dataset; the file must be in this home's bronze
                          layer and be the one the job was written for (else ``ExecutorError``,
                          and nothing is written)
    ``protocol_dir``      gives the project and the protocol the experiment hangs from; it is
                          not what the run is judged against
    ``executor``          where the job trained, as the caller names it; a job recorded under
                          one name is refused under another
    ``key``               the key of the job, kept in the run's config beside the job file
    ``repo_root``         the checkout whose commit is the run's `code_commit` (None: the
                          checkout this package is installed from)
    ``model_name``        the name of the model's row
    ``experiment``        the name of the experiment's row
    ``plan_key``          the key of the planned run this return answers (`design.runs`,
                          `design.tuning`); a return already recorded keeps the key it was
                          recorded with, and another key for it is refused
    ``contract``          the kind of protocol in ``protocol_dir`` (a study's is `study_protocol`)
    ``role``              the role the model's row is given if this is its first run
    ``metric_names``      the metrics computed from the prediction table; a study names its own

    Returns a dict with ``run_id``, ``status`` (`completed` or `failed`), ``already`` (the
    return was recorded before this call), ``reason`` (why the check refused it, or None),
    ``project_id``, ``experiment_id``, ``metrics`` and ``metric_ids`` (empty for a failed run),
    and ``leak_findings``. ``leak_findings`` is empty for a failed run and for a return
    recorded before; ``predictions_sha256`` and ``predictions_uri`` are present only for a run
    completed in this call.
    """
    home, returned_dir, package_root = Path(home), Path(returned_dir), Path(package_root)
    description = json.loads((package_root / "data" / "job.json").read_text(encoding="utf-8"))
    if plan_key is not None and isinstance(description.get("plan"), dict):
        staged_plan_key = description["plan"].get("key")
        if staged_plan_key != plan_key:
            raise ValueError(f"plan key {plan_key!r} does not match the package's planned run {staged_plan_key!r}")
    proto = protocol_mod.load(protocol_dir, contract)
    # Whether the dataset is here, and is the file the job was written for, says nothing about the
    # return: asked before the check, so that a home with no dataset records no failed run and
    # spends no attempt of a planned run.
    manifest, _ = training.dataset_of_job(home, dataset_manifest, description)
    try:
        checked, reason = training.patchtst_return(returned_dir, package_root, home,
                                                   dataset_manifest=dataset_manifest), None
    except ExecutorError as error:
        checked, reason = None, str(error)
    returned = {name: sha256_file(returned_dir / name) for name in training.OUTPUTS
                if (returned_dir / name).is_file()}
    config = {"job": description, "job_key": key}
    config_sha = sha256_json(config)
    # What makes two calls the same return: the job, where it ran, the files, the verdict.
    source = "return:" + sha256_json({"config": config_sha, "executor": executor, "returned": returned,
                                      "reason": reason})
    run_id = new_id("run")
    prov = Provenance(ACTOR, source, run_ref=run_id)
    code = code_state(repo_root)
    trained_by = sha256_tree(package_root / "code", patterns=("**/*.py",))
    env = {"trained_on": checked["machine"] if checked else None, "scored_on": environment()}
    with db.tx():
        project_id = store.ensure_project(db, store.project_name(proto.body), prov)
        before = db.one("SELECT id, status, experiment_id, plan_key FROM run WHERE project_id = ? AND source = ?",
                        (project_id, source))
        if before:
            if plan_key is not None and plan_key != before["plan_key"]:
                raise ValueError(f"this return is already recorded as run {before['id']}, which answers "
                                 f"{before['plan_key'] or 'no planned run'}: a run's plan key never changes")
            return _recorded(db, project_id, before, reason)
        elsewhere = db.one("SELECT id, executor FROM run WHERE project_id = ? AND config_sha256 = ? "
                           "AND executor <> ? AND source LIKE ? LIMIT 1",
                           (project_id, config_sha, executor, "return:%"))   # the pattern as a parameter: PostgreSQL
        if elsewhere:
            raise ValueError(f"this job is already recorded as trained at {elsewhere['executor']!r} "
                             f"(run {elsewhere['id']}): a job has one place, and {executor!r} is another name")
        dataset_id = _get_or_create(
            db, "dataset", {"project_id": project_id, "sha256": manifest["sha256"]},
            {"name": manifest["name"], "kind": "real", "license": manifest.get("license", "not stated"),
             "origin": manifest["origin"]["url"], "split_json": description["split"]}, prov)
        protocol_id = _get_or_create(
            db, "protocol", {"project_id": project_id, "sha256": proto.sha256},
            {"name": proto.body["id"], "version": proto.body["version"], "signed": proto.signed,
             "body_json": proto.body}, prov)
        experiment_id = _get_or_create(
            db, "experiment", {"project_id": project_id, "name": experiment, "protocol_id": protocol_id},
            {"protocol_signed": proto.signed, "branch": None}, prov)
        model_id = _get_or_create(
            db, "model", {"project_id": project_id, "name": model_name},
            {"role": role, "config_json": {"third_party": description["third_party"],
                                              "model": description["model"]}}, prov)
        store.insert(db, "run", {
            "id": run_id, "project_id": project_id, "experiment_id": experiment_id, "model_id": model_id,
            "dataset_id": dataset_id, "status": "running" if checked else "failed", "seed": description["seed"],
            "config_json": config, "config_sha256": config_sha, "code_commit": code["commit"],
            "code_tree_sha256": trained_by, "code_dirty": code["dirty"], "env_json": env,
            "executor": executor, "started_at": utcnow(), "finished_at": None if checked else utcnow(),
            "plan_key": plan_key,
        }, prov)
        folder = home / "runs" / run_id
        (folder / "returned").mkdir(parents=True, exist_ok=True)
        for name in returned:
            shutil.copyfile(returned_dir / name, folder / "returned" / name)
            _keep(db, home, project_id, run_id, folder / "returned" / name, prov)
        if not checked:
            failure = folder / "failure.json"
            failure.write_text(json.dumps({"reason": reason, "returned": returned, "job_key": key},
                                          indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _keep(db, home, project_id, run_id, failure, prov)
            audit.append(db, actor=ACTOR, action="run:failed", subject_type="run", subject_id=run_id,
                         project_id=project_id, details={"reason": reason})
            return {"run_id": run_id, "status": "failed", "already": False, "reason": reason,
                    "project_id": project_id, "experiment_id": experiment_id, "metrics": {}, "metric_ids": {},
                    "leak_findings": []}
    try:
        found = _score(db, home, project_id, run_id, model_name, checked, description, manifest, proto, config,
                       config_sha, {**code, "tree_sha256": trained_by}, env, prov, tuple(metric_names))
    except BaseException as error:
        localrun.end_failed(db, run_id, ACTOR, project_id, error)
        raise
    return {"run_id": run_id, "status": "completed", "already": False, "reason": None,
            "project_id": project_id, "experiment_id": experiment_id, **found}


def _score(db: Database, home: Path, project_id: str, run_id: str, model_name: str, checked: dict,
           description: dict, manifest: dict, proto, config: dict, config_sha: str, code: dict, env: dict,
           prov: Provenance, metric_names: tuple[str, ...] = METRICS) -> dict:
    """The prediction table, the metrics computed from the file, the manifest, the leak check, the end.

    The run is ended "completed" in the transaction of its metrics: a run cannot keep current
    metrics and never have ended (a busy database between two commits would leave that).
    """
    horizon, lookback = description["horizon"], description["lookback"]
    channels = list(ETT_COLUMNS)
    frame = predictions_frame(run_id, model_name, checked["origins"], checked["targets"], checked["predictions"],
                              channels)
    errors = contracts.prediction_errors(frame, horizon=horizon)
    if errors:
        raise ExecutorError(f"the predictions of {run_id} failed their contract: {errors}")
    path, fmt = write_table(frame, home / "runs" / run_id / "predictions")
    table_sha = sha256_file(path)
    uri = path.relative_to(home).as_posix()
    # Metrics come from the file on disk, never from the arrays in memory or the job's log.
    saved = read_table(path)
    computed = metrics.from_predictions(saved, names=metric_names)
    prepared = checked["prepared"]
    # The leak check comes before any row: a return that breaks here leaves no metric that reads as current.
    findings = leakage.check_predictions(saved, checked["values"], prepared.split, lookback, horizon, channels)
    with db.tx():
        artifact_id = store.insert(db, "artifact", {
            "project_id": project_id, "run_id": run_id, "kind": "predictions", "uri": uri, "sha256": table_sha,
            "format": fmt, "bytes": path.stat().st_size,
        }, prov)
        metric_ids = {
            name: store.insert(db, "metric", {
                "project_id": project_id, "run_id": run_id, "predictions_artifact_id": artifact_id, "name": name,
                "value": item["value"], "scale": "standardized", "n_obs": item["n_obs"],
                "formula_ref": item["formula_ref"], "formula_sha256": item["formula_sha256"],
            }, prov) for name, item in computed.items()}
        summary = checked["summary"]
        run_manifest = contracts.validate("run_manifest", {
            "run_id": run_id, "model": model_name, "seed": description["seed"], "config": config,
            "config_sha256": config_sha, "dataset_sha256": manifest["sha256"], "protocol_sha256": proto.sha256,
            "code": code, "environment": env, "scaler": prepared.scaler.to_dict(),
            "split": prepared.split.to_dict(),
            "predictions": {"uri": uri, "sha256": table_sha, "format": fmt, "rows": len(saved)},
            "training": {name: summary[name] for name in (
                "epochs_asked", "epochs_run", "best_epoch", "best_val_loss", "stopped_early", "seconds",
                "parameters", "predictions_sha256")},
            "leak_variant": None,
        })
        manifest_path = home / "runs" / run_id / "manifest.json"
        manifest_path.write_text(json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _keep(db, home, project_id, run_id, manifest_path, prov)
        localrun.end_run(db, run_id, "completed", actor=ACTOR, project_id=project_id,
                         details={"predictions_sha256": table_sha})
    return {"metrics": {name: item["value"] for name, item in computed.items()}, "metric_ids": metric_ids,
            "predictions_sha256": table_sha, "predictions_uri": uri, "leak_findings": list(findings)}


def _recorded(db: Database, project_id: str, run: dict, reason: str | None) -> dict:
    """What was recorded the first time this return was given."""
    rows = db.query("SELECT id, name, value FROM metric WHERE project_id = ? AND run_id = ? AND status = 'current'",
                    (project_id, run["id"]))
    return {"run_id": run["id"], "status": run["status"], "already": True, "reason": reason,
            "project_id": project_id, "experiment_id": run["experiment_id"],
            "metrics": {r["name"]: r["value"] for r in rows}, "metric_ids": {r["name"]: r["id"] for r in rows},
            "leak_findings": []}
