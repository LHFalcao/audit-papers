"""An agent-written model, run and recorded: the side that holds the database.

    inputs = load_inputs(protocol_dir, home, data="real")
    ids = setup_project(db, "dlinear-etth1-h96-agents", inputs)
    summary = execute(db, home, ids["project_id"], approval_id, workspace, inputs, runner)

`execute` takes an execution the owner approved at gate 3 and does, in this order:

  1. checks that the working copy is still the code that was approved, and moves the
     approval to "executing" (`approvals.authorize_execution`: a changed artifact or a
     changed protocol cancels the approval instead);
  2. builds the three folders of the job: the code (the files of `analyses/agents/` and
     the three-line entry file), the data (the series and the job description) and an
     empty output folder;
  3. hands them to a runner, which is the disposable container in real use and the same
     harness in-process in tests (agentjob.py);
  4. reads the predictions the job wrote. Everything that makes them evidence happens
     here, outside the container, with the true values the job never had: the table,
     its contract, the hashes, the metrics recomputed from the saved file, the leak
     checks, and the run, artifact and metric rows;
  4b. runs the naive baseline of the protocol (Repeat) on the same test windows, by
     code, and the protocol's statistical comparison of the agent's model against it.
     The comparison is recorded as exploratory, never confirmatory: the model was
     written by an agent and the experiment is assisted;
  5. writes a summary of the execution and moves the approval to "completed", or to
     "failed" with the reason.

`conclude` then turns a completed execution into claims tied to their metrics, has the
deterministic devil's advocate challenge them, and asks for gate 4. It writes no claim
when a leak check found something.

The agents' experiment lives in a project of its own (ADR-027) and every run of it is
marked assisted and exploratory. The record logic follows `pilot.run_pilot`, which does
the same for the in-tree model.

STATUS: tested in-process on synthetic data. `docker_runner` is tested for the command it
builds; no container has been started by it, and nothing ran on the real dataset.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess  # nosec B404 - fixed argv, no shell
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import agentjob, approvals, audit, conclusions, contracts, leakage, metrics, store
from . import protocol as protocol_mod
from .codestate import code_state, environment
from .data import fetch
from .data.ett import load_ett
from .data.synthetic import make_series
from .data.windows import Split, prepare, proportional_split
from .db import Database
from .executors.base import JobSpec
from .executors.local_docker import _name, build_command
from .hashing import sha256_bytes, sha256_file, sha256_json, sha256_tree
from .ids import new_id, utcnow
from .models.naive import repeat_last
from .predictions import predictions_frame
from .provenance import Provenance
from .stats.contract import Design, Unit
from .stats.contract import run as run_stat
from .tables import read_table, write_table

ACTOR = "tool:agentrun"
MODEL_DIR = "analyses/agents"
MODEL_NAME = "AgentModel"
BASELINE_NAME = "Repeat"
JOB_IMAGE = "auditpapers-cpu:1"       # built from the Dockerfile at the root of the repository
Runner = Callable[[Path, Path, Path], bool]


class AgentRunError(RuntimeError):
    """The execution cannot start or cannot be trusted as configured."""


class ModelFailed(AgentRunError):
    """The agent's model failed inside the job: its own error, or a broken interface.

    This is a defect of the code that was written, so the flow sends it back to the
    programmer as a finding. A job that could not run at all (no container, a time
    limit) is not this.
    """


@dataclass(frozen=True)
class Inputs:
    """The cell to run, read by code from the protocol and the stored data."""

    body: dict
    protocol_sha256: str
    protocol_signed: bool
    values: np.ndarray
    split: Split
    lookback: int
    horizon: int
    seeds: tuple
    channels: tuple
    dataset_sha256: str
    dataset_row: dict
    data_kind: str
    deviations: tuple = field(default_factory=tuple)


def load_inputs(protocol_dir: str | Path, home: str | Path, *, data: str = "real",
                synthetic_rows: int = 2400, overrides: dict | None = None) -> Inputs:
    """Read the protocol and the series. Real data needs a signed protocol and stored data."""
    proto = protocol_mod.load(Path(protocol_dir))
    body = proto.body
    channels = tuple(body["task"]["features"])
    overrides = dict(overrides or {})
    deviations = []
    if data == "real":
        if overrides:
            raise AgentRunError("overrides are not accepted on real data")
        if not proto.signed:
            raise AgentRunError("the protocol is not signed")
        manifest = contracts.load_yaml(Path(protocol_dir) / body["dataset"], "dataset_manifest")
        path = fetch.locate(home, manifest)
        if path is None:
            raise AgentRunError("dataset not found in the bronze layer: run "
                                "`auditpapers data fetch` first")
        _, values = load_ett(path)
        if len(values) != manifest["shape"]["rows"]:
            raise AgentRunError("the dataset does not have the rows its manifest declares")
        split, dataset_sha = proto.split, manifest["sha256"]
        row = {"name": manifest["name"], "kind": "real", "license": manifest["license"],
               "origin": manifest["origin"]["url"], "split_json": split.to_dict()}
    elif data == "synthetic":
        values = make_series(synthetic_rows, len(channels), seed=0)
        split = proportional_split(len(values))
        dataset_sha = sha256_bytes(np.ascontiguousarray(values).tobytes())
        origin = f"auditpapers.data.synthetic.make_series(n_rows={synthetic_rows}, seed=0)"
        row = {"name": f"synthetic-{synthetic_rows}", "kind": "synthetic",
               "license": "generated", "split_json": split.to_dict(), "origin": origin}
        deviations.append("synthetic data: exercises the system and says nothing about the "
                          "paper")
    else:
        raise AgentRunError("data must be 'real' or 'synthetic'")
    if set(overrides) - {"lookback", "horizon", "seeds"}:
        raise AgentRunError("unknown overrides")
    if overrides:
        deviations.append(f"parameters changed from the protocol: "
                          f"{json.dumps(overrides, sort_keys=True)}")
    return Inputs(
        body=body, protocol_sha256=proto.sha256, protocol_signed=proto.signed,
        values=np.ascontiguousarray(values, dtype=np.float64), split=split,
        lookback=int(overrides.get("lookback", proto.lookback)),
        horizon=int(overrides.get("horizon", proto.horizon)),
        seeds=tuple(int(seed) for seed in overrides.get("seeds", body["seeds"])),
        channels=channels, dataset_sha256=dataset_sha, dataset_row=row, data_kind=data,
        deviations=tuple(deviations))


def _get_or_create(db: Database, table: str, match: dict, row: dict, prov: Provenance) -> str:
    clauses = " AND ".join(f"{key} = ?" for key in match)
    found = db.one(f"SELECT id FROM {table} WHERE {clauses}",  # nosec B608 - fixed names
                   list(match.values()))
    return found["id"] if found else store.insert(db, table, {**match, **row}, prov)


def setup_project(db: Database, name: str, inputs: Inputs) -> dict:
    """The project of the agents' experiment, with its protocol and dataset. Repeat-safe."""
    prov = Provenance(ACTOR, f"protocol:{inputs.protocol_sha256}", run_ref=new_id("pip"))
    with db.tx():
        project_id = store.ensure_project(db, name, prov)
        dataset_id = _get_or_create(
            db, "dataset", {"project_id": project_id, "sha256": inputs.dataset_sha256},
            inputs.dataset_row, prov)
        protocol_id = _get_or_create(
            db, "protocol", {"project_id": project_id, "sha256": inputs.protocol_sha256},
            {"name": inputs.body["id"], "version": inputs.body["version"],
             "signed": inputs.protocol_signed, "body_json": inputs.body}, prov)
    return {"project_id": project_id, "dataset_id": dataset_id, "protocol_id": protocol_id}


def in_process(code_dir: Path, data_dir: Path, out_dir: Path) -> bool:
    """A runner without a container: for tests and for synthetic trials only."""
    return agentjob.main(str(code_dir), str(data_dir), str(out_dir)) == 0


def _build_job(job_dir: Path, workspace: Path, inputs: Inputs) -> tuple[Path, Path, Path]:
    if job_dir.exists():
        shutil.rmtree(job_dir)
    code, data, out = job_dir / "code", job_dir / "data", job_dir / "out"
    for folder in (code, data, out):
        folder.mkdir(parents=True)
    source = workspace / MODEL_DIR
    for path in sorted(source.glob("*.py")) if source.is_dir() else []:
        if path.is_file() and not path.is_symlink():
            shutil.copyfile(path, code / path.name)
    (code / "run_job.py").write_text(agentjob.ENTRY, encoding="utf-8")
    np.save(data / agentjob.VALUES_FILE, inputs.values, allow_pickle=False)
    (data / agentjob.JOB_FILE).write_text(json.dumps({
        "split": inputs.split.to_dict(), "lookback": inputs.lookback,
        "horizon": inputs.horizon, "seeds": list(inputs.seeds)}), encoding="utf-8")
    return code, data, out


def _job_error(out: Path) -> str:
    return str(_job_failure(out))


def _job_failure(out: Path) -> AgentRunError:
    """What a failed job says about itself, as the error to raise."""
    path = out / agentjob.ERROR_FILE
    if not path.is_file():
        return AgentRunError("the job ended without predictions and without saying why")
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
        text = f"{found['error']} at {found['where']}: {found['message']}"[:400]
    except (ValueError, KeyError):
        return AgentRunError("the job ended with an error file that cannot be read")
    return AgentRunError(text) if found["where"] == "container" else ModelFailed(text)


def execute(db: Database, home: str | Path, project_id: str, approval_id: str,
            workspace: str | Path, inputs: Inputs, runner: Runner, *,
            executor_name: str = "in-process") -> dict:
    """Run the approved code and record what it predicted. Returns the summary."""
    home, workspace = Path(home), Path(workspace)
    approval = approvals.get(db, approval_id)
    if approval["project_id"] != project_id or approval["gate"] != 3:
        raise AgentRunError("that is not an execution request of this project")
    prov = Provenance(ACTOR, f"execution:{approval_id}", run_ref=new_id("pip"))
    bundle = {**approval["bundle"], "code": sha256_tree(workspace, patterns=("**/*.py",)),
              "data": inputs.dataset_sha256}
    # A working copy, a dataset or a protocol that changed since the approval cancels it.
    approvals.authorize_execution(db, approval_id, bundle=bundle, cost_usd=0.0,
                                  protocol_sha256=inputs.protocol_sha256, prov=prov)
    job_dir = home / "agent-jobs" / approval_id
    try:
        summary = _run_and_record(db, home, project_id, approval, workspace, inputs, runner,
                                  executor_name, job_dir, prov)
    except BaseException as error:
        # Also an interruption (Ctrl+C, a closed window): an approval left in "executing"
        # would look like a run that is still going, for ever.
        reason = f"{type(error).__name__}: {error}"[:400] if str(error) \
            else f"interrupted ({type(error).__name__})"
        approvals.transition(db, approval_id, "failed", prov, reason)
        audit.append(db, actor=ACTOR, action="agentrun:failed", subject_type="approval",
                     subject_id=approval_id, project_id=project_id, details={"reason": reason})
        raise
    approvals.transition(db, approval_id, "completed", prov)
    return summary


def _run_and_record(db, home, project_id, approval, workspace, inputs, runner, executor_name,
                    job_dir, prov) -> dict:
    code_dir, data_dir, out_dir = _build_job(job_dir, workspace, inputs)
    if not (code_dir / agentjob.MODEL_FILE).is_file():
        raise AgentRunError(f"the working copy has no {MODEL_DIR}/{agentjob.MODEL_FILE}")
    if not runner(code_dir, data_dir, out_dir):
        raise _job_failure(out_dir)
    info = json.loads((out_dir / agentjob.INFO_FILE).read_text(encoding="utf-8"))

    def prepare_fn(array: np.ndarray):
        return prepare(array, inputs.split, inputs.lookback, inputs.horizon)

    prepared = prepare_fn(inputs.values)
    channels = list(inputs.channels)
    leak_report = leakage.run_all(inputs.values, prepare_fn, inputs.split, channels)
    origins = prepared.origins("test")
    y_test = prepared.targets(origins)
    ids = setup_project(db, db.one("SELECT name FROM project WHERE id = ?",
                                   (project_id,))["name"], inputs)
    with db.tx():
        experiment_id = store.insert(db, "experiment", {
            "project_id": project_id, "name": f"agents-{inputs.data_kind}-exploratory",
            "protocol_id": ids["protocol_id"], "protocol_signed": inputs.protocol_signed,
            "branch": approval["subject_id"]}, prov)
        model_ids = {
            MODEL_NAME: _get_or_create(
                db, "model", {"project_id": project_id, "name": MODEL_NAME},
                {"role": "paper", "config_json": {"written_by": "agent:programmer",
                                                  "code_sha256": approval["bundle"]["code"]}},
                prov),
            BASELINE_NAME: _get_or_create(
                db, "model", {"project_id": project_id, "name": BASELINE_NAME},
                {"role": "baseline", "config_json": {"name": BASELINE_NAME,
                                                     "written_by": "the project's code"}},
                prov)}
    code = {**code_state(workspace), "tree_sha256": approval["bundle"]["code"]}
    env = {**environment(), "executor": executor_name}
    frames = {}

    def one_run(model_name: str, seed: int, y_pred, training, where: str) -> dict:
        run_id = new_id("run")
        config = {"model": model_name, "seed": seed, "lookback": inputs.lookback,
                  "horizon": inputs.horizon, "data_kind": inputs.data_kind,
                  "assisted": model_name == MODEL_NAME, "exploratory": True,
                  "execution_approval": approval["id"]}
        run_prov = Provenance(ACTOR, f"execution:{approval['id']}", run_ref=run_id)
        store.insert(db, "run", {
            "id": run_id, "project_id": project_id, "experiment_id": experiment_id,
            "model_id": model_ids[model_name], "dataset_id": ids["dataset_id"],
            "status": "running", "seed": seed, "config_json": config,
            "config_sha256": sha256_json(config), "code_commit": code["commit"],
            "code_tree_sha256": code["tree_sha256"], "code_dirty": code["dirty"],
            "env_json": {**env, "executor": where}, "executor": where,
            "started_at": utcnow(), "finished_at": None}, run_prov)
        try:
            recorded = _record_seed(db, home, project_id, run_id, model_name, seed, config,
                                    y_pred(), training, inputs, prepared, origins, y_test,
                                    channels, code, {**env, "executor": where}, leak_report,
                                    frames, run_prov)
        except BaseException:
            db.execute("UPDATE run SET status = 'failed', finished_at = ? WHERE id = ?",
                       (utcnow(), run_id))
            audit.append(db, actor=ACTOR, action="run:failed", subject_type="run",
                         subject_id=run_id, project_id=project_id)
            raise
        db.execute("UPDATE run SET status = 'completed', finished_at = ? WHERE id = ?",
                   (utcnow(), run_id))
        audit.append(db, actor=ACTOR, action="run:completed", subject_type="run",
                     subject_id=run_id, project_id=project_id,
                     details={"predictions_sha256": recorded["predictions_sha256"]})
        return recorded

    runs = [one_run(MODEL_NAME, seed,
                    lambda seed=seed: np.load(out_dir / agentjob.prediction_file(seed),
                                              allow_pickle=False),
                    info["seeds"].get(str(seed), {}).get("training"), executor_name)
            for seed in inputs.seeds]
    # The naive baseline of the protocol, on the same test windows, by the project's code.
    x_test = prepared.inputs(origins)
    baseline = one_run(BASELINE_NAME, 0, lambda: repeat_last(x_test, inputs.horizon), None,
                       "host")
    analysis = _compare(db, project_id, experiment_id, inputs, runs, baseline, frames,
                        leak_report, prov)
    summary = {"execution_approval": approval["id"], "experiment_id": experiment_id,
               "code_sha256": approval["bundle"]["code"], "data_kind": inputs.data_kind,
               "protocol_sha256": inputs.protocol_sha256, "runs": runs, "baseline": baseline,
               "analysis": analysis, "leak": leak_report.to_dict(),
               "deviations": list(inputs.deviations), "assisted": True, "exploratory": True}
    path = home / "agent-jobs" / approval["id"] / "summary.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary["artifact_id"] = store.insert(db, "artifact", {
        "project_id": project_id, "run_id": None, "kind": "report",
        "uri": path.relative_to(home).as_posix(), "sha256": sha256_file(path), "format": "json",
        "bytes": path.stat().st_size}, prov)
    return summary


def _compare(db, project_id, experiment_id, inputs, runs, baseline, frames, leak_report,
             prov) -> dict:
    """The protocol's comparison of the agent's model with the baseline. Always exploratory."""
    plan = inputs.body["confirmatory_analysis"]
    reference_seed = plan.get("seed", inputs.seeds[0])
    chosen = next((run for run in runs if run["seed"] == reference_seed), runs[0])
    loss_a = metrics.origin_losses(frames[chosen["run_id"]], plan["loss"])
    loss_b = metrics.origin_losses(frames[baseline["run_id"]], plan["loss"])
    design = Design(
        models=(MODEL_NAME, BASELINE_NAME),
        units=tuple(Unit(str(origin), inputs.dataset_row["name"], "forecast_origin")
                    for origin in loss_a.index),
        paired=True, horizon=inputs.horizon)
    try:
        if not loss_a.index.equals(loss_b.index):
            raise ValueError("forecast origins of the two models differ")
        result = run_stat(design, {MODEL_NAME: loss_a.to_numpy(),
                                   BASELINE_NAME: loss_b.to_numpy()}, alpha=plan["alpha"])
        result["seed"] = chosen["seed"]
    except (ValueError, ArithmeticError) as error:
        result = {"test": plan["test"], "error": str(error), "design": design.to_dict()}
    reasons = ["the model was written by an agent: the experiment is assisted and exploratory",
               *inputs.deviations]
    if chosen["seed"] != reference_seed:
        reasons.append(f"reference seed {reference_seed} not among the seeds run")
    if not leak_report.passed:
        reasons.append("leakage detected in the pipeline")
    store.insert(db, "analysis", {
        "project_id": project_id, "experiment_id": experiment_id, "kind": "exploratory",
        "test": plan["test"], "design_json": design.to_dict(), "result_json": result,
        "protocol_sha256": inputs.protocol_sha256, "deviation": "; ".join(reasons)}, prov)
    return {**{key: value for key, value in result.items() if key != "design"},
            "kind": "exploratory"}


def _record_seed(db, home, project_id, run_id, model_name, seed, config, y_pred, training,
                 inputs, prepared, origins, y_test, channels, code, env, leak_report, frames,
                 run_prov) -> dict:
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_pred.shape != y_test.shape or not np.isfinite(y_pred).all():
        raise AgentRunError(f"the predictions of {model_name}, seed {seed}, do not fit the "
                            f"test windows")
    frame = predictions_frame(run_id, model_name, origins, y_test, y_pred, channels)
    errors = contracts.prediction_errors(frame, horizon=inputs.horizon)
    if errors:
        record = contracts.quarantine_payload(home / "quarantine", "predictions", frame, errors)
        store.insert(db, "quarantine_item", {"project_id": project_id, **record}, run_prov)
        raise AgentRunError(f"predictions of {run_id} failed their contract: {errors}")
    path, fmt = write_table(frame, home / "runs" / run_id / "predictions")
    table_sha = sha256_file(path)
    uri = path.relative_to(home).as_posix()
    artifact_id = store.insert(db, "artifact", {
        "project_id": project_id, "run_id": run_id, "kind": "predictions", "uri": uri,
        "sha256": table_sha, "format": fmt, "bytes": path.stat().st_size}, run_prov)
    # Metrics come from the file on disk, never from the arrays in memory.
    saved = read_table(path)
    body = inputs.body
    computed = metrics.from_predictions(saved, names=tuple(body["metrics"]))
    for name, item in computed.items():
        store.insert(db, "metric", {
            "project_id": project_id, "run_id": run_id, "predictions_artifact_id": artifact_id,
            "name": name, "value": item["value"],
            "scale": body.get("metric_scale", "standardized"), "n_obs": item["n_obs"],
            "formula_ref": item["formula_ref"], "formula_sha256": item["formula_sha256"],
        }, run_prov)
    frames[run_id] = saved
    manifest = contracts.validate("run_manifest", {
        "run_id": run_id, "model": model_name, "seed": seed, "config": config,
        "config_sha256": sha256_json(config), "dataset_sha256": inputs.dataset_sha256,
        "protocol_sha256": inputs.protocol_sha256, "code": code, "environment": env,
        "scaler": prepared.scaler.to_dict(), "split": prepared.split.to_dict(),
        "predictions": {"uri": uri, "sha256": table_sha, "format": fmt, "rows": len(saved)},
        "training": training, "leak_variant": None})
    manifest_path = home / "runs" / run_id / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    store.insert(db, "artifact", {
        "project_id": project_id, "run_id": run_id, "kind": "log",
        "uri": manifest_path.relative_to(home).as_posix(),
        "sha256": sha256_file(manifest_path), "format": "json",
        "bytes": manifest_path.stat().st_size}, run_prov)
    leak_report.findings += [
        found for found in leakage.check_predictions(
            saved, inputs.values, inputs.split, inputs.lookback, inputs.horizon, channels)
        if found not in leak_report.findings]
    if "predictions" not in leak_report.checks_run:
        leak_report.checks_run.append("predictions")
    return {"run_id": run_id, "seed": seed, "predictions_sha256": table_sha,
            "metrics": {name: item["value"] for name, item in computed.items()},
            "training": training}


def retry_execution(db: Database, project_id: str, *, by: Provenance, reason: str,
                    not_running: bool = False) -> str:
    """Ask for gate 3 again after an execution that did not complete. Returns the new id.

    For the owner's command only. An execution still marked "executing" is first closed as
    failed, and only when the owner states that nothing is running (`not_running`): code
    cannot tell a job that died from one that is slow.
    """
    last = db.one("SELECT * FROM approval WHERE project_id = ? AND gate = 3 "
                  "ORDER BY created_at DESC, id DESC LIMIT 1", (project_id,))
    if last is None:
        raise AgentRunError("this project has no execution to retry")
    if last["state"] == "executing":
        if not not_running:
            raise AgentRunError("the execution is marked as running; say that it is not, if "
                                "you know it is not")
        approvals.transition(db, last["id"], "failed", by, f"closed by the owner: {reason}"[:400])
    elif last["state"] not in ("failed", "cancelled"):
        raise AgentRunError(f"the last execution is {last['state']}: there is nothing to retry")
    tries = db.one("SELECT COUNT(*) AS n FROM approval WHERE project_id = ? AND gate = 3 "
                   "AND source = ?", (project_id, last["source"]))["n"]
    return approvals.request(
        db, project_id=project_id, gate=3, action=last["action"],
        subject_type=last["subject_type"], subject_id=last["subject_id"],
        bundle=json.loads(last["bundle_json"]), max_budget_usd=last["max_budget_usd"],
        protocol_sha256=last["protocol_sha256"],
        prov=Provenance("tool:flow", last["source"], run_ref=new_id("run")),
        idempotency_key=f"retry:{last['id']}:{tries}")


def docker_runner(image: str = JOB_IMAGE, *, timeout_s: int = 3600, cpus: float = 2.0,
                  memory_mb: int = 4096) -> Runner:
    """A runner that starts the job in a disposable container with no network.

    The isolation is the executor's (`local_docker.build_command`): no network, read-only
    root, no capabilities, an unprivileged user, the code and the data mounted read-only.
    The time limit is kept twice: inside the container, by `timeout`, and here, a minute
    later, for a container that would not even start its clock.
    """

    def run(code_dir: Path, data_dir: Path, out_dir: Path) -> bool:
        key = new_id("job")
        spec = JobSpec(run_id=key, code_dir=str(code_dir), entrypoint="run_job.py",
                       code_sha256=sha256_tree(code_dir, patterns=("*.py",)),
                       data_dir=str(data_dir), cpus=cpus, memory_mb=memory_mb,
                       timeout_s=timeout_s)
        if os.name == "posix":
            out_dir.chmod(0o777)  # nosec B103 - the one folder the container's user writes
        said, code = "", 1
        try:
            done = subprocess.run(  # nosec B603 - argv built by build_command
                build_command(spec, out_dir, key, image=image, python_entrypoint=True,
                              deadline_s=timeout_s),
                capture_output=True, text=True, timeout=timeout_s + 60, check=False)
            said, code = done.stderr, done.returncode
            if code in (124, 137):                       # ended by `timeout` in the container
                said = f"stopped inside the container after the {timeout_s} s limit"
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", _name(key)],  # nosec B603 B607
                           capture_output=True, check=False)
            said = f"stopped after the {timeout_s} s limit"
        except OSError as error:
            said = f"docker could not be started: {error}"
        finally:
            with contextlib.suppress(OSError):
                subprocess.run(["docker", "rm", "--force", _name(key)],  # nosec B603 B607
                               capture_output=True, check=False)
        if code != 0 and not (out_dir / agentjob.ERROR_FILE).is_file():
            (out_dir / agentjob.ERROR_FILE).write_text(json.dumps({
                "error": "JobFailed", "message": said.strip()[-400:] or f"exit code {code}",
                "where": "container", "interface": False}), encoding="utf-8")
        return code == 0

    return run


def _summary(db: Database, home: Path, project_id: str, approval_id: str) -> dict:
    row = db.one("SELECT uri, sha256 FROM artifact WHERE project_id = ? AND kind = 'report' "
                 "AND source = ? ORDER BY created_at DESC, id DESC LIMIT 1",
                 (project_id, f"execution:{approval_id}"))
    path = Path(home) / row["uri"] if row else None
    if path is None or not path.is_file() or sha256_file(path) != row["sha256"]:
        raise AgentRunError("the summary of the execution is missing or was changed")
    return json.loads(path.read_text(encoding="utf-8"))


def reference_value(db: Database, project: str, model: str, metric: str) -> dict | None:
    """What another project obtained for a model: mean over its completed runs on real data."""
    rows = db.query(
        "SELECT m.value FROM metric m JOIN run r ON r.id = m.run_id "
        "JOIN model d ON d.id = r.model_id JOIN project p ON p.id = r.project_id "
        "JOIN dataset s ON s.id = r.dataset_id "
        "WHERE p.name = ? AND d.name = ? AND m.name = ? AND r.status = 'completed' "
        "AND s.kind = 'real'", (project, model, metric))
    if not rows:
        return None
    values = [row["value"] for row in rows]
    return {"mean": float(np.mean(values)), "runs": len(values)}


def conclude(db: Database, home: str | Path, project_id: str, approval_id: str, inputs: Inputs,
             *, reference_project: str | None = None, model: str = "DLinear") -> str:
    """Claims for a completed execution, challenged, and sent to gate 4. Returns its id."""
    approval = approvals.get(db, approval_id)
    if approval["project_id"] != project_id or approval["gate"] != 3 \
            or approval["state"] != "completed":
        raise AgentRunError("conclusions follow an execution of this project that completed")
    summary = _summary(db, Path(home), project_id, approval_id)
    if not summary["leak"]["passed"]:
        raise AgentRunError("a leak check found something: no conclusion is proposed from "
                            "these runs")
    experiment_id = summary["experiment_id"]
    prov = Provenance(ACTOR, f"execution:{approval_id}", run_ref=new_id("pip"))
    existing = db.query("SELECT id FROM claim WHERE project_id = ? AND experiment_id = ?",
                        (project_id, experiment_id))
    if not existing:
        real = inputs.data_kind == "real"
        groups = {model: summary["runs"], BASELINE_NAME: [summary["baseline"]]}
        obtained = {}
        for target in inputs.body["targets"]:
            found = [run["metrics"][target["metric"]]
                     for run in groups.get(target["model"], [])]
            if found:
                obtained[target["cell_id"]] = found
        # The baseline is the check of the pipeline: when it misses its own registered
        # tolerance, the model's numbers cannot be read against the published ones.
        baseline_missed = real and any(
            not metrics.within_tolerance(float(np.mean(obtained[t["cell_id"]])), t["published"],
                                         t["tolerance"])
            for t in inputs.body["targets"]
            if t["model"] == BASELINE_NAME and t["cell_id"] in obtained)
        with db.tx():
            for target in inputs.body["targets"]:
                if target["cell_id"] not in obtained:
                    continue
                name, found = target["metric"], obtained[target["cell_id"]]
                mean = float(np.mean(found))
                agent = target["model"] == model
                who = (f"{MODEL_NAME} (a model written by an agent for the {model} "
                       f"specification; assisted, exploratory)") if agent \
                    else f"{BASELINE_NAME} (the naive baseline, run by the project's code)"
                text = (f"{who}: {name.upper()} = {mean:.4f} (mean of {len(found)} run(s), std "
                        f"{float(np.std(found)):.4f}) on {inputs.dataset_row['name']}, horizon "
                        f"{inputs.horizon}, lookback {inputs.lookback}. ")
                if not real:
                    text += "Synthetic data: the number is not comparable to the published value."
                elif agent and baseline_missed:
                    text += (f"{BASELINE_NAME} missed its registered tolerance; this target "
                             f"cannot be interpreted.")
                else:
                    within = metrics.within_tolerance(mean, target["published"],
                                                      target["tolerance"])
                    tolerance = metrics.describe_tolerance(target["published"],
                                                           target["tolerance"])
                    text += (f"Published: {target['published']}. Tolerance: {tolerance}. Result "
                             f"{'within' if within else 'outside'} the tolerance.")
                    pilot = reference_value(db, reference_project, target["model"], name) \
                        if reference_project else None
                    if pilot:
                        text += (f" The pilot's in-tree {target['model']} obtained "
                                 f"{pilot['mean']:.4f} (mean of {pilot['runs']} run(s)).")
                # ADR-038: two claims per cell, each naming the cell. No ablation is run in
                # an agents' experiment, and the mechanism claim says so.
                written = [("reproduction", text)]
                if agent:
                    mechanism = (f"{who}: the component that names the {model} specification "
                                 f"explains the {name.upper()} of {mean:.4f} (mean of "
                                 f"{len(found)} run(s)) on {inputs.dataset_row['name']}, horizon "
                                 f"{inputs.horizon}, lookback {inputs.lookback}. No ablation was "
                                 f"run.")
                    if not real:
                        mechanism += (" Synthetic data: the number is not comparable to the "
                                      "published value.")
                    elif baseline_missed:
                        mechanism += (f" {BASELINE_NAME} missed its registered tolerance; this "
                                      f"target cannot be interpreted.")
                    written.append(("mechanism", mechanism))
                metric_ids = [db.one("SELECT id FROM metric WHERE run_id = ? AND name = ?",
                                     (run["run_id"], name))["id"]
                              for run in groups[target["model"]]]
                for kind, claim_text in written:
                    claim_id = store.insert(db, "claim", {
                        "project_id": project_id, "experiment_id": experiment_id, "kind": kind,
                        "cell_id": target["cell_id"], "text": claim_text}, prov)
                    for metric_id in metric_ids:
                        store.insert(db, "claim_evidence", {
                            "project_id": project_id, "claim_id": claim_id,
                            "metric_id": metric_id, "relation": "supports"}, prov)
                        store.insert(db, "dependency", {
                            "project_id": project_id, "dependent_type": "claim",
                            "dependent_id": claim_id, "depends_on_type": "metric",
                            "depends_on_id": metric_id}, prov)
    challenges = conclusions.challenge(db, project_id, experiment_id, prov.run_ref)
    return conclusions.request_gate(db, project_id, experiment_id, challenges,
                                    inputs.protocol_sha256, prov.run_ref,
                                    source=f"execution:{approval_id}")


def job_trial(inputs: Inputs, runner: Runner, scratch: str | Path) -> dict:
    """Run the example model through a runner and through the harness in-process.

    No agent, no approval and no database: this shows that the runner (the container, in
    real use) gives the predictions the harness gives here. Returns what was compared.
    """
    scratch = Path(scratch)
    workspace = scratch / "copy"
    (workspace / MODEL_DIR).mkdir(parents=True, exist_ok=True)
    (workspace / MODEL_DIR / agentjob.MODEL_FILE).write_text(agentjob.EXAMPLE_MODEL,
                                                             encoding="utf-8")
    found = {"seeds": list(inputs.seeds), "ran": False, "same": False, "error": None,
             "largest_difference": None}
    code, data, out = _build_job(scratch / "job-runner", workspace, inputs)
    if not runner(code, data, out):
        found["error"] = _job_error(out)
        return found
    found["ran"] = True
    code, data, here = _build_job(scratch / "job-here", workspace, inputs)
    if not in_process(code, data, here):
        found["error"] = "in-process: " + _job_error(here)
        return found
    largest = 0.0
    for seed in inputs.seeds:
        theirs = np.load(out / agentjob.prediction_file(seed), allow_pickle=False)
        ours = np.load(here / agentjob.prediction_file(seed), allow_pickle=False)
        if theirs.shape != ours.shape:
            found["error"] = f"seed {seed}: shapes {theirs.shape} and {ours.shape}"
            return found
        largest = max(largest, float(np.abs(theirs - ours).max()))
    found["largest_difference"] = largest
    found["same"] = largest <= 1e-9
    return found
