"""The grid runner for local models: it makes the planned runs of a study the database lacks.

`grid.state` says, for every planned run, what the database has under its key. `run` makes
the runs that are missing or allowed one more attempt, in the order of the plan (tuning
runs first), each through `localrun.execute`, each carrying its plan key (ADR-054):

  only models whose executor is `local` are run. A run of another executor is packaged
    for running by hand and listed, under a signed study; it is never sent from here. What
    comes back is recorded by `record`, under the key of its planned run
  the final runs of a model with a tuning budget wait until every tuning run of the model
    is finished (for their cell, dataset or study, as the budget is counted); then one
    point is chosen and they are trained with it (`_selection`)
  no new planned run starts once the stopping rule (`max_runs`) is reached; a retry is the
    same planned run
  a run that fails is tried once more when the protocol says `retry_once_then_report`,
    then reported; the other runs are still made
  a call that stops early is taken up by the next one: finished runs are never made again

What a study must say to be run here, checked before anything is written (`problems`):
its data come from the dataset manifests it names (split and columns); every value a
trained model is trained with is in its `configuration`, with no default in this code; a
tuning point replaces the same names of the configuration; real data need a signed study.

The chosen point is the one whose tuning run has the lowest validation loss, read from
the run manifest that was recorded; ties go to the point written first; the test metrics
are not read. Points whose runs failed are left out and named. The choice is written once,
as an analysis row (`tuning_selection`), and never made again. With no tuning run
completed there is no point: the final runs of the model are not made, and that is recorded.

Nothing here concludes: no claim, no test of a hypothesis, no comparison of models.
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import (
    agentjob,
    contracts,
    deeprun,
    design,
    grid,
    leakage,
    localrun,
    store,
    third_party,
    training,
)
from . import protocol as protocol_mod
from .codestate import code_state, environment
from .data import fetch
from .data.ett import load_ett
from .data.synthetic import make_series
from .data.windows import Split, prepare
from .db import Database
from .executors import kaggle
from .executors import manual as manual_executor
from .executors.base import ExecutorError
from .hashing import sha256_bytes, sha256_file
from .ids import new_id, utcnow
from .models.dlinear import DLinear
from .models.naive import repeat_last
from .provenance import Provenance

ACTOR = "tool:gridrun"
CONTRACT = "study_protocol"
EXPERIMENT = "grid"
SELECTION = "tuning_selection"
RULE = ("the completed tuning run with the lowest best validation loss, read from its recorded run "
        "manifest; ties go to the point written first; the test metrics are not read")
_TRAINING = ("learning_rate", "batch_size", "max_epochs", "early_stopping_patience", "drop_last_train")
# The models this code runs, by name, with every value each takes. `Linear` is DLinear with a
# moving average of width 1: the remainder is zero and one linear map is left.
TAKES = {"DLinear": ("moving_average_kernel", *_TRAINING), "Linear": _TRAINING, "Repeat": ()}
# The models this code packages for another machine, by name.
PACKAGED = ("PatchTST",)
# A study names roles the model table does not have: the study's own word stays in the model's entry.
_ROLE = {"studied": "paper", "baseline": "baseline", "ablation": "ablation", "reference": "baseline"}


class GridError(RuntimeError):
    """The study cannot be run here, or a run of it cannot be trusted."""


@dataclass(frozen=True)
class _Data:
    manifest: dict
    values: np.ndarray
    split: Split


def _local(model: dict) -> bool:
    return model.get("executor", "local") == "local"


def _load(home: Path, directory: Path, entry: dict) -> tuple[str | None, _Data | str]:
    """The kind of one dataset of the study, and its series or why it cannot be had."""
    try:
        manifest = contracts.load_yaml(directory / entry["manifest"], "dataset_manifest")
    except (OSError, ValueError) as error:
        return None, f"datasets.{entry['name']}: its manifest cannot be read: {error}"
    return manifest["kind"], _series(home, entry, manifest)


def _series(home: Path, entry: dict, manifest: dict) -> _Data | str:
    split = Split.from_dict({name: manifest["split"][name] for name in ("train", "val", "test")})
    if manifest["kind"] == "synthetic":
        values = make_series(manifest["shape"]["rows"], manifest["shape"]["variables"], seed=0)
        if sha256_bytes(np.ascontiguousarray(values).tobytes()) != manifest["sha256"]:
            return f"datasets.{entry['name']}: the generated series is not the one its manifest pins"
        return _Data(manifest, values, split)
    path = fetch.locate(home, manifest)
    if path is None:
        return f"datasets.{entry['name']}: not found in the bronze layer: run `auditpapers data fetch` first"
    _, values = load_ett(path)
    if len(values) != manifest["shape"]["rows"]:
        return f"datasets.{entry['name']}: {len(values)} rows, its manifest says {manifest['shape']['rows']}"
    return _Data(manifest, values, split)


def problems(found: protocol_mod.Protocol, kinds_of: dict[str, str | None],
             data: dict[str, _Data | str]) -> list[str]:
    """Why this study cannot be run here. An empty list means every local run can be made."""
    body = found.body
    said = []
    if not found.signed and "real" in kinds_of.values():
        said.append("the study is not signed: real data are run only under a signed study protocol")
    said += [item for item in data.values() if isinstance(item, str)]
    said += design.file_problems(body, found.directory)
    for model in body["models"]:
        if not _local(model):
            continue
        name, has = model["name"], model.get("configuration") or {}
        if model["origin"]["kind"] == design.AGENT:
            continue
        if name not in TAKES:
            said.append(f"models.{name}: '{name}' is not a model that runs here ({', '.join(TAKES)}); "
                        "give it another executor")
            continue
        said += [f"models.{name}: configuration lacks {value}" for value in TAKES[name] if value not in has]
        said += [f"models.{name}: configuration has {value}, which {name} does not take"
                 for value in has if value not in TAKES[name]]
        said += [f"models.{name}: tuning.space names {value}, which its configuration does not have"
                 for value in (model["tuning"].get("space") or {}) if value not in has]
    for model in body["models"]:
        # A run trained elsewhere is packaged only under a signed study: unsigned, it is counted and left.
        if _local(model) or not found.signed:
            continue
        name = model["name"]
        if name not in PACKAGED:
            said.append(f"models.{name}: '{name}' is not a model this code packages ({', '.join(PACKAGED)})")
            continue
        try:
            reference = third_party.load(found.directory / model["origin"]["manifest"])["reference_configuration"]
        except (OSError, ValueError, KeyError, third_party.ThirdPartyError) as error:
            said.append(f"models.{name}: its pinned manifest cannot be read: {error}")
            continue
        stated = [*(model.get("configuration") or {}), *(model["tuning"].get("space") or {})]
        said += [f"models.{name}: configuration has {value}, which is not a value of the pinned configuration "
                 "that can be replaced" for value in stated if value not in training.REPLACEABLE]
        said += [f"models.{name}: the pinned configuration is for a look-back of {reference['seq_len']}, "
                 f"the study has {lookback}" for lookback in body["task"]["lookbacks"]
                 if lookback != reference["seq_len"]]
        said += [f"models.{name}: {entry['name']} is generated here: a model trained elsewhere needs a dataset file"
                 for entry in body["datasets"] if kinds_of.get(entry["name"]) == "synthetic"]
    for cell in design.cells(body):
        series = data.get(cell.dataset)
        if isinstance(series, _Data):
            ready = prepare(series.values, series.split, cell.lookback, cell.horizon)
            if len(ready.origins("test")) == 0:
                said.append(f"{cell.id}: the test range holds no complete window")
    return said


def _unit(body: dict, model: dict, cell: design.Cell) -> str:
    """What the tuning budget of a model is counted per, for one cell: the name `design.tuning` gives it."""
    return {"cell": cell.id, "dataset": cell.dataset, "study": body["id"]}[model["tuning"].get("per", "cell")]


def _validation_loss(db: Database, home: Path, run_id: str) -> float:
    """The best validation loss a run said of itself, from the manifest file that was recorded."""
    kept = db.one("SELECT uri, sha256 FROM artifact WHERE run_id = ? AND kind = 'log' AND uri LIKE ?",
                  (run_id, "%/manifest.json"))
    path = home / kept["uri"] if kept else None
    if path is None or not path.exists() or sha256_file(path) != kept["sha256"]:
        raise GridError(f"the manifest of run {run_id} is not the file that was recorded: no point is chosen from it")
    loss = (json.loads(path.read_text(encoding="utf-8"))["training"] or {}).get("best_val_loss")
    if not isinstance(loss, (int, float)) or not math.isfinite(loss):
        raise GridError(f"run {run_id} recorded no validation loss: no point is chosen from it")
    return float(loss)


def _selection(db: Database, home: Path, found: protocol_mod.Protocol, model: dict, unit: str,
               prov: Provenance | None) -> dict | None:
    """The point chosen for a model in one unit: read if it was chosen, chosen now if it can be.

    ``None`` while a tuning run of the model in that unit is not finished. Otherwise the
    id of the analysis row and the chosen candidate, or no candidate when no tuning run
    completed. ``prov`` is ``None`` when nothing may be written (nothing was run yet).
    """
    body = found.body
    project = db.one("SELECT id FROM project WHERE name = ?", (body["id"],))
    if project is None:
        return None
    for row in db.query("SELECT id, design_json, result_json FROM analysis WHERE project_id = ? AND test = ? "
                        "ORDER BY created_at, id", (project["id"], SELECTION)):
        said = json.loads(row["design_json"])
        if (said["model"], said["unit"]) == (model["name"], unit):
            return {"id": row["id"], "chosen": json.loads(row["result_json"])["chosen"]}
    planned = {item.key: item for item in design.tuning(body) if item.model == model["name"] and item.unit == unit}
    rows = [row for row in grid.state(db, body).runs if row.key in planned]
    if any(row.status not in ("completed", "failed") for row in rows) or prov is None:
        return None
    candidates = []
    for row in rows:
        if row.status == "completed":
            run = db.one("SELECT id FROM run WHERE project_id = ? AND plan_key = ? AND status = 'completed' "
                         "ORDER BY created_at, id LIMIT 1", (project["id"], row.key))
            candidates.append({"key": row.key, "index": planned[row.key].index, "point": planned[row.key].point,
                               "run_id": run["id"], "best_val_loss": _validation_loss(db, home, run["id"])})
    chosen = min(candidates, key=lambda item: (item["best_val_loss"], item["index"])) if candidates else None
    # No experiment on the row: the analyses of an experiment are read as tests of it (`conclusions`).
    analysis_id = store.insert(db, "analysis", {
        "project_id": project["id"], "experiment_id": None, "kind": "confirmatory", "test": SELECTION,
        "design_json": {"study": body["id"], "model": model["name"], "unit": unit, "rule": RULE,
                        "candidates": candidates,
                        "failed": [row.key for row in rows if row.status == "failed"]},
        "result_json": {"chosen": chosen}, "protocol_sha256": found.sha256, "deviation": None,
    }, prov)
    return {"id": analysis_id, "chosen": chosen}


def _get_or_create(db: Database, table: str, match: dict, row: dict, prov: Provenance) -> str:
    clauses = " AND ".join(f"{name} = ?" for name in match)
    before = db.one(f"SELECT id FROM {table} WHERE {clauses}", list(match.values()))  # nosec B608
    return before["id"] if before else store.insert(db, table, {**match, **row}, prov)


def _job_said(out: Path) -> str:
    """What a failed job says of itself."""
    path = out / agentjob.ERROR_FILE
    if not path.is_file():
        return "the job ended without predictions and without saying why"
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
        return f"{found['error']} at {found['where']}: {found['message']}"[:400]
    except (ValueError, KeyError):
        return "the job ended with an error file that cannot be read"


def _agent_predictor(job: Path, source: Path, sha256: str, values: np.ndarray, split, cell: design.Cell,
                     seed: int, runner):
    """Run a file written by an agent through the harness of ADR-028, for one seed (ADR-058).

    The job is given three folders: the file and the entry, the series and the job's description, and
    an empty folder for what it writes. It never has the test targets: the predictions are read back
    and scored outside it, like those of any local model.
    """
    def run_job():
        if job.exists():
            shutil.rmtree(job)
        code, data, out = job / "code", job / "data", job / "out"
        for folder in (code, data, out):
            folder.mkdir(parents=True)
        shutil.copyfile(source, code / agentjob.MODEL_FILE)
        if sha256_file(code / agentjob.MODEL_FILE) != sha256:
            raise GridError(f"{source.name} is not the file the protocol pins: it is not run")
        (code / "run_job.py").write_text(agentjob.ENTRY, encoding="utf-8")
        np.save(data / agentjob.VALUES_FILE, values, allow_pickle=False)
        (data / agentjob.JOB_FILE).write_text(json.dumps({
            "split": split.to_dict(), "lookback": cell.lookback, "horizon": cell.horizon, "seeds": [seed]}),
            encoding="utf-8")
        if not runner(code, data, out):
            raise GridError(_job_said(out))
        predicted, info = out / agentjob.prediction_file(seed), out / agentjob.INFO_FILE
        if not predicted.is_file() or not info.is_file():
            raise GridError("the job said it ran and left no predictions")
        training = json.loads(info.read_text(encoding="utf-8"))["seeds"][str(int(seed))]["training"]
        return np.load(predicted, allow_pickle=False), training
    return run_job


def _predictor(name: str, configuration: dict, ready, x_test: np.ndarray, cell: design.Cell, seed: int):
    if name == "Repeat":
        return lambda: (repeat_last(x_test, cell.horizon), None)

    def train_and_predict():
        model = DLinear(cell.lookback, cell.horizon, kernel=configuration.get("moving_average_kernel", 1), seed=seed)
        history = model.fit(
            ready, max_epochs=configuration["max_epochs"], batch_size=configuration["batch_size"],
            learning_rate=configuration["learning_rate"], patience=configuration["early_stopping_patience"],
            seed=seed, drop_last=configuration["drop_last_train"])
        return model.predict(x_test), {"best_epoch": history.best_epoch, "best_val_loss": history.best_val_loss,
                                       "epochs_run": len(history.epochs), "stopped_early": history.stopped_early}
    return train_and_predict


def _checked(home: Path, directory: Path) -> tuple[protocol_mod.Protocol, dict[str, _Data | str]]:
    """The study, and its data, if it can be run here."""
    found = protocol_mod.load(directory, CONTRACT)
    wrong = design.problems(found.body)
    if wrong:
        raise GridError("the design has problems: " + "; ".join(wrong))
    loaded = {entry["name"]: _load(home, directory, entry) for entry in found.body["datasets"]}
    wrong = problems(found, {name: kind for name, (kind, _) in loaded.items()}, {
        name: series for name, (_, series) in loaded.items()})
    if wrong:
        raise GridError("this study cannot be run here: " + "; ".join(wrong))
    return found, {name: series for name, (_, series) in loaded.items()}


def _work(home: Path, body: dict) -> Path:
    """Where the packages of a study are written."""
    return home / "remote" / "study" / body["id"]


def _manifest_of(found: protocol_mod.Protocol, dataset: str) -> Path:
    return found.directory / next(entry["manifest"] for entry in found.body["datasets"] if entry["name"] == dataset)


def _package(home: Path, found: protocol_mod.Protocol, row, item, model: dict, point: dict | None,
             selection_id: str | None, download) -> dict:
    """The by-hand package of one planned run, written once. Nothing is sent."""
    work = _work(home, found.body)
    said = {"key": row.key, "kind": row.kind, "model": model["name"], "cell": item.cell.id, "seed": item.seed,
            "executor": model["executor"], "new": False}
    staged = manual_executor.find(row.key, work)
    if staged is None:
        try:
            spec = training.patchtst_package(
                work / "packages" / row.key, home, code_manifest=found.directory / model["origin"]["manifest"],
                dataset_manifest=_manifest_of(found, item.cell.dataset), lookback=item.cell.lookback,
                horizon=item.cell.horizon, seed=item.seed, download=download,
                replace={**(model.get("configuration") or {}), **(point or {})},
                plan={"study": found.body["id"], "key": row.key, "kind": row.kind, "tuning_point": point,
                      "selection": selection_id})
            staged = manual_executor.build_package(spec, row.key, work)["staged_dir"]
        except (ExecutorError, third_party.ThirdPartyError) as error:
            raise GridError(f"{row.key} cannot be packaged: {error}") from error
        said["new"] = True
    return {**said, "archive": str(staged / f"{kaggle.slug(row.key)}.zip")}


def record(db: Database, home: str | Path, directory: str | Path, *, plan_key: str, returned: str | Path,
           repo_root: str | Path | None = None) -> dict:
    """Record what came back from the package of one planned run, under the key of that run.

    ``returned`` is the folder the job left, or a zip of it. Refused: a key the plan does
    not have, the key of a run made on this machine, a run that was never packaged here, a
    return of another package. What is recorded is what `deeprun.record` records: the run,
    its prediction table, the metrics computed here, a failed run when the check fails.
    """
    home, directory = Path(home), Path(directory)
    found, _ = _checked(home, directory)
    body = found.body
    if not found.signed:
        raise GridError("the study is not signed: a return is recorded only under a signed study protocol")
    item = {run.key: run for run in [*design.tuning(body), *design.runs(body)]}.get(plan_key)
    if item is None:
        raise GridError(f"{plan_key} is not a planned run of this study (`auditpapers study grid`)")
    model = next(entry for entry in body["models"] if entry["name"] == item.model)
    if _local(model):
        raise GridError(f"{plan_key} is made on this machine by `auditpapers study run`: it has no return")
    work = _work(home, body)
    staged = manual_executor.find(plan_key, work)
    if staged is None:
        raise GridError(f"no package was written here for {plan_key}: `auditpapers study run` writes it")
    try:
        _, folder = manual_executor.accept(staged, returned)
        return deeprun.record(
            db, home, folder, work / "packages" / plan_key, dataset_manifest=_manifest_of(found, item.cell.dataset),
            protocol_dir=directory, executor=model["executor"], key=plan_key, repo_root=repo_root,
            model_name=model["name"], experiment=EXPERIMENT, plan_key=plan_key, contract=CONTRACT,
            role=_ROLE[model["role"]])
    except ExecutorError as error:
        raise GridError(f"this return cannot be recorded: {error}") from error


def run(db: Database, home: str | Path, directory: str | Path, *, limit: int | None = None,
        repo_root: str | Path | None = None, log=None, download=None, runner=None,
        runner_name: str = "local-job") -> dict:
    """Make the local runs of the study in ``directory`` that the database lacks.

    ``limit`` is how many planned runs this call may take up. Returns what was made (one
    entry per attempt), how many planned runs ended completed and failed, and what was
    left: ``left`` for another call, ``waiting`` for the tuning runs of their model,
    ``unchosen`` because no tuning run of their model completed, ``stopped`` by the
    stopping rule. ``packaged`` lists the runs of other executors with the package of each
    (``new`` when this call wrote it); ``remote`` counts those left unpackaged because the
    study is not signed. ``download`` fetches third-party code in tests.
    """
    log = log or (lambda message: None)
    home, directory = Path(home), Path(directory)
    found, data = _checked(home, directory)
    body = found.body
    if design.agent_models(body) and runner is None:
        raise GridError("this study has a model written by an agent (" + ", ".join(design.agent_models(body))
                        + "): its file runs in a job, and no runner was given for the job")

    models = {model["name"]: model for model in body["models"]}
    planned = {item.key: item for item in [*design.tuning(body), *design.runs(body)]}
    state = grid.state(db, body)
    result = {"made": [], "completed": 0, "failed": 0, "left": 0, "waiting": 0, "unchosen": 0, "remote": 0,
              "stopped": 0, "packaged": [], "leak_findings": []}
    source = f"protocol:{found.sha256}"
    ids: dict = {}

    def registered() -> dict:
        """The rows every run of the study hangs from, written when the first thing is written."""
        if not ids:
            prov = Provenance(ACTOR, source, run_ref=new_id("pip"))
            with db.tx():
                project_id = store.ensure_project(db, body["id"], prov)
                protocol_id = _get_or_create(
                    db, "protocol", {"project_id": project_id, "sha256": found.sha256},
                    {"name": body["id"], "version": body["version"], "signed": found.signed, "body_json": body},
                    prov)
                experiment_id = _get_or_create(
                    db, "experiment", {"project_id": project_id, "name": EXPERIMENT, "protocol_id": protocol_id},
                    {"protocol_signed": found.signed, "branch": None}, prov)
            ids.update(prov=prov, project_id=project_id, experiment_id=experiment_id,
                       code=code_state(repo_root), env=environment())
        return ids

    chosen: dict[tuple[str, str], dict | None] = {}

    def selection(model: dict, cell: design.Cell) -> dict | None:
        unit = (model["name"], _unit(body, model, cell))
        if chosen.get(unit) is None:
            # Something is written only if a tuning run exists, and then the project does too.
            ready = db.one("SELECT 1 AS yes FROM project WHERE name = ?", (body["id"],)) is not None
            chosen[unit] = _selection(db, home, found, model, unit[1], registered()["prov"] if ready else None)
        return chosen[unit]

    settings: dict[str, tuple] = {}

    def setting(cell: design.Cell):
        """What the runs of one cell share, made the first time the cell is run."""
        if cell.id not in settings:
            series = data[cell.dataset]
            manifest = series.manifest

            def prepare_fn(array: np.ndarray):
                return prepare(array, series.split, cell.lookback, cell.horizon)

            ready = prepare_fn(series.values)
            report = leakage.run_all(series.values, prepare_fn, series.split, list(manifest["columns"]))
            result["leak_findings"] += [f"{cell.id}: {finding.message}" for finding in report.findings]
            known = registered()
            dataset_id = _get_or_create(
                db, "dataset", {"project_id": known["project_id"], "sha256": manifest["sha256"]},
                {"name": manifest["name"], "kind": manifest["kind"], "license": manifest["license"],
                 "origin": manifest["origin"]["url"], "split_json": series.split.to_dict()}, known["prov"])
            origins = ready.origins("test")
            settings[cell.id] = (localrun.Setting(
                home=home, actor=ACTOR, source=source, project_id=known["project_id"],
                experiment_id=known["experiment_id"], dataset_id=dataset_id, dataset_sha256=manifest["sha256"],
                protocol_sha256=found.sha256, code=known["code"], env=known["env"], values=series.values, split=series.split, prepared=ready,
                test_origins=origins, y_test=ready.targets(origins), channels=list(manifest["columns"]),
                lookback=cell.lookback, horizon=cell.horizon, metric_names=tuple(body["metrics"]),
                metric_scale=body["metric_scale"], leak_variant=None, error=GridError), ready.inputs(origins))
        return settings[cell.id]

    retry = body["stopping_rule"]["on_failed_run"] == "retry_once_then_report"
    attempted, taken = state.attempted, 0
    for row in state.runs:
        if row.status not in ("missing", "retry"):
            continue
        item, model = planned[row.key], models[row.model]
        local = _local(model)
        if not local and not found.signed:
            result["remote"] += 1
            continue
        if not row.attempts and attempted >= state.max_runs:
            result["stopped"] += 1
            continue
        if local and limit is not None and taken >= limit:
            result["left"] += 1
            continue
        # A point is chosen only when a final run is about to use it.
        point, selection_id = getattr(item, "point", None), None
        if row.kind == "final" and model["tuning"]["budget_runs"]:
            picked = selection(model, item.cell)
            if picked is None or picked["chosen"] is None:
                result["waiting" if picked is None else "unchosen"] += 1
                continue
            point, selection_id = picked["chosen"]["point"], picked["id"]
        attempted += 0 if row.attempts else 1
        if not local:
            result["packaged"].append(_package(home, found, row, item, model, point, selection_id, download))
            continue
        taken += 1
        configuration = {**(model.get("configuration") or {}), **(point or {})}
        shared, x_test = setting(item.cell)
        project_id, prov = ids["project_id"], ids["prov"]
        model_id = _get_or_create(db, "model", {"project_id": project_id, "name": model["name"]},
                                  {"role": _ROLE[model["role"]], "config_json": model}, prov)
        seed = 0 if item.seed is None else item.seed
        config = {"study": body["id"], "kind": row.kind, "model": model["name"], "dataset": item.cell.dataset,
                  "lookback": item.cell.lookback, "horizon": item.cell.horizon, "seed": item.seed,
                  "configuration": configuration, "tuning_point": point, "selection": selection_id}
        written = model["origin"]["kind"] == design.AGENT
        if written:
            config |= {"origin": design.AGENT, "code_sha256": model["origin"]["sha256"]}
            predict = _agent_predictor(
                home / "jobs" / "study" / body["id"] / row.key, found.directory / model["origin"]["file"],
                model["origin"]["sha256"], shared.values, shared.split, item.cell, seed, runner)
        else:
            predict = _predictor(model["name"], configuration, shared.prepared, x_test, item.cell, seed)
        status = "failed"
        for _ in range(2 if retry and not row.attempts else 1):
            entry = {"key": row.key, "kind": row.kind, "model": model["name"], "cell": item.cell.id,
                     "seed": item.seed, "run_id": None, "status": "failed", "error": None, "metrics": {}}
            result["made"].append(entry)
            try:
                made = localrun.execute(
                    db, shared, model_name=model["name"], model_id=model_id, seed=seed, config=config,
                    predict=predict, plan_key=row.key, **({"executor": runner_name} if written else {}))
            # The run is kept as failed by `localrun.execute`; whatever broke it, the others go on.
            except Exception as error:  # noqa: BLE001
                entry["error"] = f"{type(error).__name__}: {error}"
                log(f"{row.key}  {row.kind}  {item.cell.id}  {model['name']}: failed: {entry['error']}")
                continue
            status = "completed"
            entry.update(run_id=made["run_id"], status=status, metrics=made["metrics"])
            result["leak_findings"] += [f"{item.cell.id}, run {made['run_id']}: {finding.message}"
                                        for finding in made["leak_findings"]]
            log(f"{row.key}  {row.kind}  {item.cell.id}  {model['name']}: "
                + ", ".join(f"{name}={value:.4f}" for name, value in made["metrics"].items()))
            break
        result[status] += 1
    if result["leak_findings"]:
        store.insert(db, "observation", {
            "project_id": ids["project_id"], "observed_at": utcnow(),
            "text": "temporal-leakage detector fired: " + "; ".join(result["leak_findings"]),
        }, ids["prov"])
    return result
