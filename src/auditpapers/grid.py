"""The state of a study's grid: what the plan lists against what the database has.

`design.tuning` and `design.runs` say which runs a study protocol plans, each with a key.
A run row names the key it answers (`run.plan_key`, ADR-054). `state` sets one against the
other for the project of the study:

  missing     no run answers the key (a cancelled run is not an answer)
  running     a run answers it and has not finished
  completed   a run answers it and completed
  retry       one run answered it and failed, and the protocol allows one more attempt
  failed      the runs that answered it failed and no attempt is left (two, or one when the
              protocol says `report_as_failed`): reported, not tried again
  unchosen    a final run no run answers, of a model none of whose tuning runs in its unit
              completed: the choice of a point was recorded with none (`selections`), so the
              run is never made. Reported, like a failed one: the grid can be finished without it

A cancelled run is not an answer, but it is an attempt: it counts in `attempts`, its key counts
in `attempted` (what the stopping rule is set against), and a key whose only rows are cancelled
is given one attempt per call, not two. No code writes `cancelled` yet: a run left `running` by a
process that was killed stays `running` until the owner has an act to close it.

`selections` reads the point chosen for each model and unit, when the grid runner recorded
one for the tuning runs the plan lists now. A choice made among other tuning runs (another
space, another entry of the model, an earlier version of the protocol) is not this plan's.

`run_said`, `cell_of`, `study_named` and `study_of` read what the configuration of a run says of the
planned run it answers (its study, its kind, its cell), alike for a run made here and for one
trained elsewhere.

Nothing is run and nothing is written here: a study that has no project in the database
has every run missing and gets no project from being asked.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from . import design, store
from .db import Database

STATUSES = ("completed", "running", "retry", "failed", "unchosen", "missing")
# What answers a planned run for good: a grid is finished when every final run has one of these.
REPORTED = ("completed", "failed", "unchosen")
SELECTION = "tuning_selection"     # the test of the analysis row that records the point chosen
EXPERIMENT = "grid"                # the experiment the grid runner records the runs of a study under


@dataclass(frozen=True)
class Planned:
    key: str
    kind: str             # "tuning" or "final"
    cell: str
    model: str
    seed: int | None
    executor: str
    status: str
    attempts: int         # run rows that carry the key, whatever their status
    run_ids: tuple[str, ...]


@dataclass(frozen=True)
class State:
    runs: list[Planned]
    counts: dict[str, dict[str, int]]     # kind -> status -> how many, statuses with none left out
    planned: int
    attempted: int        # this study's keys with at least one run row, planned or not: what `max_runs` is set against
    max_runs: int
    repeated: list[str]   # planned keys with more than one completed run
    unplanned: list[str]  # keys of the project's runs that the plan does not have and no other study claims


def run_said(config_json: str | None) -> dict:
    """What the configuration of a run says of the planned run it answers, read alike for a run made here
    and for one trained elsewhere.

    A run made here keeps the study, the kind of run, the cell and the origin of its code at the top of
    its configuration (`gridrun.run`). A run trained elsewhere keeps the job it was sent (`deeprun.record`):
    the study and the kind are in ``job.plan``, the cell in ``job.cell``, and nothing says an agent wrote it.
    """
    try:
        said = json.loads(config_json or "{}")
    except (ValueError, TypeError):
        return {}
    if not isinstance(said, dict):
        return {}
    job = said.get("job")
    if not isinstance(job, dict):
        return said
    plan = job["plan"] if isinstance(job.get("plan"), dict) else {}
    cell = job["cell"] if isinstance(job.get("cell"), dict) else {}
    return {"study": plan.get("study"), "kind": plan.get("kind"), "dataset": cell.get("dataset"),
            "lookback": cell.get("lookback", job.get("lookback")), "horizon": cell.get("horizon", job.get("horizon")),
            "seed": job.get("seed")}


def cell_of(config_json: str | None) -> str | None:
    """The cell a run of a study was made for, as its configuration names it; None for any other run."""
    said = run_said(config_json)
    parts = [said.get(name) for name in ("dataset", "lookback", "horizon")]
    return None if any(part is None for part in parts) else design.id_of_cell(*parts)


def study_named(config_json: str | None) -> str | None:
    """The study the configuration of a run names, or None: read alike for a run made here and for one
    trained elsewhere (`run_said`)."""
    study = run_said(config_json).get("study")
    return str(study) if study else None


def study_of(db: Database, experiment_id: str) -> str | None:
    """The study whose grid this experiment is, or None: the one its runs carry in their configuration,
    a run made here or one trained elsewhere."""
    for row in db.query("SELECT config_json FROM run WHERE experiment_id = ? ORDER BY created_at, id",
                        (experiment_id,)):
        study = study_named(row["config_json"])
        if study:
            return study
    return None


def experiment_of(db: Database, body: dict, sha256: str) -> tuple[str | None, str | None]:
    """The ids of the project of the study and of the experiment of this version of its protocol
    (``sha256``), each None when it is not recorded. What a missing one means is the caller's to say."""
    project = db.one("SELECT id FROM project WHERE name = ?", (store.project_name(body),))
    experiment = project and db.one(
        "SELECT e.id FROM experiment e JOIN protocol p ON p.id = e.protocol_id WHERE e.project_id = ? "
        "AND e.name = ? AND p.project_id = ? AND p.sha256 = ?",
        (project["id"], EXPERIMENT, project["id"], sha256))
    return (project["id"] if project else None), (experiment["id"] if experiment else None)


def _status(rows: list[dict], retry: bool = True) -> str:
    statuses = [row["status"] for row in rows]
    if "completed" in statuses:
        return "completed"
    if "running" in statuses:
        return "running"
    failed = statuses.count("failed")
    return "missing" if not failed else "retry" if failed == 1 and retry else "failed"


def _selections(db: Database, project_id: str, body: dict) -> dict[tuple[str, str], dict]:
    planned: dict[tuple[str, str], set[str]] = {}
    for item in design.tuning(body):
        planned.setdefault((item.model, item.unit), set()).add(item.key)
    found = {}
    for row in db.query("SELECT id, design_json, result_json FROM analysis WHERE project_id = ? AND test = ? "
                        "ORDER BY created_at, id", (project_id, SELECTION)):
        said = json.loads(row["design_json"])
        unit = (said["model"], said["unit"])
        among = {item["key"] for item in said["candidates"]} | set(said["failed"])
        if unit in planned and unit not in found and among == planned[unit]:
            found[unit] = {"id": row["id"], "chosen": json.loads(row["result_json"])["chosen"]}
    return found


def selections(db: Database, body: dict) -> dict[tuple[str, str], dict]:
    """The point chosen for each model and unit of the plan as it is now, where one was recorded.

    By (model, unit): the id of the `tuning_selection` row and its chosen candidate (None when no
    tuning run completed). A row is this plan's only when the tuning runs it chose among, completed
    and failed, are the tuning runs the plan lists now for that model and unit; the first such row
    is the choice, and it is never made again.
    """
    project = db.one("SELECT id FROM project WHERE name = ?", (store.project_name(body),))
    return _selections(db, project["id"], body) if project else {}


def state(db: Database, body: dict) -> State:
    """Every planned run of the study with what the database has for its key, tuning runs first."""
    project = db.one("SELECT id FROM project WHERE name = ?", (store.project_name(body),))
    rows = db.query("SELECT id, plan_key, status, config_json FROM run WHERE project_id = ? "
                    "AND plan_key IS NOT NULL ORDER BY created_at, id", (project["id"],)) if project else []
    plan = [("tuning", run) for run in design.tuning(body)] + [("final", run) for run in design.runs(body)]
    planned = {run.key for _, run in plan}
    by_key: dict[str, list[dict]] = {}
    for row in rows:
        # An article's project holds the runs of each of its studies (ADR-061). A run whose key this plan
        # does not have and that names another study is that study's: it is not counted against this
        # one's stopping rule nor listed as unplanned. One that names this study, or none, still is.
        if row["plan_key"] not in planned and study_named(row["config_json"]) not in (None, body["id"]):
            continue
        by_key.setdefault(row["plan_key"], []).append(row)
    found, counts = [], {"tuning": {}, "final": {}}
    retry = body["stopping_rule"]["on_failed_run"] == "retry_once_then_report"
    models = {model["name"]: model for model in body["models"]}
    unchosen = {unit for unit, picked in (_selections(db, project["id"], body) if project else {}).items()
                if picked["chosen"] is None}
    for kind, run in plan:
        answers = by_key.get(run.key, [])
        status = _status(answers, retry)
        if status == "missing" and kind == "final" and models[run.model]["tuning"]["budget_runs"] and \
                (run.model, design.tuning_unit(body, models[run.model], run.cell)) in unchosen:
            status = "unchosen"
        counts[kind][status] = counts[kind].get(status, 0) + 1
        found.append(Planned(run.key, kind, run.cell.id, run.model, run.seed, run.executor, status,
                             len(answers), tuple(row["id"] for row in answers)))
    counts = {kind: {status: count[status] for status in STATUSES if status in count}
              for kind, count in counts.items() if count}
    return State(
        runs=found, counts=counts, planned=len(plan), attempted=len(by_key),
        max_runs=body["stopping_rule"]["max_runs"],
        repeated=[row.key for row in found
                  if sum(1 for answer in by_key.get(row.key, []) if answer["status"] == "completed") > 1],
        unplanned=sorted(key for key in by_key if key not in planned))
