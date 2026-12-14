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

Nothing is run and nothing is written here: a study that has no project in the database
has every run missing and gets no project from being asked.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import design
from .db import Database

STATUSES = ("completed", "running", "retry", "failed", "missing")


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
    attempted: int        # keys with at least one run row, planned or not: what `max_runs` is set against
    max_runs: int
    repeated: list[str]   # planned keys with more than one completed run
    unplanned: list[str]  # keys of the project's runs that the plan does not have


def _status(rows: list[dict], retry: bool = True) -> str:
    statuses = [row["status"] for row in rows]
    if "completed" in statuses:
        return "completed"
    if "running" in statuses:
        return "running"
    failed = statuses.count("failed")
    return "missing" if not failed else "retry" if failed == 1 and retry else "failed"


def state(db: Database, body: dict) -> State:
    """Every planned run of the study with what the database has for its key, tuning runs first."""
    project = db.one("SELECT id FROM project WHERE name = ?", (body["id"],))
    rows = db.query("SELECT id, plan_key, status FROM run WHERE project_id = ? AND plan_key IS NOT NULL "
                    "ORDER BY created_at, id", (project["id"],)) if project else []
    by_key: dict[str, list[dict]] = {}
    for row in rows:
        by_key.setdefault(row["plan_key"], []).append(row)
    plan = [("tuning", run) for run in design.tuning(body)] + [("final", run) for run in design.runs(body)]
    found, counts = [], {"tuning": {}, "final": {}}
    retry = body["stopping_rule"]["on_failed_run"] == "retry_once_then_report"
    for kind, run in plan:
        answers = by_key.get(run.key, [])
        status = _status(answers, retry)
        counts[kind][status] = counts[kind].get(status, 0) + 1
        found.append(Planned(run.key, kind, run.cell.id, run.model, run.seed, run.executor, status,
                             len(answers), tuple(row["id"] for row in answers)))
    keys = {run.key for _, run in plan}
    counts = {kind: {status: count[status] for status in STATUSES if status in count}
              for kind, count in counts.items() if count}
    return State(
        runs=found, counts=counts, planned=len(plan), attempted=len(by_key),
        max_runs=body["stopping_rule"]["max_runs"],
        repeated=[row.key for row in found
                  if sum(1 for answer in by_key.get(row.key, []) if answer["status"] == "completed") > 1],
        unplanned=sorted(key for key in by_key if key not in keys))
