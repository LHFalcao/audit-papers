"""The tests of a study's hypotheses: one for each hypothesis in each of its cells.

Read from the final runs of a finished grid. The loss of a forecast origin is, for each of
the two models, the mean over the seeds that completed; the two series are compared by the
test the hypothesis names, in the direction it names. Every test of the study is one family:
the correction the study asks for is applied over all of them, and a hypothesis is rejected
when its adjusted p-value is below its own level.

Each test is an `analysis` row of the grid's experiment: confirmatory when the study is
signed and every planned run of the two models completed, exploratory with the reasons
otherwise. The reasons (P-09, ADR-058): the study is not signed; a model was written by an
agent; a run failed, or was never made because no tuning run of its model completed; a run
read was made under another version of the protocol (a run is found by its key in any
version, so that a reworded hypothesis keeps it, but a test on it is not shown to have been
registered before it; a run trained elsewhere belongs to the version its package was staged
under); the leak checks of the cell's pipeline, or of a run's saved table, found something.
The leak checks are made again here (`leaks`), once for the whole grid: on the series read as
the grid runner reads it (`gridrun.series`), so a study is tested only where its data can be
read, and on the saved table of every completed final run. `run` returns what they found, and
`conclude` reads it from there: the checks have one source. Every test records where each of its runs
came from (`sources` of its result, ADR-057: the executor, and for a run trained elsewhere the
device and release of PyTorch it trained on); a mix of executors is reported there and not
judged, since the agreement ADR-057 asks for is recorded in no place this code reads. A test
that could not be made counts in the family as a p-value of 1. A final run left unmade for want
of a tuning point is reported (`grid.REPORTED`). Nothing is concluded here: no claim is written.

What this code does not have is refused before anything is read: the only statistic is
Diebold-Mariano, on forecast origins, with the squared or the absolute error.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import design, grid, gridrun, leakage, metrics, results, store
from . import protocol as protocol_mod
from .db import Database
from .hashing import sha256_file
from .ids import new_id
from .provenance import Provenance
from .stats import multiple
from .stats.contract import Design, DesignError, Unit, choose_test
from .stats.contract import run as run_test
from .tables import read_table

ACTOR = "tool:hypotheses"
CONTRACT = gridrun.CONTRACT
EXPERIMENT = gridrun.EXPERIMENT     # the experiment the grid runner records the runs under
TEST = "hypothesis_test"
STATISTICS = ("diebold_mariano",)
UNITS = ("forecast_origin",)
LOSS = {"mse": "squared_error", "mae": "absolute_error"}
ALTERNATIVE = {"first_better": "less", "second_better": "greater", "two_sided": "two-sided"}


class HypothesisError(RuntimeError):
    """The hypotheses of this study cannot be tested here."""


def problems(body: dict) -> list[str]:
    """What stops this code from making the tests the study asks for, one sentence each: a statistic,
    a unit of analysis or a metric it does not have. An empty list: nothing stops it."""
    wrong = []
    for hypothesis in body["hypotheses"]:
        test = hypothesis["test"]
        if test["statistic"] not in STATISTICS:
            wrong.append(f"{hypothesis['id']} asks for {test['statistic']}: this code has {', '.join(STATISTICS)}")
        if test["unit_of_analysis"] not in UNITS:
            wrong.append(f"{hypothesis['id']} is on the unit '{test['unit_of_analysis']}': "
                         f"this code has {', '.join(UNITS)}")
        if test["metric"] not in LOSS:
            wrong.append(f"{hypothesis['id']} is on the metric '{test['metric']}': a loss per forecast origin "
                         f"is written for {', '.join(LOSS)}")
    return wrong


def predictions(db: Database, home: Path, project_id: str, plan_key: str, use: str = "tested"):
    """The completed run that answers a planned run (the first, if repeated) and its prediction table,
    read only when the file is the one that was recorded. ``use`` is the word of the refusal for what
    the caller would have done with the table ("nothing is tested from it"; the error analysis says
    "analysed")."""
    run = results.first_completed(db, project_id, plan_key)
    kept = db.one("SELECT uri, sha256 FROM artifact WHERE project_id = ? AND run_id = ? AND kind = 'predictions' "
                  "ORDER BY created_at, id LIMIT 1", (project_id, run["id"]))
    path = home / kept["uri"] if kept else None
    if path is None or not path.exists() or sha256_file(path) != kept["sha256"]:
        raise HypothesisError(f"the prediction table of run {run['id']} is not the file that was recorded: "
                              f"nothing is {use} from it")
    return run["id"], read_table(path)


def _table(db: Database, home: Path, project_id: str, plan_key: str, tables: dict):
    """`predictions` of a planned run, read once in a call."""
    if plan_key not in tables:
        tables[plan_key] = predictions(db, home, project_id, plan_key)
    return tables[plan_key]


def leaks(db: Database, home: Path, body: dict, project_id: str, final: list[grid.Planned], data: dict,
          tables: dict | None = None) -> list[dict]:
    """What the leak checks find in a finished grid, made again: in the pipeline of each cell (the
    split, the scaling, the rows after a forecast origin; ``run_id`` None), as the grid runner checks
    it before the first run of the cell (`gridrun.pipeline_findings`), and in the saved prediction
    table of each completed final run, as `localrun` checks it when the run is made. ``data`` is
    `gridrun.series`. Deterministic; writes nothing. The one source of the leak findings of a
    study: its tests and its conclusions both read this."""
    tables = {} if tables is None else tables
    cells = {cell.id: cell for cell in design.cells(body)}
    found = [{"cell": cell.id, "model": None, "run_id": None, "check": finding.check, "message": finding.message}
             for cell in cells.values() for finding in gridrun.pipeline_findings(data[cell.dataset], cell)]
    for item in final:
        if item.status != "completed":
            continue
        cell = cells[item.cell]
        series = data[cell.dataset]
        run_id, frame = _table(db, home, project_id, item.key, tables)
        found += [{"cell": cell.id, "model": item.model, "run_id": run_id, "check": finding.check,
                   "message": finding.message}
                  for finding in leakage.check_predictions(frame, series.values, series.split, cell.lookback,
                                                           cell.horizon, list(series.manifest["columns"]))]
    return found


def _losses(db: Database, home: Path, project_id: str, planned: list[grid.Planned], loss: str,
            tables: dict, found_leaks: list[dict]) -> dict:
    """What the completed final runs of one model in one cell give: the runs, their seeds, the loss
    per forecast origin averaged over them, the seeds that failed or were never made, and what the
    leak check of each saved table found (``found_leaks``, from `leaks`)."""
    runs, seeds, failed, unchosen, series, said = [], [], [], [], [], []
    for item in planned:
        if item.status == "unchosen":       # never made: no tuning run of the model completed
            unchosen.append(item.seed)
            continue
        if item.status != "completed":
            failed.append(item.seed)
            continue
        run_id, frame = _table(db, home, project_id, item.key, tables)
        said += [f"the leak check of run {run_id} found: {leak['message']}" for leak in found_leaks
                 if leak["run_id"] == run_id]
        losses = metrics.origin_losses(frame, loss)
        if series and not losses.index.equals(series[0].index):
            raise HypothesisError(f"run {run_id} has other forecast origins than the other seeds of its model")
        runs.append(run_id)
        seeds.append(item.seed)
        series.append(losses)
    mean = sum(one.to_numpy() for one in series) / len(series) if series else None
    return {"runs": runs, "seeds": seeds, "failed": failed, "unchosen": unchosen, "mean": mean,
            "origins": series[0].index if series else None, "leaks": said}


def _version(db: Database, project_id: str, run_id: str) -> str:
    """The sha256 of the protocol a run was made under, or "none" if none is recorded. A run trained
    elsewhere was made under the version its package was staged under (the plan of its job), whatever
    version was signed when it came back; a run made here, under its experiment's."""
    row = db.one("SELECT p.sha256 AS sha256, r.config_json AS config_json FROM run r "
                 "JOIN experiment e ON e.id = r.experiment_id JOIN protocol p ON p.id = e.protocol_id "
                 "WHERE r.project_id = ? AND r.id = ?", (project_id, run_id))
    if not row:
        return "none"
    job = (json.loads(row["config_json"] or "{}") or {}).get("job")
    staged = ((job.get("plan") or {}) if isinstance(job, dict) else {}).get("protocol_sha256")
    return staged if isinstance(staged, str) and staged else row["sha256"]


def source(db: Database, project_id: str, run_id: str) -> str:
    """Where a run was made (ADR-057): its executor and, for a run trained elsewhere, the device and the
    release of PyTorch it says it trained on (`trained_on`, as `deeprun` records it)."""
    row = db.one("SELECT executor, env_json FROM run WHERE project_id = ? AND id = ?", (project_id, run_id))
    trained = json.loads(row["env_json"] or "{}").get("trained_on")
    if not isinstance(trained, dict):
        return row["executor"]
    return f"{row['executor']} ({trained.get('device') or 'cpu'}, torch {trained.get('torch')})"


def _one(db: Database, home: Path, project_id: str, body: dict, final: list[grid.Planned], hypothesis: dict,
         cell: design.Cell, found: protocol_mod.Protocol, tables: dict, found_leaks: list[dict]) -> dict:
    """One test: its design, its result before the correction, and why it is not confirmatory.

    ``tables`` holds the prediction tables read in this call and ``found_leaks`` what the leak checks
    of the grid found (`leaks`).
    """
    test = hypothesis["test"]
    first, second = test["comparison"]
    direction = test.get("direction", "two_sided")
    deviations = [] if found.signed else ["the study protocol is not signed"]
    # ADR-058: what code written by an agent produces is not confirmatory evidence, whatever else holds.
    deviations += [f"{name} was written by an agent: what its code produces is not confirmatory evidence"
                   for name in (first, second) if name in design.agent_models(body)]
    # P-09: leakage in the pipeline or in a run read makes the analysis exploratory.
    deviations += [f"the leak check of the pipeline found: {leak['message']}" for leak in found_leaks
                   if leak["run_id"] is None and leak["cell"] == cell.id]
    read = {}
    for name in (first, second):
        read[name] = _losses(db, home, project_id,
                             [item for item in final if (item.model, item.cell) == (name, cell.id)],
                             LOSS[test["metric"]], tables, found_leaks)
        if read[name]["unchosen"]:
            deviations.append(f"no tuning run of {name} completed: its final runs here were not made")
        if not read[name]["runs"]:
            deviations.append(f"no completed run of {name} in this cell: the test was not made")
        if read[name]["runs"]:
            deviations += [f"{name}: the run of seed {seed} failed and is left out of the mean"
                           for seed in read[name]["failed"]]
        deviations += read[name]["leaks"]
    # A run is found by its key in any version of the protocol (a reworded hypothesis keeps it, P-59);
    # a test on runs of another version is not shown to have been registered before them. The versions
    # are not compared here, so the deviation says no more than that.
    versions = [_version(db, project_id, run) for name in (first, second) for run in read[name]["runs"]]
    other = sorted(set(versions) - {found.sha256})
    if other:
        deviations.append(f"{len([v for v in versions if v != found.sha256])} of the runs read were made under "
                          f"another version of the protocol (sha256 {', '.join(v[:12] + '...' for v in other)}): "
                          "whether this test was registered before them is not checked here")
    # ADR-057: a report says which runs came from where. Whether a mix of executors is allowed is the
    # measured agreement's to say, and no code reads it yet: it is reported, not judged.
    sources = {name: {run: source(db, project_id, run) for run in read[name]["runs"]} for name in (first, second)}
    said = {"study": body["id"], "hypothesis": hypothesis["id"], "cell": cell.id, "dataset": cell.dataset,
            "horizon": cell.horizon, "models": [first, second], "metric": test["metric"],
            "loss": LOSS[test["metric"]], "statistic": test["statistic"],
            "unit_of_analysis": test["unit_of_analysis"], "direction": direction, "n_units": 0,
            "seeds": {name: read[name]["seeds"] for name in (first, second)},
            "runs": {name: read[name]["runs"] for name in (first, second)}}
    result, error = None, None
    if all(read[name]["runs"] for name in (first, second)):
        if not read[first]["origins"].equals(read[second]["origins"]):
            raise HypothesisError(f"{hypothesis['id']} in {cell.id}: the forecast origins of {first} and {second} "
                                  "differ; the comparison is not paired")
        said["n_units"] = len(read[first]["origins"])
        units = Design(models=(first, second), paired=True, horizon=cell.horizon,
                       units=tuple(Unit(str(origin), cell.dataset, "forecast_origin")
                                   for origin in read[first]["origins"]))
        try:
            supported = choose_test(units)
            if supported != test["statistic"]:
                raise DesignError(f"the design supports {supported}, not {test['statistic']}")
            result = run_test(units, {first: read[first]["mean"], second: read[second]["mean"]},
                              alternative=ALTERNATIVE[direction])["result"]
        except (ValueError, ArithmeticError) as problem:
            error = str(problem)
            deviations.append(f"the test could not be computed: {error}")
    return {"design": said, "result": result, "error": error, "alpha": test["alpha"],
            "p_value": result["p_value"] if result else None, "deviations": deviations, "sources": sources}


def _told(rows) -> list[dict]:
    told = []
    for row in rows:
        said, result = json.loads(row["design_json"]), json.loads(row["result_json"])
        told.append({"analysis_id": row["id"], "hypothesis": said["hypothesis"], "cell": said["cell"],
                     "models": said["models"], "direction": said["direction"], "kind": row["kind"],
                     "deviation": row["deviation"], "alpha": result["alpha"], "p_value": result["p_value"],
                     "adjusted_p_value": result["adjusted_p_value"], "correction": result["correction"],
                     "family": result["family"], "reject_h0": result["reject_h0"]})
    return told


def run(db: Database, home: str | Path, directory: str | Path, *, run_ref: str | None = None) -> dict:
    """Test every hypothesis of the study in ``directory`` and record each test once.

    Tests recorded under this sha256 are returned as recorded: those made before the signature stay
    exploratory with that reason.

    Returns ``tests`` (one entry per hypothesis and cell, in the order of the protocol),
    ``written``, how many rows this call wrote (none when the same tests were already recorded),
    and ``leaks``, what the leak checks of the grid find now (`leaks`): every call makes them again.
    """
    home = Path(home)
    found = protocol_mod.load(directory, CONTRACT)
    body = found.body
    wrong = design.problems(body)
    if wrong:
        raise HypothesisError("the design has problems: " + "; ".join(wrong))
    wrong = problems(body)
    if wrong:
        raise HypothesisError("this study cannot be tested here: " + "; ".join(wrong))
    final = [item for item in grid.state(db, body).runs if item.kind == "final"]
    unfinished = [item for item in final if item.status not in grid.REPORTED]
    if unfinished:
        raise HypothesisError(f"the grid is not finished: {len(unfinished)} of {len(final)} final runs are neither "
                              "completed nor reported as failed")
    project = db.one("SELECT id FROM project WHERE name = ?", (store.project_name(body),))
    experiment = project and db.one(
        "SELECT e.id FROM experiment e JOIN protocol p ON p.id = e.protocol_id WHERE e.project_id = ? "
        "AND e.name = ? AND p.project_id = ? AND p.sha256 = ?", (project["id"], EXPERIMENT, project["id"], found.sha256))
    if not experiment:
        raise HypothesisError("no run of this version of the study protocol is recorded: nothing to test")
    data = gridrun.series(home, found)
    wrong = [item for item in data.values() if isinstance(item, str)]
    if wrong:
        raise HypothesisError("the leak checks of the study cannot be made: " + "; ".join(wrong))
    tables: dict = {}
    found_leaks = leaks(db, home, body, project["id"], final, data, tables)

    tests = [_one(db, home, project["id"], body, final, hypothesis, cell, found, tables, found_leaks)
             for hypothesis in body["hypotheses"] for cell in design.hypothesis_cells(body, hypothesis)]
    correction = body["analysis"]["multiple_comparisons"]["correction"]
    adjusted = multiple.adjust([1.0 if test["p_value"] is None else test["p_value"] for test in tests], correction)

    query = ("SELECT id, kind, deviation, design_json, result_json FROM analysis WHERE project_id = ? AND test = ? "
             "AND protocol_sha256 = ? ORDER BY created_at, id")
    recorded = db.query(query, (project["id"], TEST, found.sha256))
    if recorded:
        if [json.loads(row["design_json"]) for row in recorded] != json.loads(json.dumps(
                [test["design"] for test in tests])):
            raise HypothesisError("the hypotheses of this study were already tested, from other runs than the ones "
                                  "the grid has now: nothing is written over a recorded test")
        return {"tests": _told(recorded), "written": 0, "leaks": found_leaks}

    prov = Provenance(ACTOR, f"protocol:{found.sha256}", run_ref=run_ref or new_id("pip"))
    with db.tx():
        for test, value in zip(tests, adjusted, strict=True):
            store.insert(db, "analysis", {
                "project_id": project["id"], "experiment_id": experiment["id"],
                "kind": "exploratory" if test["deviations"] else "confirmatory", "test": TEST,
                "design_json": test["design"],
                "result_json": {"test": test["design"]["statistic"], "alpha": test["alpha"],
                                "result": test["result"], "error": test["error"], "p_value": test["p_value"],
                                "adjusted_p_value": value, "correction": correction, "family": len(tests),
                                "reject_h0": bool(test["p_value"] is not None and value < test["alpha"]),
                                "sources": test["sources"]},
                "protocol_sha256": found.sha256, "deviation": "; ".join(test["deviations"]) or None,
            }, prov)
    return {"tests": _told(db.query(query, (project["id"], TEST, found.sha256))), "written": len(tests),
            "leaks": found_leaks}
