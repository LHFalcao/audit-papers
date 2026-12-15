"""The tests of a study's hypotheses: one for each hypothesis in each of its cells.

Read from the final runs of a finished grid. The loss of a forecast origin is, for each of
the two models, the mean over the seeds that completed; the two series are compared by the
test the hypothesis names, in the direction it names. Every test of the study is one family:
the correction the study asks for is applied over all of them, and a hypothesis is rejected
when its adjusted p-value is below its own level.

Each test is an `analysis` row of the grid's experiment: confirmatory when the study is
signed and every planned run of the two models completed, exploratory with the reason
otherwise. A test that could not be made counts in the family as a p-value of 1. Nothing
is concluded here: no claim is written.

What this code does not have is refused before anything is read: the only statistic is
Diebold-Mariano, on forecast origins, with the squared or the absolute error.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import design, grid, metrics, store
from . import protocol as protocol_mod
from .db import Database
from .hashing import sha256_file
from .ids import new_id
from .provenance import Provenance
from .stats import multiple
from .stats.contract import Design, DesignError, Unit, choose_test
from .stats.dm import diebold_mariano
from .tables import read_table

ACTOR = "tool:hypotheses"
CONTRACT = "study_protocol"
EXPERIMENT = "grid"
TEST = "hypothesis_test"
STATISTICS = ("diebold_mariano",)
UNITS = ("forecast_origin",)
LOSS = {"mse": "squared_error", "mae": "absolute_error"}
ALTERNATIVE = {"first_better": "less", "second_better": "greater", "two_sided": "two-sided"}


class HypothesisError(RuntimeError):
    """The hypotheses of this study cannot be tested here."""


def _refused(body: dict) -> list[str]:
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


def predictions(db: Database, home: Path, project_id: str, plan_key: str):
    """The completed run that answers a planned run (the first, if repeated) and its prediction table,
    read only when the file is the one that was recorded."""
    run = db.one("SELECT id FROM run WHERE project_id = ? AND plan_key = ? AND status = 'completed' "
                 "ORDER BY created_at, id LIMIT 1", (project_id, plan_key))
    kept = db.one("SELECT uri, sha256 FROM artifact WHERE project_id = ? AND run_id = ? AND kind = 'predictions' "
                  "ORDER BY created_at, id LIMIT 1", (project_id, run["id"]))
    path = home / kept["uri"] if kept else None
    if path is None or not path.exists() or sha256_file(path) != kept["sha256"]:
        raise HypothesisError(f"the prediction table of run {run['id']} is not the file that was recorded: "
                              "nothing is tested from it")
    return run["id"], read_table(path)


def _losses(db: Database, home: Path, project_id: str, planned: list[grid.Planned], loss: str) -> dict:
    """What the completed final runs of one model in one cell give: the runs, their seeds, the loss
    per forecast origin averaged over them, and the seeds that failed."""
    runs, seeds, failed, series = [], [], [], []
    for item in planned:
        if item.status != "completed":
            failed.append(item.seed)
            continue
        run_id, frame = predictions(db, home, project_id, item.key)
        found = metrics.origin_losses(frame, loss)
        if series and not found.index.equals(series[0].index):
            raise HypothesisError(f"run {run_id} has other forecast origins than the other seeds of its model")
        runs.append(run_id)
        seeds.append(item.seed)
        series.append(found)
    mean = sum(one.to_numpy() for one in series) / len(series) if series else None
    return {"runs": runs, "seeds": seeds, "failed": failed, "mean": mean,
            "origins": series[0].index if series else None}


def _one(db: Database, home: Path, project_id: str, body: dict, final: list[grid.Planned], hypothesis: dict,
         cell: design.Cell, signed: bool) -> dict:
    """One test: its design, its result before the correction, and why it is not confirmatory."""
    test = hypothesis["test"]
    first, second = test["comparison"]
    direction = test.get("direction", "two_sided")
    deviations = [] if signed else ["the study protocol is not signed"]
    # ADR-058: what code written by an agent produces is not confirmatory evidence, whatever else holds.
    deviations += [f"{name} was written by an agent: what its code produces is not confirmatory evidence"
                   for name in (first, second) if name in design.agent_models(body)]
    read = {}
    for name in (first, second):
        read[name] = _losses(db, home, project_id,
                             [item for item in final if (item.model, item.cell) == (name, cell.id)],
                             LOSS[test["metric"]])
        if not read[name]["runs"]:
            deviations.append(f"no completed run of {name} in this cell: the test was not made")
        for seed in read[name]["failed"]:
            if read[name]["runs"]:
                deviations.append(f"{name}: the run of seed {seed} failed and is left out of the mean")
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
            if choose_test(units) != test["statistic"]:
                raise DesignError(f"the design supports {choose_test(units)}, not {test['statistic']}")
            result = diebold_mariano(read[first]["mean"], read[second]["mean"], h=cell.horizon,
                                     alternative=ALTERNATIVE[direction]).to_dict()
        except (ValueError, ArithmeticError) as problem:
            error = str(problem)
            deviations.append(f"the test could not be computed: {error}")
    return {"design": said, "result": result, "error": error, "alpha": test["alpha"],
            "p_value": result["p_value"] if result else None, "deviations": deviations}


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

    Returns ``tests`` (one entry per hypothesis and cell, in the order of the protocol) and
    ``written``, how many rows this call wrote: none when the same tests were already recorded.
    """
    home = Path(home)
    found = protocol_mod.load(directory, CONTRACT)
    body = found.body
    wrong = design.problems(body)
    if wrong:
        raise HypothesisError("the design has problems: " + "; ".join(wrong))
    wrong = _refused(body)
    if wrong:
        raise HypothesisError("this study cannot be tested here: " + "; ".join(wrong))
    final = [item for item in grid.state(db, body).runs if item.kind == "final"]
    unfinished = [item for item in final if item.status not in ("completed", "failed")]
    if unfinished:
        raise HypothesisError(f"the grid is not finished: {len(unfinished)} of {len(final)} final runs are neither "
                              "completed nor reported as failed")
    project = db.one("SELECT id FROM project WHERE name = ?", (body["id"],))
    experiment = project and db.one(
        "SELECT e.id FROM experiment e JOIN protocol p ON p.id = e.protocol_id WHERE e.project_id = ? "
        "AND e.name = ? AND p.project_id = ? AND p.sha256 = ?", (project["id"], EXPERIMENT, project["id"], found.sha256))
    if not experiment:
        raise HypothesisError("no run of this version of the study protocol is recorded: nothing to test")

    tests = [_one(db, home, project["id"], body, final, hypothesis, cell, found.signed)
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
        return {"tests": _told(recorded), "written": 0}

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
                                "reject_h0": bool(test["p_value"] is not None and value < test["alpha"])},
                "protocol_sha256": found.sha256, "deviation": "; ".join(test["deviations"]) or None,
            }, prov)
    return {"tests": _told(db.query(query, (project["id"], TEST, found.sha256))), "written": len(tests)}
