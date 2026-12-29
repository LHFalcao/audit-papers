"""The error analyses of a study: where the error of each model lies, in each cell.

For every cell and every model with a completed final run, and for each metric of the protocol
that has a loss per row (MSE, MAE), three breakdowns of the error are recorded: by forecast
step, by channel, by period of the forecast origin (the test period cut in three). Each is the
breakdown of one run (`metrics.error_breakdown`) averaged over the completed seeds.

Every row is an exploratory analysis and says why: it describes, it tests no hypothesis. The
judge of gate 4 does not read these rows and no claim is made from them; they are for the
human who reads the conclusions. One Markdown file per metric is written under the home with
the ends of each breakdown; the whole of it is in the rows.

A second call writes no row. A grid that is not finished is refused, and so is a prediction
table that is not the file that was recorded.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import design, grid, hypotheses, metrics, store
from . import protocol as protocol_mod
from .db import Database
from .ids import new_id
from .provenance import Provenance

ACTOR = "tool:erroranalysis"
TEST = "error_analysis"
WHY = ("error analysis: a description of where the error lies, with no hypothesis and no test; "
       "not a confirmatory analysis of the protocol")


class ErrorAnalysisError(RuntimeError):
    """The errors of this study cannot be analysed here."""


def _one(db: Database, home: Path, project_id: str, body: dict, cell: design.Cell, model: str,
         planned: list[grid.Planned]) -> list[dict]:
    """The rows of one model in one cell: one per metric and breakdown. An empty list when no run completed."""
    runs, seeds, failed, frames = [], [], [], []
    for item in planned:
        # Every seed that did not complete: failed, or left unmade for want of a tuning point (unchosen).
        if item.status != "completed":
            failed.append(item.seed)
            continue
        try:
            run_id, frame = hypotheses.predictions(db, home, project_id, item.key)
        except hypotheses.HypothesisError as error:
            raise ErrorAnalysisError(str(error).replace("nothing is tested from it",
                                                        "nothing is analysed from it")) from error
        runs.append(run_id)
        seeds.append(item.seed)
        frames.append(frame)
    rows = []
    for metric in body["metrics"]:
        if metric not in hypotheses.LOSS or not frames:
            continue
        for by in metrics.BREAKDOWNS:
            try:
                each = [metrics.error_breakdown(frame, by, hypotheses.LOSS[metric]) for frame in frames]
            except ValueError as error:
                raise ErrorAnalysisError(f"{model} in {cell.id}, by {by}: {error}") from error
            if any(not one.index.equals(each[0].index) for one in each):
                raise ErrorAnalysisError(f"{model} in {cell.id}: the seeds do not have the same {by}s; "
                                         "their errors cannot be averaged")
            mean = sum(one.to_numpy() for one in each) / len(each)
            rows.append({
                "design": {"study": body["id"], "cell": cell.id, "dataset": cell.dataset, "lookback": cell.lookback,
                           "horizon": cell.horizon, "model": model, "metric": metric,
                           "loss": hypotheses.LOSS[metric], "by": by, "seeds": seeds, "failed_seeds": failed,
                           "runs": runs},
                "result": {"parts": [str(part) for part in each[0].index.tolist()],
                           "values": [float(value) for value in mean], "n_seeds": len(each)}})
    return rows


def _told(rows) -> list[dict]:
    told = []
    for row in rows:
        said, result = json.loads(row["design_json"]), json.loads(row["result_json"])
        parts, values = result["parts"], result["values"]
        low = min(range(len(values)), key=values.__getitem__)
        high = max(range(len(values)), key=values.__getitem__)
        told.append({"analysis_id": row["id"], "cell": said["cell"], "model": said["model"], "metric": said["metric"],
                     "by": said["by"], "seeds": said["seeds"], "failed_seeds": said["failed_seeds"],
                     "parts": len(parts), "first": {"part": parts[0], "value": values[0]},
                     "last": {"part": parts[-1], "value": values[-1]},
                     "lowest": {"part": parts[low], "value": values[low]},
                     "highest": {"part": parts[high], "value": values[high]},
                     # The file prints every period, and only the ends of the other two breakdowns.
                     "values": values if said["by"] == "period" else None})
    return told


def _files(home: Path, found: protocol_mod.Protocol, told: list[dict]) -> dict:
    body = found.body
    folder = home / "studies" / body["id"]
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for metric in dict.fromkeys(entry["metric"] for entry in told):
        lines = [f"# {body['id']}: where the {metric} lies (exploratory: a description, no hypothesis is tested)", "",
                 ("Mean over the completed seeds. Step: the first and the last step of the forecast. Channel: the "
                 "channels with the lowest and the highest error. Period: the forecast origins in order, cut in "
                 "three. The whole of each breakdown is in the analysis rows."), ""]
        mine = [entry for entry in told if entry["metric"] == metric]
        for cell in dict.fromkeys(entry["cell"] for entry in mine):
            lines += [f"## {cell}", "",
                      ("| model | seeds | first step | last step | lowest channel | highest channel | "
                      "period 1 | period 2 | period 3 |"),
                      "|---|---|---|---|---|---|---|---|---|"]
            for model in dict.fromkeys(entry["model"] for entry in mine if entry["cell"] == cell):
                breakdowns = {entry["by"]: entry for entry in mine if (entry["cell"], entry["model"]) == (cell, model)}
                step, channel, period = breakdowns["step"], breakdowns["channel"], breakdowns["period"]
                seeds = str(len(step["seeds"])) + (f" ({len(step['failed_seeds'])} failed)"
                                                   if step["failed_seeds"] else "")
                lines.append(
                    f"| {model} | {seeds} | {step['first']['value']:.4f} | {step['last']['value']:.4f} | "
                    f"{channel['lowest']['part']}: {channel['lowest']['value']:.4f} | "
                    f"{channel['highest']['part']}: {channel['highest']['value']:.4f} | "
                    + " | ".join(f"{value:.4f}" for value in period["values"]) + " |")
            lines.append("")
        lines.append(f"protocol sha256: {found.sha256}")
        path = folder / f"errors-{metric}.md"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        files[metric] = str(path)
    return files


def run(db: Database, home: str | Path, directory: str | Path, *, run_ref: str | None = None) -> dict:
    """Record the error analyses of the study in ``directory``, once, and write their files.

    Returns ``analyses`` (one entry per cell, model, metric and breakdown), ``written`` (rows
    this call wrote), ``files`` (by metric) and ``missing`` (a cell and model with no completed run).
    """
    home = Path(home)
    found = protocol_mod.load(directory, hypotheses.CONTRACT)
    body = found.body
    wrong = design.problems(body)
    if wrong:
        raise ErrorAnalysisError("the design has problems: " + "; ".join(wrong))
    final = [item for item in grid.state(db, body).runs if item.kind == "final"]
    # A final run left unmade for want of a tuning point is reported (`grid.REPORTED`), as `hypotheses`
    # reads it: its cell and model have no completed run and are listed under ``missing``.
    unfinished = [item for item in final if item.status not in grid.REPORTED]
    if unfinished:
        raise ErrorAnalysisError(f"the grid is not finished: {len(unfinished)} of {len(final)} final runs are "
                                 "neither completed nor reported as failed")
    project = db.one("SELECT id FROM project WHERE name = ?", (store.project_name(body),))
    experiment = project and db.one(
        "SELECT e.id FROM experiment e JOIN protocol p ON p.id = e.protocol_id WHERE e.project_id = ? "
        "AND e.name = ? AND p.project_id = ? AND p.sha256 = ?",
        (project["id"], hypotheses.EXPERIMENT, project["id"], found.sha256))
    if not experiment:
        raise ErrorAnalysisError("no run of this version of the study protocol is recorded: nothing to analyse")
    project_id = project["id"]

    missing = [{"cell": cell.id, "model": model["name"]} for cell in design.cells(body) for model in body["models"]
               if any((item.model, item.cell) == (model["name"], cell.id) for item in final)
               and not any((item.model, item.cell, item.status) == (model["name"], cell.id, "completed")
                           for item in final)]
    query = ("SELECT id, design_json, result_json FROM analysis WHERE project_id = ? AND test = ? "
             "AND protocol_sha256 = ? ORDER BY created_at, id")
    recorded = db.query(query, (project_id, TEST, found.sha256))
    written = 0
    if not recorded:
        rows = [row for cell in design.cells(body) for model in body["models"]
                for row in _one(db, home, project_id, body, cell, model["name"],
                                [item for item in final if (item.model, item.cell) == (model["name"], cell.id)])]
        prov = Provenance(ACTOR, f"protocol:{found.sha256}", run_ref=run_ref or new_id("pip"))
        with db.tx():
            for row in rows:
                store.insert(db, "analysis", {
                    "project_id": project_id, "experiment_id": experiment["id"], "kind": "exploratory", "test": TEST,
                    "design_json": row["design"], "result_json": row["result"], "protocol_sha256": found.sha256,
                    "deviation": WHY}, prov)
        written = len(rows)
        recorded = db.query(query, (project_id, TEST, found.sha256))
    told = _told(recorded)
    return {"analyses": told, "written": written, "files": _files(home, found, told), "missing": missing}
