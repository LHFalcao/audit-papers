"""What a study concludes from a finished grid: tested hypotheses, results tables, error analyses,
judged claims.

In this order, and nothing of it twice:

1. the hypotheses are tested (`hypotheses`), which refuses a grid that is not finished and
   a test this code does not have;
2. one results table per metric of the protocol is written under the home, from the
   current metrics of the completed final runs, with every planned cell and model;
   then the error analyses are recorded (`erroranalysis`): exploratory rows and one file
   per metric, which the judge does not read and no claim is made from;
3. for the studied model, in every cell where it completed a run, the two claims of
   ADR-038 are written on the first metric the protocol lists: the reproduction (the number
   obtained, set against the published value the study registers for that cell, if it
   registers one) and the mechanism (what the ablation says of it), each with the metric
   rows behind it;
4. the judge of gate 4 is told the roles of the study and assesses each claim within its
   own cell.

It stops there. Sending the conclusions to gate 4 is a separate act (`submit`): it sends
the claims as the judge left them, judges nothing again, and decides nothing. A human does.
"""

from __future__ import annotations

from pathlib import Path

from . import conclusions, design, erroranalysis, grid, hypotheses, metrics, results_table, store
from . import protocol as protocol_mod
from .db import Database
from .ids import new_id
from .provenance import Provenance

ACTOR = "tool:conclude"
KINDS = ("reproduction", "mechanism")
UNJUDGED = "proposed"     # what a claim's assessment is until the judge has read it
_WORD = {"mean_over_seeds": "mean", "median_over_seeds": "median"}


class ConcludeError(RuntimeError):
    """This study cannot be concluded here."""


def _rows(db: Database, project_id: str, experiment_id: str, final: list[grid.Planned]) -> list[dict]:
    """One row per metric of the completed run that answers each planned final run (the first, if repeated)."""
    found = []
    for item in final:
        if item.status != "completed":
            continue
        run = db.one("SELECT id FROM run WHERE project_id = ? AND experiment_id = ? AND plan_key = ? "
                     "AND status = 'completed' ORDER BY created_at, id LIMIT 1", (project_id, experiment_id, item.key))
        if run is None:
            continue
        for metric in db.query("SELECT id, name, value, scale FROM metric WHERE project_id = ? AND run_id = ? "
                               "AND status = 'current' ORDER BY created_at, id", (project_id, run["id"])):
            found.append({"cell": item.cell, "model": item.model, "seed": item.seed, "metric": metric["name"],
                          "value": metric["value"], "metric_id": metric["id"], "scale": metric["scale"]})
    return found


def _tables(home: Path, found: protocol_mod.Protocol, rows: list[dict]) -> tuple[dict, dict]:
    body = found.body
    planned = [{"cell": run.cell.id, "model": run.model, "seed": run.seed} for run in design.runs(body)]
    built = {}
    for metric in body["metrics"]:
        try:
            built[metric] = results_table.build(rows, metric, aggregate=body["analysis"]["aggregate"], planned=planned)
        except results_table.TableError as error:
            raise ConcludeError(f"no results table for {metric}: {error}") from error
    folder = home / "studies" / body["id"]
    folder.mkdir(parents=True, exist_ok=True)
    told = {}
    for metric, table in built.items():
        path = folder / f"results-{metric}.md"
        path.write_text(
            f"# {body['id']}: {metric} ({table.scale} scale, {_WORD[table.aggregate]} over the seeds)\n\n"
            f"{results_table.to_markdown(table).rstrip()}\n\n"
            f"table sha256: {table.sha256}\nprotocol sha256: {found.sha256}\n", encoding="utf-8")
        told[metric] = {"path": str(path), "sha256": table.sha256, "aggregate": table.aggregate,
                        "scale": table.scale}
    return built, told


def _said(entry: results_table.Entry, word: str) -> str:
    runs = f"{entry.n} run(s)"
    if entry.missing_seeds:
        runs += f" of {entry.n + len(entry.missing_seeds)} planned"
    return f"{word} of {runs}" + ("" if entry.std is None else f", std {entry.std:.4f}")


def _texts(body: dict, table: results_table.Table, cell: design.Cell, model: dict) -> dict:
    """The text of the two claims of one model in one cell, and the metric rows each stands on."""
    word, metric = _WORD[table.aggregate], table.metric.upper()
    entry = table.entry(cell.id, model["name"])
    where = f"on {cell.dataset}, horizon {cell.horizon}, lookback {cell.lookback}"
    reproduction = f"{model['name']}: {metric} = {entry.value:.4f} ({_said(entry, word)}) {where}. "
    target = design.target_for(body, cell.id, model["name"], table.metric)
    if target is None:
        reproduction += "No published value is registered for this cell: the number is not compared with one."
    else:
        within = metrics.within_tolerance(entry.value, target["published"], target["tolerance"])
        reproduction += (f"Published: {target['published']}. Tolerance: "
                         f"{metrics.describe_tolerance(target['published'], target['tolerance'])}. "
                         f"Result {'within' if within else 'outside'} the tolerance.")
    ablations = [other for other in body["models"]
                 if other["role"] == "ablation" and other.get("ablation_of") == model["name"]]
    against, parts = [], []
    for other in ablations:
        without = table.entry(cell.id, other["name"])
        if without is not None:
            against += list(without.metric_ids)
            parts.append(f"{model['name']}: {other.get('removes', 'the removed component')} explains the {metric} "
                         f"of {entry.value:.4f} ({_said(entry, word)}) {where}. "
                         f"Without it ({other['name']}): {without.value:.4f} ({_said(without, word)}).")
    if not parts:
        why = (f"No ablation of {model['name']} completed in this cell." if ablations
               else f"The study has no ablation of {model['name']}.")
        parts.append(f"{model['name']}: what explains the {metric} of {entry.value:.4f} ({_said(entry, word)}) "
                     f"{where} is not shown. {why}")
    return {"reproduction": (reproduction, []), "mechanism": (" ".join(parts), against),
            "evidence": list(entry.metric_ids)}


def _recorded(db: Database, project_id: str, experiment_id: str) -> dict:
    """The claims of a study that stand, by cell, kind and model: the first written of each."""
    recorded = {}
    for row in db.query(
            "SELECT DISTINCT c.id, c.kind, c.cell_id, l.model_name, c.created_at FROM claim c JOIN v_claim_lineage l "
            "ON l.claim_id = c.id WHERE c.project_id = ? AND c.experiment_id = ? AND c.stale = 0 "
            "AND c.kind IS NOT NULL AND c.cell_id IS NOT NULL ORDER BY c.created_at, c.id", (project_id, experiment_id)):
        recorded.setdefault((row["cell_id"], row["kind"], row["model_name"]), row["id"])
    return recorded


def _told(db: Database, project_id: str, claim: dict) -> dict:
    """A claim as it is told: its text, the judge's assessment and the arguments against it."""
    row = db.one("SELECT text, assessment FROM claim WHERE id = ?", (claim["claim_id"],))
    return {**claim, "text": row["text"], "assessment": row["assessment"],
            "counterarguments": conclusions.arguments_of(db, project_id, claim["claim_id"])}


def run(db: Database, home: str | Path, directory: str | Path, *, run_ref: str | None = None) -> dict:
    """Conclude the study in ``directory``. A second call writes nothing and says the same."""
    home = Path(home)
    run_ref = run_ref or new_id("pip")
    try:
        tested = hypotheses.run(db, home, directory, run_ref=run_ref)
    except hypotheses.HypothesisError as error:
        raise ConcludeError(str(error)) from error
    found = protocol_mod.load(directory, hypotheses.CONTRACT)
    body = found.body
    project_id = db.one("SELECT id FROM project WHERE name = ?", (body["id"],))["id"]
    experiment_id = db.one(
        "SELECT e.id FROM experiment e JOIN protocol p ON p.id = e.protocol_id WHERE e.project_id = ? "
        "AND e.name = ? AND p.project_id = ? AND p.sha256 = ?",
        (project_id, hypotheses.EXPERIMENT, project_id, found.sha256))["id"]
    final = [item for item in grid.state(db, body).runs if item.kind == "final"]
    built, tables = _tables(home, found, _rows(db, project_id, experiment_id, final))
    table = built[body["metrics"][0]]
    try:
        errors = erroranalysis.run(db, home, directory, run_ref=run_ref)
    except erroranalysis.ErrorAnalysisError as error:
        raise ConcludeError(str(error)) from error

    recorded = _recorded(db, project_id, experiment_id)

    prov = Provenance(ACTOR, f"protocol:{found.sha256}", run_ref=run_ref)
    claims, unclaimed, written = [], [], 0
    with db.tx():
        for cell in design.cells(body):
            for model in body["models"]:
                if model["role"] != "studied":
                    continue
                if table.entry(cell.id, model["name"]) is None:
                    unclaimed.append({"cell": cell.id, "model": model["name"]})
                    continue
                texts = _texts(body, table, cell, model)
                for kind in KINDS:
                    claim_id = recorded.get((cell.id, kind, model["name"]))
                    if claim_id is None:
                        text, against = texts[kind]
                        claim_id = store.insert(db, "claim", {
                            "project_id": project_id, "experiment_id": experiment_id, "kind": kind,
                            "cell_id": cell.id, "text": text}, prov)
                        for metric_id in texts["evidence"]:
                            store.insert(db, "claim_evidence", {"project_id": project_id, "claim_id": claim_id,
                                                                "metric_id": metric_id, "relation": "supports"}, prov)
                        for metric_id in [*texts["evidence"], *against]:
                            store.insert(db, "dependency", {
                                "project_id": project_id, "dependent_type": "claim", "dependent_id": claim_id,
                                "depends_on_type": "metric", "depends_on_id": metric_id}, prov)
                        written += 1
                    claims.append({"claim_id": claim_id, "kind": kind, "cell": cell.id, "model": model["name"]})

    ids = [claim["claim_id"] for claim in claims]
    unjudged = ids and db.one(
        f"SELECT COUNT(*) AS n FROM claim WHERE assessment = ? AND id IN ({','.join('?' * len(ids))})",
        (UNJUDGED, *ids))["n"]
    if written or unjudged:
        conclusions.challenge(db, project_id, experiment_id, run_ref, study={
            "roles": {model["name"]: model["role"] for model in body["models"]},
            "ablation_of": {model["name"]: model["ablation_of"] for model in body["models"]
                            if model["role"] == "ablation" and model.get("ablation_of")}})
    return {"study": body["id"], "signed": found.signed, "tests": tested["tests"], "tests_written": tested["written"],
            "tables": tables, "claims": [_told(db, project_id, claim) for claim in claims],
            "claims_written": written, "unclaimed": unclaimed, "errors": errors}


def submit(db: Database, home: str | Path, directory: str | Path, *, run_ref: str | None = None) -> dict:
    """Send the conclusions of a concluded study to gate 4. Sending twice gives the same request.

    Refused when the study was not concluded under the protocol as it is now, or when a claim
    has no assessment. The request is made of what `run` recorded: nothing is judged here.
    """
    found = protocol_mod.load(directory, hypotheses.CONTRACT)
    body = found.body
    project = db.one("SELECT id FROM project WHERE name = ?", (body["id"],))
    experiment = project and db.one(
        "SELECT e.id FROM experiment e JOIN protocol p ON p.id = e.protocol_id WHERE e.project_id = ? "
        "AND e.name = ? AND p.project_id = ? AND p.sha256 = ?",
        (project["id"], hypotheses.EXPERIMENT, project["id"], found.sha256))
    tested = experiment and db.one(
        "SELECT COUNT(*) AS n FROM analysis WHERE project_id = ? AND experiment_id = ? AND test = ? "
        "AND protocol_sha256 = ?", (project["id"], experiment["id"], hypotheses.TEST, found.sha256))["n"]
    if not tested:
        raise ConcludeError(f"{body['id']} was not concluded under this protocol: run `auditpapers study conclude` "
                            "first")
    project_id, experiment_id = project["id"], experiment["id"]
    recorded = _recorded(db, project_id, experiment_id)
    claims = [_told(db, project_id, {"claim_id": recorded[(cell.id, kind, model["name"])], "kind": kind,
                                     "cell": cell.id, "model": model["name"]})
              for cell in design.cells(body) for model in body["models"] if model["role"] == "studied"
              for kind in KINDS if (cell.id, kind, model["name"]) in recorded]
    if not claims:
        raise ConcludeError(f"{body['id']} has no claim to send: the studied model completed no run")
    unjudged = [claim["claim_id"] for claim in claims if claim["assessment"] == UNJUDGED]
    if unjudged:
        raise ConcludeError("claim(s) not assessed by the judge, so not sent: " + ", ".join(unjudged))
    before = db.one("SELECT COUNT(*) AS n FROM approval WHERE project_id = ?", (project_id,))["n"]
    approval_id = conclusions.request_gate(
        db, project_id, experiment_id,
        sorted(({"claim_id": c["claim_id"], "text": c["text"], "assessment": c["assessment"],
                 "counterarguments": c["counterarguments"]} for c in claims), key=lambda c: c["claim_id"]),
        found.sha256, run_ref or new_id("pip"), source=f"protocol:{found.sha256}")
    after = db.one("SELECT COUNT(*) AS n FROM approval WHERE project_id = ?", (project_id,))["n"]
    return {"study": body["id"], "approval_id": approval_id, "new": after > before,
            "state": db.one("SELECT state FROM approval WHERE id = ?", (approval_id,))["state"], "claims": claims}
