"""What a study concludes from a finished grid: tested hypotheses, results tables, error analyses,
the comparison of the studied model with its ablations, judged claims.

In this order, and nothing of it twice:

1. a grid whose final runs were made under another version of the study protocol than the
   one signed now is refused before anything is written: the tables and the claims would
   read only the runs of this version, the tests read them all. How such a grid is to be
   concluded is the owner's to decide;
2. the hypotheses are tested (`hypotheses`), which refuses a grid that is not finished and
   a test this code does not have;
3. the error analyses are recorded (`erroranalysis`): exploratory rows and one file per metric,
   which the judge does not read and no claim is made from; then one results table per metric of
   the protocol is written under the home, from the current metrics of the completed final runs,
   with every planned cell and model; then, for every ablation of a studied model, in every cell
   where both have a number in the table and on every metric, the comparison the mechanism claim
   states is an exploratory analysis row (`ABLATION_TEST`): the two numbers of the table, their
   difference and whether the removed component explains the result by the judge's rule
   (`conclusions.explained`). A row is written again only when a corrected metric changed the rows
   behind it, and it names the row it replaces;
4. what the leak checks of the grid find is read from step 2, which makes them again
   (`hypotheses.leaks`, the one place they are made for a study): on the data of every cell
   (the split, the scaling, the rows after a forecast origin), read as the grid runner reads
   it (`gridrun.series`), and on the prediction table of every completed final run. They
   write nothing, and they are made before the first row of step 2 is written, so a real
   dataset gone from the bronze layer refuses the call before anything is written, a later
   call as well as the first;
5. for the studied model, in every cell where it completed a run, the two claims of
   ADR-038 are written on the first metric the protocol lists: the reproduction (the number
   obtained, set against the published value the study registers for that cell, if it
   registers one) and the mechanism (what the ablation says of it). Each depends on the
   metric rows behind it and on every row its assessment is read from: the ablation's and
   the reference's for the mechanism; for the reproduction, the reference's on each metric
   where the reference has a registered target in the cell. A correction of any of them
   marks the claim stale (`invalidation`), and the next call writes and judges it again;
6. the judge of gate 4 is told the roles of the study, its aggregate over the seeds and what
   the leak checks found in the data and the runs each claim is read from, and assesses
   each claim within its own cell. It judges again when a claim was written, is not judged,
   or has not yet heard a finding of the leak checks.

A call that is refused writes nothing: every row of a call is written in one transaction, which
a refusal undoes (the tests of step 2 with it), and the files of the results tables are written only
after the last check that can refuse. Beside each results table the file says, for every cell and
model, where its runs came from (ADR-057: the executor, and for a run trained elsewhere the
device and the release of PyTorch); the same is returned under ``sources``.

It stops there. Sending the conclusions to gate 4 is a separate act (`submit`): it sends
the claims as the judge left them, judges nothing again, and decides nothing. A human does.

STATUS: tested on the small study of the tests, on a generated series (`tests/test_conclude.py`):
two versions of the protocol, a median aggregate, a corrected reference and ablation, a split
whose ranges overlap and a finding planted in the prediction tables of one model. A study on a
file of the bronze layer (a generated random walk, of kind real) whose ablation is trained
elsewhere is concluded in `tests/test_conclusions_returned.py`, with returns the test writes as
the job would; no study on a real dataset, and no return of a real job, has been concluded.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import (
    conclusions,
    design,
    erroranalysis,
    grid,
    hypotheses,
    metrics,
    results_table,
    store,
)
from . import protocol as protocol_mod
from .db import Database
from .hashing import sha256_json
from .ids import new_id
from .provenance import Provenance

ACTOR = "tool:conclude"
KINDS = ("reproduction", "mechanism")
UNJUDGED = conclusions.UNJUDGED     # what a claim's assessment is until the judge has read it
_WORD = {"mean_over_seeds": "mean", "median_over_seeds": "median"}
ABLATION_TEST = "ablation_comparison"
ABLATION_WHY = ("the comparison of a model with its ablation on the numbers of the results table: a description "
                "with no test; not a confirmatory analysis of the protocol. After a correction of its numbers, "
                "a later row of the same design replaces this one; that row names this one under 'replaces'")


class ConcludeError(RuntimeError):
    """This study cannot be concluded here."""


def _experiment(db: Database, body: dict, sha256: str) -> tuple[str | None, str | None]:
    """The project of the study and the experiment of this version of its protocol, if recorded."""
    project = db.one("SELECT id FROM project WHERE name = ?", (store.project_name(body),))
    experiment = project and db.one(
        "SELECT e.id FROM experiment e JOIN protocol p ON p.id = e.protocol_id WHERE e.project_id = ? "
        "AND e.name = ? AND p.project_id = ? AND p.sha256 = ?",
        (project["id"], hypotheses.EXPERIMENT, project["id"], sha256))
    return (project["id"] if project else None), (experiment["id"] if experiment else None)


def other_versions(db: Database, found: protocol_mod.Protocol) -> tuple[list[str], int]:
    """The planned final runs answered by a run made under another version of the protocol, and how
    many final runs are planned. None is said when the study cannot be tested for another reason:
    `hypotheses` says why. `study status` reads it too, to say before it is asked what
    `study conclude` refuses."""
    body = found.body
    if design.problems(body) or hypotheses.refused(body):
        return [], 0
    final = [item for item in grid.state(db, body).runs if item.kind == "final"]
    project_id, experiment_id = _experiment(db, body, found.sha256)
    if experiment_id is None or any(item.status not in grid.REPORTED for item in final):
        return [], len(final)
    keys = []
    for item in final:
        # The run that answers a planned run, as `grid` and `hypotheses` read it: the first completed.
        answer = db.one("SELECT experiment_id FROM run WHERE project_id = ? AND plan_key = ? "
                        "AND status = 'completed' ORDER BY created_at, id LIMIT 1", (project_id, item.key))
        if answer is not None and answer["experiment_id"] != experiment_id:
            keys.append(item.key)
    return keys, len(final)


def _heard(db: Database, project_id: str, claim: dict, leaks: list[dict]) -> list[str]:
    """What the leak checks found in the data of a claim's cell and in the runs of the metric rows it
    depends on, said as the judge is to say it."""
    runs = {row["run_id"] for row in db.query(
        "SELECT m.run_id FROM dependency d JOIN metric m ON m.id = d.depends_on_id WHERE d.project_id = ? "
        "AND d.dependent_type = 'claim' AND d.dependent_id = ? AND d.depends_on_type = 'metric'",
        (project_id, claim["claim_id"]))}
    texts = [f"the leak check found in the data of this cell: {leak['message']}" for leak in leaks
             if leak["run_id"] is None and leak["cell"] == claim["cell"]]
    texts += [f"the leak check found in run {leak['run_id']} of {leak['model']}: {leak['message']}"
              for leak in leaks if leak["run_id"] is not None and leak["run_id"] in runs]
    return list(dict.fromkeys(texts))


def _rows(db: Database, project_id: str, experiment_id: str, final: list[grid.Planned]) -> list[dict]:
    """One row per metric of the completed run that answers each planned final run (the first, if repeated),
    with where that run was made (`hypotheses.source`)."""
    rows = []
    for item in final:
        if item.status != "completed":
            continue
        run = db.one("SELECT id FROM run WHERE project_id = ? AND experiment_id = ? AND plan_key = ? "
                     "AND status = 'completed' ORDER BY created_at, id LIMIT 1", (project_id, experiment_id, item.key))
        if run is None:
            continue
        made = hypotheses.source(db, project_id, run["id"])
        for metric in db.query("SELECT id, name, value, scale FROM metric WHERE project_id = ? AND run_id = ? "
                               "AND status = 'current' ORDER BY created_at, id", (project_id, run["id"])):
            rows.append({"cell": item.cell, "model": item.model, "seed": item.seed, "metric": metric["name"],
                          "value": metric["value"], "metric_id": metric["id"], "scale": metric["scale"],
                          "run_id": run["id"], "source": made})
    return rows


def _sources(body: dict, rows: list[dict]) -> list[dict]:
    """Where the runs behind the numbers of each cell and model came from (ADR-057: a report says which
    runs came from where): how many runs each executor made, in the order of the grid."""
    runs: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        runs.setdefault((row["cell"], row["model"]), {})[row["run_id"]] = row["source"]
    entries = []
    for cell in design.cells(body):
        for model in body["models"]:
            made = runs.get((cell.id, model["name"]))
            if made:
                counted: dict[str, int] = {}
                for where in made.values():
                    counted[where] = counted.get(where, 0) + 1
                entries.append({"cell": cell.id, "model": model["name"], "runs": counted})
    return entries


def _built(found: protocol_mod.Protocol, rows: list[dict]) -> dict:
    """The results table of each metric of the protocol, or a refusal. Nothing is written."""
    body = found.body
    planned = [{"cell": run.cell.id, "model": run.model, "seed": run.seed} for run in design.runs(body)]
    built = {}
    for metric in body["metrics"]:
        try:
            built[metric] = results_table.build(rows, metric, aggregate=body["analysis"]["aggregate"], planned=planned)
        except results_table.TableError as error:
            raise ConcludeError(f"no results table for {metric}: {error}") from error
    return built


def _tables(home: Path, found: protocol_mod.Protocol, built: dict, sources: list[dict]) -> dict:
    """Write the file of each results table, with where the runs of each cell and model came from."""
    body = found.body
    folder = home / "studies" / body["id"]
    folder.mkdir(parents=True, exist_ok=True)
    came = ["## Where the runs came from (ADR-057)", "", "| cell | model | runs |", "|---|---|---|"]
    came += [f"| {entry['cell']} | {entry['model']} | "
             + "; ".join(f"{where}: {count}" for where, count in entry["runs"].items()) + " |" for entry in sources]
    files = {}
    for metric, table in built.items():
        path = folder / f"results-{metric}.md"
        path.write_text(
            f"# {body['id']}: {metric} ({table.scale} scale, {_WORD[table.aggregate]} over the seeds)\n\n"
            f"{results_table.to_markdown(table).rstrip()}\n\n" + "\n".join(came) + "\n\n"
            f"table sha256: {table.sha256}\nprotocol sha256: {found.sha256}\n", encoding="utf-8")
        files[metric] = {"path": str(path), "sha256": table.sha256, "aggregate": table.aggregate,
                        "scale": table.scale}
    return files


def _said(entry: results_table.Entry, word: str) -> str:
    """How many runs a number of the table is the aggregate of, and their spread: the table's own, the
    sample standard deviation, named as such (ADR-057)."""
    runs = f"{entry.n} run(s)"
    if entry.missing_seeds:
        runs += f" of {entry.n + len(entry.missing_seeds)} planned"
    return f"{word} of {runs}" + ("" if entry.std is None else f", sample std {entry.std:.4f}")


def _texts(body: dict, table: results_table.Table, cell: design.Cell, model: dict) -> dict:
    """The text of the two claims of one model in one cell, and the metric rows each stands on.

    A dict by key: ``reproduction`` and ``mechanism``, the texts of the two claims; ``evidence``, the
    metric rows both claims stand on; ``against``, the metric rows of the ablations the mechanism is
    read from."""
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
            # The text states the mechanism claim of ADR-038 as claimed, whatever the two numbers are:
            # whether the ablation bears it out is for the judge to say (`conclusions.explained`), and it
            # refutes the claim when it does not.
            parts.append(f"{model['name']}: {other.get('removes', 'the removed component')} explains the {metric} "
                         f"of {entry.value:.4f} ({_said(entry, word)}) {where}. "
                         f"Without it ({other['name']}): {without.value:.4f} ({_said(without, word)}).")
    if not parts:
        why = (f"No ablation of {model['name']} completed in this cell." if ablations
               else f"The study has no ablation of {model['name']}.")
        parts.append(f"{model['name']}: what explains the {metric} of {entry.value:.4f} ({_said(entry, word)}) "
                     f"{where} is not shown. {why}")
    return {"reproduction": reproduction, "mechanism": " ".join(parts), "evidence": list(entry.metric_ids),
            "against": against}


def _number(entry: results_table.Entry) -> dict:
    return {"value": entry.value, "n": entry.n, "std": entry.std, "metric_ids": list(entry.metric_ids),
            "missing_seeds": list(entry.missing_seeds)}


def _ablation_rows(body: dict, built: dict) -> list[tuple[dict, dict]]:
    """The comparison of each studied model with each of its ablations, on every metric of the protocol, in
    every cell where both have a number in the table: the design and the result of one analysis row each."""
    pairs = [(model["name"], other) for model in body["models"] if model["role"] == "studied"
             for other in body["models"] if other["role"] == "ablation" and other.get("ablation_of") == model["name"]]
    pairs_rows = []
    for metric in body["metrics"]:
        table = built[metric]
        for cell in design.cells(body):
            for name, other in pairs:
                full, without = table.entry(cell.id, name), table.entry(cell.id, other["name"])
                if full is None or without is None:
                    continue
                pairs_rows.append((
                    {"study": body["id"], "cell": cell.id, "dataset": cell.dataset, "lookback": cell.lookback,
                     "horizon": cell.horizon, "model": name, "ablation": other["name"],
                     "removes": other.get("removes"), "metric": metric, "scale": table.scale,
                     "aggregate": table.aggregate},
                    {"model": _number(full), "ablation": _number(without),
                     "difference": without.value - full.value,
                     "relative_difference": (without.value - full.value) / full.value if full.value else None,
                     "explains": conclusions.explained(full.value, without.value),
                     "rule": conclusions.ABLATION_RULE}))
    return pairs_rows


def _ablations(db: Database, found: protocol_mod.Protocol, built: dict, project_id: str, experiment_id: str,
               run_ref: str) -> dict:
    """Record the comparison of each studied model with its ablations as exploratory analysis rows, each
    once: a row is written again only when the metric rows behind its numbers changed (a correction).
    Returns the rows that stand now (``analyses``) and how many this call wrote (``written``). A row
    written again names, under ``replaces`` in its result, the latest row of the same design: the one
    whose numbers a correction outdated (None for a first row)."""
    def identity(design_row: dict, result: dict) -> str:
        return sha256_json([design_row, result["model"]["metric_ids"], result["ablation"]["metric_ids"]])

    recorded, latest = {}, {}
    for row in db.query("SELECT id, design_json, result_json FROM analysis WHERE project_id = ? "
                        "AND experiment_id = ? AND test = ? AND protocol_sha256 = ? ORDER BY created_at, id",
                        (project_id, experiment_id, ABLATION_TEST, found.sha256)):
        design_row = json.loads(row["design_json"])
        recorded[identity(design_row, json.loads(row["result_json"]))] = row["id"]
        latest[sha256_json(design_row)] = row["id"]
    prov = Provenance(ACTOR, f"protocol:{found.sha256}", run_ref=run_ref)
    analyses, written = [], 0
    # A savepoint inside the transaction of `run`: nothing catches an error between the two, so a
    # refusal undoes the whole call, these rows with it.
    with db.tx():
        for design_row, result in _ablation_rows(found.body, built):
            key = identity(design_row, result)
            if key not in recorded:
                recorded[key] = store.insert(db, "analysis", {
                    "project_id": project_id, "experiment_id": experiment_id, "kind": "exploratory",
                    "test": ABLATION_TEST, "design_json": design_row,
                    "result_json": {**result, "replaces": latest.get(sha256_json(design_row))},
                    "protocol_sha256": found.sha256, "deviation": ABLATION_WHY}, prov)
                latest[sha256_json(design_row)] = recorded[key]
                written += 1
            analyses.append({"analysis_id": recorded[key], "cell": design_row["cell"], "model": design_row["model"],
                         "ablation": design_row["ablation"], "metric": design_row["metric"],
                         "model_value": result["model"]["value"], "ablation_value": result["ablation"]["value"],
                         "explains": result["explains"]})
    return {"analyses": analyses, "written": written}


def _read_from(body: dict, built: dict, cell: design.Cell) -> dict[str, list[str]]:
    """The metric rows of the study's reference that the judge reads for each claim of a cell: for
    the mechanism, those on the first metric (the gain over the reference); for the reproduction,
    those on each metric where the reference has a registered target in the cell (the check of
    the pipeline, ADR-052)."""
    references = [model["name"] for model in body["models"] if model["role"] == "reference"]
    first = built[body["metrics"][0]]
    read = {"reproduction": [], "mechanism": []}
    for name in references:
        entry = first.entry(cell.id, name)
        if entry is not None:
            read["mechanism"] += list(entry.metric_ids)
        for metric in body["metrics"]:
            entry = built[metric].entry(cell.id, name)
            if entry is not None and design.target_for(body, cell.id, name, metric) is not None:
                read["reproduction"] += list(entry.metric_ids)
    return read


def _recorded(db: Database, project_id: str, experiment_id: str) -> dict:
    """The claims of a study that stand, by cell, kind and model: the first written of each."""
    recorded = {}
    for row in db.query(
            "SELECT DISTINCT c.id, c.kind, c.cell_id, l.model_name, c.created_at FROM claim c JOIN v_claim_lineage l "
            "ON l.claim_id = c.id WHERE c.project_id = ? AND c.experiment_id = ? AND c.stale = 0 "
            "AND c.kind IS NOT NULL AND c.cell_id IS NOT NULL ORDER BY c.created_at, c.id", (project_id, experiment_id)):
        recorded.setdefault((row["cell_id"], row["kind"], row["model_name"]), row["id"])
    return recorded


def _left_out(db: Database, project_id: str, experiment_id: str, recorded: dict) -> dict:
    """The stale claims of a study that no standing claim replaces, by cell, kind and model: the last written."""
    stale = {}
    for row in db.query(
            "SELECT DISTINCT c.id, c.kind, c.cell_id, l.model_name, c.created_at FROM claim c JOIN v_claim_lineage l "
            "ON l.claim_id = c.id WHERE c.project_id = ? AND c.experiment_id = ? AND c.stale <> 0 "
            "AND c.kind IS NOT NULL AND c.cell_id IS NOT NULL ORDER BY c.created_at, c.id", (project_id, experiment_id)):
        key = (row["cell_id"], row["kind"], row["model_name"])
        if key not in recorded:
            stale[key] = row["id"]
    return stale


def _told(db: Database, project_id: str, claim: dict) -> dict:
    """A claim as it is told: its text, the judge's assessment and the arguments against it."""
    row = db.one("SELECT text, assessment FROM claim WHERE id = ?", (claim["claim_id"],))
    return {**claim, "text": row["text"], "assessment": row["assessment"],
            "counterarguments": conclusions.arguments_of(db, project_id, claim["claim_id"])}


def run(db: Database, home: str | Path, directory: str | Path, *, run_ref: str | None = None) -> dict:
    """Conclude the study in ``directory``. A second call writes no row, writes the same table files
    again, and says the same.

    Refused when the grid was made under two versions of its protocol, and when the data of a
    dataset cannot be read again for the leak checks: a real dataset must still be in the bronze
    layer (`auditpapers data fetch`), on a later call too. Refused by `hypotheses` when the grid
    is not finished or a test is not one this code has, and when a results table or an error
    analysis cannot be made. A refused call leaves nothing behind: no row and no file.

    Returns, by key:

    - ``study``: the id of the study; ``signed``: whether its protocol is signed;
    - ``tests``: the tests of the hypotheses, one per hypothesis and cell (`hypotheses.run`), and
      ``tests_written``: how many rows of them this call wrote;
    - ``tables``: by metric, the file of its results table, the table's hash, aggregate and scale;
    - ``claims``: the claims that stand, two per cell where the studied model has a number, each
      with its kind, cell, model, text, the judge's assessment and the arguments against it;
      ``claims_written``: how many of them this call wrote; ``unclaimed``: each cell and studied
      model with no number in the table, so no claim;
    - ``errors``: the error analyses (`erroranalysis.run`);
    - ``ablations``: the comparisons of each studied model with its ablations (``analyses``) and
      how many rows this call wrote (``written``);
    - ``leaks``: what the leak checks of the grid found now (`hypotheses.leaks`);
    - ``sources``: for every cell and model, how many runs each executor made (ADR-057).
    """
    home = Path(home)
    run_ref = run_ref or new_id("pip")
    found = protocol_mod.load(directory, hypotheses.CONTRACT)
    # One transaction for the rows of the call: whatever refuses it, after the tests were recorded too,
    # undoes them. The files are written by `_concluded` after its last check that can refuse.
    with db.tx():
        return _concluded(db, home, directory, found, run_ref)


def _concluded(db: Database, home: Path, directory: str | Path, found: protocol_mod.Protocol, run_ref: str) -> dict:
    """The body of `run`, inside its transaction, in the steps of the module's docstring.

    It refuses a grid made under another version of the protocol; tests the hypotheses (which also
    makes the leak checks); builds the results tables from the rows of the final runs; records the
    error analyses; writes the files of the tables, after the last check that can refuse; records the
    ablation comparisons; writes the two claims of every cell where the studied model has a number,
    each with the metric rows it depends on; reads what the leak checks found in what each claim is
    read from; and has the judge assess the claims again when a claim was written, one is not judged
    yet, or one has not heard a finding of the leak checks. Returns the answer `run` describes.
    """
    earlier, planned = other_versions(db, found)
    if earlier:
        raise ConcludeError(
            f"{len(earlier)} of the {planned} final runs were made under another version of its protocol than "
            f"the one signed now ({', '.join(earlier)}): the tables and the claims would read only the runs of "
            "this version and the tests all of them, so nothing is concluded. A grid made under two versions "
            "is not concluded here yet")
    # `hypotheses` reads the data of the leak checks and makes them before it writes its first row: a
    # dataset gone from the bronze layer refuses the call as it stands. What they found is read from it.
    try:
        tested = hypotheses.run(db, home, directory, run_ref=run_ref)
    except hypotheses.HypothesisError as error:
        raise ConcludeError(str(error)) from error
    body = found.body
    project_id, experiment_id = _experiment(db, body, found.sha256)
    final = [item for item in grid.state(db, body).runs if item.kind == "final"]
    rows = _rows(db, project_id, experiment_id, final)
    built, sources = _built(found, rows), _sources(body, rows)
    table = built[body["metrics"][0]]
    try:
        errors = erroranalysis.run(db, home, directory, run_ref=run_ref)
    except erroranalysis.ErrorAnalysisError as error:
        raise ConcludeError(str(error)) from error
    tables = _tables(home, found, built, sources)      # after the last check that can refuse the call
    ablations = _ablations(db, found, built, project_id, experiment_id, run_ref)
    leaks = tested["leaks"]

    recorded = _recorded(db, project_id, experiment_id)

    prov = Provenance(ACTOR, f"protocol:{found.sha256}", run_ref=run_ref)
    claims, unclaimed, written = [], [], 0
    # A savepoint inside the transaction of `run`: nothing catches an error between the two, so a
    # refusal undoes the whole call, these rows with it.
    with db.tx():
        for cell in design.cells(body):
            read = _read_from(body, built, cell)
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
                        claim_id = store.insert(db, "claim", {
                            "project_id": project_id, "experiment_id": experiment_id, "kind": kind,
                            "cell_id": cell.id, "text": texts[kind]}, prov)
                        for metric_id in texts["evidence"]:
                            store.insert(db, "claim_evidence", {"project_id": project_id, "claim_id": claim_id,
                                                                "metric_id": metric_id, "relation": "supports"}, prov)
                        # Every row the judge reads for this claim: a correction of one marks it stale.
                        against = texts["against"] if kind == "mechanism" else []
                        for metric_id in dict.fromkeys([*texts["evidence"], *against, *read[kind]]):
                            store.insert(db, "dependency", {
                                "project_id": project_id, "dependent_type": "claim", "dependent_id": claim_id,
                                "depends_on_type": "metric", "depends_on_id": metric_id}, prov)
                        written += 1
                    claims.append({"claim_id": claim_id, "kind": kind, "cell": cell.id, "model": model["name"]})

    heard = {claim["claim_id"]: _heard(db, project_id, claim, leaks) for claim in claims}
    heard = {claim_id: texts for claim_id, texts in heard.items() if texts}
    ids = [claim["claim_id"] for claim in claims]
    # Only question marks are put into this query, one per claim id: bandit's B608 is a false positive.
    unjudged = bool(ids) and db.one(
        f"SELECT COUNT(*) AS n FROM claim WHERE assessment = ? AND id IN ({','.join('?' * len(ids))})",  # nosec B608
        (UNJUDGED, *ids))["n"] > 0
    # A finding of the leak checks that a judged claim has not heard has it judged again.
    unheard = any(text not in conclusions.arguments_of(db, project_id, claim_id)
                  for claim_id, texts in heard.items() for text in texts)
    if written or unjudged or unheard:
        conclusions.challenge(db, project_id, experiment_id, run_ref, study={
            "roles": {model["name"]: model["role"] for model in body["models"]},
            "ablation_of": {model["name"]: model["ablation_of"] for model in body["models"]
                            if model["role"] == "ablation" and model.get("ablation_of")},
            "aggregate": body["analysis"]["aggregate"], "leaks": heard})
    return {"study": body["id"], "signed": found.signed, "tests": tested["tests"], "tests_written": tested["written"],
            "tables": tables, "claims": [_told(db, project_id, claim) for claim in claims],
            "claims_written": written, "unclaimed": unclaimed, "errors": errors, "ablations": ablations,
            "leaks": leaks, "sources": sources}


def submit(db: Database, home: str | Path, directory: str | Path, *, run_ref: str | None = None) -> dict:
    """Send the conclusions of a concluded study to gate 4. Sending twice gives the same request.

    Refused when the study was not concluded under the protocol as it is now, or when a claim
    has no assessment. The request is made of what `run` recorded: nothing is judged here.

    Only the claims that stand are sent. A claim that went stale after the conclusion (a corrected
    metric) and that `run` has not written again is not among them: ``stale`` names each one by
    cell, kind and model, so that the caller can say what the request leaves out. Empty when
    every claim of the study that was written stands or was replaced. When no claim stands and
    some went stale, nothing is sent: the refusal names the stale claims and asks for the study
    to be concluded again.
    """
    found = protocol_mod.load(directory, hypotheses.CONTRACT)
    body = found.body
    project = db.one("SELECT id FROM project WHERE name = ?", (store.project_name(body),))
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
    left_out = _left_out(db, project_id, experiment_id, recorded)
    stale = [{"claim_id": left_out[(cell.id, kind, model["name"])], "kind": kind, "cell": cell.id,
              "model": model["name"]}
             for cell in design.cells(body) for model in body["models"] if model["role"] == "studied"
             for kind in KINDS if (cell.id, kind, model["name"]) in left_out]
    if not claims and stale:
        raise ConcludeError(f"{body['id']} has no standing claim to send: {len(stale)} claim(s) went stale since "
                            f"they were concluded ({', '.join(left['claim_id'] for left in stale)}); run "
                            "`auditpapers study conclude` again")
    if not claims:
        raise ConcludeError(f"{body['id']} has no claim to send: the studied model completed no run")
    unjudged = [claim["claim_id"] for claim in claims if claim["assessment"] == UNJUDGED]
    if unjudged:
        raise ConcludeError("claim(s) not assessed by the judge, so not sent: " + ", ".join(unjudged))
    # Sending again gives the request already made (`approvals.request`): it is new only when its id
    # was not among the gate 4 requests of this experiment before the call.
    known = {row["id"] for row in db.query("SELECT id FROM approval WHERE project_id = ? AND gate = 4 "
                                           "AND subject_id = ?", (project_id, experiment_id))}
    approval_id = conclusions.request_gate(
        db, project_id, experiment_id,
        sorted(({"claim_id": c["claim_id"], "text": c["text"], "assessment": c["assessment"],
                 "counterarguments": c["counterarguments"]} for c in claims), key=lambda c: c["claim_id"]),
        found.sha256, run_ref or new_id("pip"), source=f"protocol:{found.sha256}")
    return {"study": body["id"], "approval_id": approval_id, "new": approval_id not in known,
            "state": db.one("SELECT state FROM approval WHERE id = ?", (approval_id,))["state"], "claims": claims,
            "stale": stale}
