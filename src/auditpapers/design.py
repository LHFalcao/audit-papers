"""The design of a study with several cells, checked before anything runs.

A study protocol (contract `study_protocol`) says, before the first run: the hypotheses
and who had them, what would count against each, the models with where their code comes
from and how many runs may be spent tuning each, the ablations, the grid of cells, how
the numbers are aggregated and compared, and when the study stops. It is loaded and
signed like any protocol (`protocol.load(directory, "study_protocol")`).

`problems` finds what the schema cannot say. `cells` and `runs` unfold the grid: every
planned run has a key that depends only on what the run is (study, dataset, look-back,
horizon, the model's own entry, seed), so the same run is never sent twice and a change
to a hypothesis' wording does not make a finished run look new. `budget` counts the runs
the design commits to, tuning included.

Nothing here runs a model or writes to the database.
"""

from __future__ import annotations

from dataclasses import dataclass

from .hashing import sha256_json

TRAINED = ("studied", "baseline", "ablation")


@dataclass(frozen=True)
class Cell:
    dataset: str
    lookback: int
    horizon: int

    @property
    def id(self) -> str:
        return f"{self.dataset}-{self.lookback}-{self.horizon}"


@dataclass(frozen=True)
class Run:
    key: str
    cell: Cell
    model: str
    seed: int | None      # None: the model is deterministic, one run stands for all seeds
    executor: str


def _excluded(cell: Cell, rule: dict) -> bool:
    return all(rule.get(name) in (None, value) for name, value in
               (("dataset", cell.dataset), ("lookback", cell.lookback), ("horizon", cell.horizon)))


def cells(body: dict) -> list[Cell]:
    """Every cell of the grid, in the order written, without the excluded ones."""
    rules = body["task"].get("exclude") or []
    found = [Cell(dataset["name"], lookback, horizon) for dataset in body["datasets"]
             for lookback in body["task"]["lookbacks"] for horizon in body["task"]["horizons"]]
    return [cell for cell in found if not any(_excluded(cell, rule) for rule in rules)]


def _deterministic(model: dict) -> bool:
    return bool(model.get("deterministic", model["role"] == "reference"))


def run_key(study: str, cell: Cell, model: dict, seed: int | None) -> str:
    """The same for the same run, whatever else changes in the protocol."""
    return "run-" + sha256_json({"study": study, "dataset": cell.dataset, "lookback": cell.lookback,
                                 "horizon": cell.horizon, "model": model, "seed": seed})[:24]


def runs(body: dict) -> list[Run]:
    """The final runs the design plans: cell by model by seed. Tuning runs are counted, not listed."""
    found = []
    for cell in cells(body):
        for model in body["models"]:
            seeds = [None] if _deterministic(model) else body["seeds"]
            found += [Run(run_key(body["id"], cell, model, seed), cell, model["name"], seed,
                          model.get("executor", "local")) for seed in seeds]
    return found


def tuning_runs(body: dict, model: dict) -> int:
    """Training runs the design allows for choosing this model's hyperparameters."""
    budget = model["tuning"]["budget_runs"]
    if budget == 0:
        return 0
    units = {"cell": len(cells(body)), "dataset": len({cell.dataset for cell in cells(body)}),
             "study": 1}[model["tuning"].get("per", "cell")]
    return budget * units


def budget(body: dict) -> dict:
    """How many runs the design commits to, per model and in all."""
    planned = runs(body)
    per_model = {model["name"]: {"final": sum(1 for run in planned if run.model == model["name"]),
                                 "tuning": tuning_runs(body, model)} for model in body["models"]}
    total = sum(row["final"] + row["tuning"] for row in per_model.values())
    return {"cells": len(cells(body)), "models": per_model, "runs": total,
            "max_runs": body["stopping_rule"]["max_runs"]}


def hypothesis_cells(body: dict, hypothesis: dict) -> list[Cell]:
    """The cells of the grid a hypothesis speaks of."""
    chosen = hypothesis.get("cells") or {}
    return [cell for cell in cells(body)
            if cell.dataset in chosen.get("datasets", [cell.dataset])
            and cell.lookback in chosen.get("lookbacks", [cell.lookback])
            and cell.horizon in chosen.get("horizons", [cell.horizon])]


def _twice(names: list[str]) -> list[str]:
    return sorted({name for name in names if names.count(name) > 1})


def problems(body: dict) -> list[str]:
    """What the schema cannot say. An empty list means the design can be signed."""
    found = []
    models = {model["name"]: model for model in body["models"]}
    found += [f"hypotheses: id '{name}' is used twice" for name in _twice([h["id"] for h in body["hypotheses"]])]
    found += [f"models: name '{name}' is used twice" for name in _twice([m["name"] for m in body["models"]])]
    found += [f"datasets: name '{name}' is used twice" for name in _twice([d["name"] for d in body["datasets"]])]
    grid = cells(body)
    if not grid:
        found.append("task: every cell of the grid is excluded")
    for index, rule in enumerate(body["task"].get("exclude") or []):
        if not any(key in rule for key in ("dataset", "lookback", "horizon")):
            found.append(f"task.exclude[{index}]: names no dataset, look-back or horizon")
    if not any(model["role"] == "studied" for model in body["models"]):
        found.append("models: none has the role 'studied'")
    if not any(model["role"] in ("baseline", "reference") for model in body["models"]):
        found.append("models: the studied model is compared with nothing")

    for model in body["models"]:
        name, tuning = model["name"], model["tuning"]
        if model["origin"]["kind"] == "third_party" and not model["origin"].get("manifest"):
            found.append(f"models.{name}: third-party code needs the manifest that pins its commit")
        if model["role"] == "ablation":
            if model.get("ablation_of") not in models:
                found.append(f"models.{name}: an ablation names the model it is taken from (ablation_of)")
            elif models[model["ablation_of"]]["role"] == "ablation":
                found.append(f"models.{name}: an ablation is taken from a model, not from another ablation")
            if not model.get("removes"):
                found.append(f"models.{name}: an ablation says what it removes")
        elif "ablation_of" in model or "removes" in model:
            found.append(f"models.{name}: only an ablation has ablation_of and removes")
        if _deterministic(model) and tuning["budget_runs"]:
            found.append(f"models.{name}: a deterministic model has nothing to tune")
        if not _deterministic(model) and len(body["seeds"]) < 2:
            found.append(f"models.{name}: a trained model needs at least two seeds to show its spread")
        if tuning["budget_runs"] and not tuning.get("space"):
            found.append(f"models.{name}: a tuning budget needs the space it searches")
        if tuning["budget_runs"] and tuning.get("selection") != "validation":
            found.append(f"models.{name}: say that hyperparameters are selected on validation")
        if not tuning["budget_runs"] and tuning.get("space"):
            found.append(f"models.{name}: a search space with no run to search it")

    # The same chance for every trained model, or the reason why not, written before the runs.
    spent = {model["name"]: tuning_runs(body, model) for model in body["models"] if model["role"] in TRAINED}
    if len(set(spent.values())) > 1:
        most = max(spent.values())
        for name, runs_allowed in sorted(spent.items()):
            if runs_allowed < most and not models[name]["tuning"].get("reason"):
                found.append(f"models.{name}: {runs_allowed} tuning run(s) where another model has {most}: "
                             "give every model the same budget or state the reason (tuning.reason)")

    for hypothesis in body["hypotheses"]:
        name, test = hypothesis["id"], hypothesis["test"]
        for model in test["comparison"]:
            if model not in models:
                found.append(f"hypotheses.{name}: compares '{model}', which is not a model of the study")
        if test["comparison"][0] == test["comparison"][1]:
            found.append(f"hypotheses.{name}: compares a model with itself")
        if test["metric"] not in body["metrics"]:
            found.append(f"hypotheses.{name}: tests '{test['metric']}', which is not a metric of the study")
        if grid and not hypothesis_cells(body, hypothesis):
            found.append(f"hypotheses.{name}: speaks of no cell of the grid")
        if test["unit_of_analysis"] == "seed" and len(body["seeds"]) < 5:
            found.append(f"hypotheses.{name}: a test across seeds with fewer than five seeds says little")

    correction = body["analysis"]["multiple_comparisons"]
    tests = sum(len(hypothesis_cells(body, h)) if h["test"]["unit_of_analysis"] == "forecast_origin" else 1
                for h in body["hypotheses"])
    if tests > 1 and correction["correction"] == "none" and not correction.get("reason"):
        found.append(f"analysis: {tests} tests and no correction for multiple comparisons: "
                     "name one or state the reason")
    committed = budget(body)
    if committed["runs"] > committed["max_runs"]:
        found.append(f"stopping_rule: the design plans {committed['runs']} runs and stops at "
                     f"{committed['max_runs']}")
    return found
