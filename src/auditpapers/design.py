"""The design of a study with several cells, checked before anything runs.

A study protocol (contract `study_protocol`) says, before the first run: the hypotheses
and who had them, what would count against each, the models with where their code comes
from and how many runs may be spent tuning each, the ablations, the grid of cells, how
the numbers are aggregated and compared, and when the study stops. It is loaded and
signed like any protocol (`protocol.load(directory, "study_protocol")`).

`problems` finds what the schema cannot say, among it what this code would only find late:
a metric name it does not compute, a scale (`metric_scale`) it does not compute on, a
dataset, look-back or horizon a hypothesis names and the grid lacks, and a value it names
whose every cell a rule of `task.exclude` removes (its test would be narrowed in silence).
`preflight` adds to it everything else that can be known before any run and on any machine
(the tests this code makes, the models it runs or packages, the files of the study's
folder); `file_problems` is that addition for a study in its folder. `study check` and
`study sign` call `preflight` with the folder, `study draft` without it, and `study run`
applies all of it but the tests, which `study conclude` refuses.

`cells` and `runs` unfold the grid: every planned run has a key that depends only on what
the run is (study, dataset, look-back, horizon, the model's own entry, seed), so the same
run is never sent twice and a change to a hypothesis' wording does not make a finished run
look new (an edit to the model's entry, free texts included, does plan its runs anew). `tuning` lists the runs spent choosing hyperparameters before any of them is
made: the points of a model's space (`points`) in the order written, the last name varying
fastest, cut at the budget, with no draw; `tuning_unit` names what a model's budget is counted per.
`budget` counts the runs the design commits to, tuning included.

Nothing here runs a model or writes to the database.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice, product
from pathlib import Path, PurePosixPath

from . import metrics
from .hashing import sha256_file, sha256_json
from .security.static_checks import check_code

TRAINED = ("studied", "baseline", "ablation")
# The scale every metric is computed on (`metrics.SCALE`): the series scaled with the statistics of its
# training rows. No code turns predictions back to the original scale, so `original` is refused rather
# than written as the label of standardized numbers.
SCALE = metrics.SCALE
# The start of the plan key of a tuning run (`tuning`); `results.is_tuning` reads it.
TUNING_PREFIX = "tune-"
# The kinds of origin.kind (the schema's enum) that this code treats apart from the others.
AGENT = "agent"                 # a model whose file an agent wrote (ADR-058)
THIRD_PARTY = "third_party"     # code of others, pinned by a manifest of its commit


def id_of_cell(dataset, lookback, horizon) -> str:
    """The id of a cell: the text that ties a claim, a run and a registered target to one cell."""
    return f"{dataset}-{lookback}-{horizon}"


@dataclass(frozen=True)
class Cell:
    dataset: str
    lookback: int
    horizon: int

    @property
    def id(self) -> str:
        return id_of_cell(self.dataset, self.lookback, self.horizon)


@dataclass(frozen=True)
class Run:
    key: str
    cell: Cell
    model: str
    seed: int | None      # None: the model is deterministic, one run stands for all seeds
    executor: str


@dataclass(frozen=True)
class TuningRun:
    key: str
    unit: str             # what the budget is counted per: a cell's id, a dataset's name or the study's id
    cell: Cell            # where it is trained
    model: str
    index: int            # 1 is the first point written
    point: dict
    seed: int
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
    """The same for the same run, whatever else changes in the protocol.

    The key holds the model's whole entry, its free texts included: any edit to the entry (a reworded
    reason, a changed tuning budget) plans its final runs anew. A tuning key leaves the entry's `tuning`
    block out, so a changed budget keeps the points already run."""
    return "run-" + sha256_json({"study": study, "dataset": cell.dataset, "lookback": cell.lookback,
                                 "horizon": cell.horizon, "model": model, "seed": seed})[:24]


def runs(body: dict) -> list[Run]:
    """The final runs the design plans: cell by model by seed; `tuning` lists the tuning runs."""
    found = []
    for cell in cells(body):
        for model in body["models"]:
            seeds = [None] if _deterministic(model) else body["seeds"]
            found += [Run(run_key(body["id"], cell, model, seed), cell, model["name"], seed,
                          model.get("executor", "local")) for seed in seeds]
    return found


def tuning_runs(body: dict, model: dict) -> int:
    """Training runs the design allows for choosing this model's hyperparameters: its budget for each
    unit it is counted per (`_tuning_units`), so the count is that of the runs `tuning` lists."""
    budget = model["tuning"]["budget_runs"]
    if budget == 0:
        return 0
    return budget * len(_tuning_units(body, model["tuning"].get("per", "cell")))


def _space_problems(model: dict) -> list[str]:
    """Why the points of a model's space cannot be listed before any run, the first reason being that it
    has no space. `problems` asks it of a model with a budget, `tuning` refuses what it says."""
    if not model["tuning"].get("space"):
        return [f"models.{model['name']}: a tuning budget needs the space it searches"]
    found, size = [], 1
    for name, values in model["tuning"]["space"].items():
        if not isinstance(values, list) or not values:
            found.append(f"models.{model['name']}: tuning.space.{name} must list its values, "
                         "so that every tuning run is known before any is made")
            continue
        size *= len(values)
        reported = []
        for value in values:
            if values.count(value) > 1 and value not in reported:
                reported.append(value)
                found.append(f"models.{model['name']}: tuning.space.{name} lists {value} twice")
    allowed = model["tuning"]["budget_runs"]
    if not found and allowed > size:
        found.append(f"models.{model['name']}: the budget is {allowed} run(s) and the space has {size} "
                     "point(s): lower the budget or write more points")
    return found


def _tuning_units(body: dict, per: str) -> list[tuple[str, Cell]]:
    """What a tuning budget is counted per, and the cell each is trained on: the first written of it."""
    grid = cells(body)
    if per == "cell":
        return [(cell.id, cell) for cell in grid]
    if per == "dataset":
        first = {}
        for cell in grid:
            first.setdefault(cell.dataset, cell)
        return list(first.items())
    return [(body["id"], grid[0])] if grid else []


def tuning_unit(body: dict, model: dict, cell: Cell) -> str:
    """What the tuning budget of a model is counted per, for one cell: the unit `tuning` names."""
    return {"cell": cell.id, "dataset": cell.dataset, "study": body["id"]}[model["tuning"].get("per", "cell")]


def points(model: dict) -> list[dict]:
    """The points of a model's space its tuning runs are made at, in the order made: the space
    unfolded in the order written, the last name varying fastest, cut at the budget. None when
    the model has no budget or no space, or when its space cannot be listed (`_space_problems`)."""
    space = model["tuning"].get("space") or {}
    if not space or _space_problems(model):
        return []
    return [dict(zip(space, values, strict=True))
            for values in islice(product(*space.values()), model["tuning"]["budget_runs"])]


def tuning(body: dict) -> list[TuningRun]:
    """Every tuning run the design allows, in the order it is made. Nothing is drawn.

    A model's points are those of `points`. Each is trained with the first seed written.
    """
    found = []
    for model in body["models"]:
        if not model["tuning"]["budget_runs"]:
            continue
        wrong = _space_problems(model)
        if wrong:
            raise ValueError("; ".join(wrong))
        kept = points(model)
        identity = {name: value for name, value in model.items() if name != "tuning"}
        for unit, cell in _tuning_units(body, model["tuning"].get("per", "cell")):
            for index, point in enumerate(kept, start=1):
                key = TUNING_PREFIX + sha256_json({
                    "study": body["id"], "unit": unit, "dataset": cell.dataset, "lookback": cell.lookback,
                    "horizon": cell.horizon, "model": identity, "point": point, "seed": body["seeds"][0]})[:24]
                found.append(TuningRun(key, unit, cell, model["name"], index, dict(point), body["seeds"][0],
                                       model.get("executor", "local")))
    return found


def budget(body: dict) -> dict:
    """How many runs the design commits to, per model and in all."""
    planned = runs(body)
    per_model = {model["name"]: {"final": sum(1 for run in planned if run.model == model["name"]),
                                 "tuning": tuning_runs(body, model)} for model in body["models"]}
    total = sum(row["final"] + row["tuning"] for row in per_model.values())
    return {"cells": len(cells(body)), "models": per_model, "runs": total,
            "max_runs": body["stopping_rule"]["max_runs"]}


def target_for(body: dict, cell_id: str, model: str, metric: str) -> dict | None:
    """The published value registered for one model and metric in one cell, if the study has one."""
    for target in body.get("targets") or []:
        if (Cell(**target["cell"]).id, target["model"], target["metric"]) == (cell_id, model, metric):
            return target
    return None


def hypothesis_cells(body: dict, hypothesis: dict) -> list[Cell]:
    """The cells of the grid a hypothesis speaks of."""
    chosen = hypothesis.get("cells") or {}
    return [cell for cell in cells(body)
            if cell.dataset in chosen.get("datasets", [cell.dataset])
            and cell.lookback in chosen.get("lookbacks", [cell.lookback])
            and cell.horizon in chosen.get("horizons", [cell.horizon])]


_WORDS = {"datasets": "dataset", "lookbacks": "look-back", "horizons": "horizon"}


def _named_cells_problems(body: dict, hypothesis: dict) -> list[str]:
    """What the cells of a hypothesis name and the grid does not hold, so that its test is never narrowed
    in silence: a dataset, look-back or horizon the grid lacks, and a value (or a combination of the
    values it names, one of each kind it names) whose every cell a rule of `task.exclude` removes. What
    it does not name is whatever the grid is, as for a hypothesis that names no cell: an exclusion that
    leaves a cell of each thing it names narrows nothing it said."""
    chosen = hypothesis.get("cells") or {}
    if not chosen:          # it speaks of the grid, whatever the grid is
        return []
    has = {"datasets": [entry["name"] for entry in body["datasets"]], "lookbacks": body["task"]["lookbacks"],
           "horizons": body["task"]["horizons"]}
    said = [f"hypotheses.{hypothesis['id']}: names the {_WORDS[key]} {value!r}, which the grid does not have"
            for key in _WORDS for value in chosen.get(key, []) if value not in has[key]]
    kinds = [key for key in _WORDS if key in chosen]
    rules = body["task"].get("exclude") or []
    every = [Cell(d, lb, h) for d, lb, h in product(has["datasets"], has["lookbacks"], has["horizons"])]
    left = set(cells(body))

    def of(cell: Cell) -> tuple:
        return tuple({"datasets": cell.dataset, "lookbacks": cell.lookback, "horizons": cell.horizon}[key]
                     for key in kinds)

    for values in product(*([value for value in chosen[key] if value in has[key]] for key in kinds)):
        named = [cell for cell in every if of(cell) == values]
        if not named or any(cell in left for cell in named):
            continue
        removed = sorted({next(index for index, rule in enumerate(rules) if _excluded(cell, rule))
                          for cell in named})
        what = " with ".join(f"the {_WORDS[key]} {value!r}" for key, value in zip(kinds, values, strict=True))
        said.append(f"hypotheses.{hypothesis['id']}: names {what}, and "
                    f"{' and '.join(f'task.exclude[{index}]' for index in removed)} "
                    f"{'removes' if len(removed) == 1 else 'remove'} every cell of the grid "
                    f"with {'it' if len(kinds) == 1 else 'them'}")
    return said


def twice(names: list[str]) -> list[str]:
    """The names written more than once, sorted, each once."""
    return sorted({name for name in names if names.count(name) > 1})


def by_agent(model: dict) -> bool:
    """Whether the code of a model is a file written by an agent (ADR-058)."""
    return model["origin"]["kind"] == AGENT


def agent_models(body: dict) -> list[str]:
    """The models of the study whose code is a file written by an agent."""
    return [model["name"] for model in body["models"] if by_agent(model)]


def inside(path: str) -> bool:
    """Whether a path a study names lies inside the folder it names it from: relative, with no `..`,
    no backslash and no colon (a drive), so it reads the same on every system."""
    parts = PurePosixPath(path).parts
    return bool(parts) and not PurePosixPath(path).is_absolute() and ".." not in parts and "\\" not in path \
        and ":" not in path


def _python_file_inside(path: str) -> bool:
    return inside(path) and path.endswith(".py")


def _agent_problems(model: dict) -> list[str]:
    """What the design of one model has wrong about a file written by an agent (ADR-058)."""
    name, origin = model["name"], model["origin"]
    if not by_agent(model):
        return [f"models.{name}: an origin names a file or a hash only when it was written by an agent"] \
            if any(key in origin for key in ("file", "sha256", "written_by", "approval")) else []
    said = [f"models.{name}: a model written by an agent names its {key}" for key in ("file", "sha256")
            if not origin.get(key)]
    if origin.get("file") and not _python_file_inside(origin["file"]):
        said.append(f"models.{name}: the file of a model written by an agent is a .py file inside the study's "
                    "folder, named by a relative path")
    if model["tuning"]["budget_runs"] or model["tuning"].get("space"):
        said.append(f"models.{name}: a model written by an agent has no tuning: its configuration is what its "
                    "code holds")
    if model.get("configuration"):
        said.append(f"models.{name}: a model written by an agent takes no configuration: the harness gives it "
                    "the look-back, the horizon, the channels and the seed")
    if model.get("executor", "local") != "local":
        said.append(f"models.{name}: a model written by an agent runs on the local executor")
    if model["role"] == "reference":
        said.append(f"models.{name}: the reference needs no training and is not written by an agent")
    return said


def agent_file_problems(body: dict, directory: str | Path) -> list[str]:
    """What is wrong with the files of the agent-written models: one missing, not the one pinned, or
    one the static check of generated code finds something in (an import or a call a model has no
    reason to make: the network, a process, the environment), as the agents' flow checks code
    before its gate 2. The file is read as text and never run here."""
    said = []
    for model in body["models"]:
        origin = model["origin"]
        if not by_agent(model) or not origin.get("file") or not origin.get("sha256") \
                or not _python_file_inside(origin["file"]):
            continue
        path = Path(directory) / origin["file"]
        if not path.is_file():
            said.append(f"models.{model['name']}: {origin['file']} is not in the study's folder")
        elif sha256_file(path) != origin["sha256"]:
            said.append(f"models.{model['name']}: {origin['file']} is not the file the protocol pins "
                        f"(pinned {origin['sha256'][:12]}..., found {sha256_file(path)[:12]}...)")
        else:
            said += [f"models.{model['name']}: {origin['file']}, line {found.line}: {found.message} "
                     "(the static check of code written by an agent)"
                     for found in check_code(path.read_text(encoding="utf-8", errors="replace"))]
    return said


def file_problems(body: dict, directory: str | Path) -> list[str]:
    """What `preflight` adds to `problems` for a study in its folder ``directory``: the files of the
    agent-written models (`agent_file_problems`), the tests this code can make (`hypotheses.problems`),
    and the models this code runs or packages with the manifests of the folder
    (`gridrun.static_problems`). Its name is older than what it holds.
    """
    from . import gridrun, hypotheses  # both import this module
    return [*agent_file_problems(body, directory), *hypotheses.problems(body),
            *gridrun.static_problems(body, directory)]


def scale_problems(scale: str) -> list[str]:
    """Why the metrics cannot be asked on this scale: every one is computed on the series scaled with the
    statistics of its training rows (`SCALE`)."""
    if scale == SCALE:
        return []
    said = (f"metric_scale: '{scale}' is not computed by this code: every metric is computed on the series "
            f"scaled with the training rows' statistics, so it would only relabel those numbers; write '{SCALE}'")
    return [said]


def _model_problems(body: dict, model: dict, models: dict[str, dict]) -> list[str]:
    """What the design of one model has wrong: its origin, its place as an ablation, its seeds and its
    tuning. ``models``: every model of the study by name, for the model an ablation is taken from."""
    name, tuning = model["name"], model["tuning"]
    found = []
    if model["origin"]["kind"] == THIRD_PARTY and not model["origin"].get("manifest"):
        found.append(f"models.{name}: third-party code needs the manifest that pins its commit")
    found += _agent_problems(model)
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
    if tuning["budget_runs"] and tuning.get("selection") != "validation":
        found.append(f"models.{name}: say that hyperparameters are selected on validation")
    if not tuning["budget_runs"] and tuning.get("space"):
        found.append(f"models.{name}: a search space with no run to search it")
    if tuning["budget_runs"]:
        found += _space_problems(model)
    return found


def _hypothesis_problems(body: dict, hypothesis: dict, models: dict[str, dict], grid: list[Cell]) -> list[str]:
    """What one hypothesis has wrong: the models it compares, its metric, its cells and its seeds.
    ``grid``: the cells of the study; when it has none, that is said once, not for every hypothesis."""
    name, test = hypothesis["id"], hypothesis["test"]
    found = [f"hypotheses.{name}: compares '{model}', which is not a model of the study"
             for model in test["comparison"] if model not in models]
    if test["comparison"][0] == test["comparison"][1]:
        found.append(f"hypotheses.{name}: compares a model with itself")
    if test["metric"] not in body["metrics"]:
        found.append(f"hypotheses.{name}: tests '{test['metric']}', which is not a metric of the study")
    found += _named_cells_problems(body, hypothesis)
    if grid and not hypothesis_cells(body, hypothesis):
        found.append(f"hypotheses.{name}: speaks of no cell of the grid")
    if test["unit_of_analysis"] == "seed" and len(body["seeds"]) < 5:
        found.append(f"hypotheses.{name}: a test across seeds with fewer than five seeds says little")
    return found


def problems(body: dict) -> list[str]:
    """What the schema cannot say. An empty list means the design can be signed."""
    found = []
    models = {model["name"]: model for model in body["models"]}
    found += [f"hypotheses: id '{name}' is used twice" for name in twice([h["id"] for h in body["hypotheses"]])]
    found += [f"models: name '{name}' is used twice" for name in twice([m["name"] for m in body["models"]])]
    found += [f"datasets: name '{name}' is used twice" for name in twice([d["name"] for d in body["datasets"]])]
    grid = cells(body)
    if not grid:
        found.append("task: every cell of the grid is excluded")
    for index, rule in enumerate(body["task"].get("exclude") or []):
        if not any(key in rule for key in ("dataset", "lookback", "horizon")):
            found.append(f"task.exclude[{index}]: names no dataset, look-back or horizon")
    if not any(model["role"] == "studied" for model in body["models"]):
        found.append("models: none has the role 'studied'")
    seen = set()
    for index, target in enumerate(body.get("targets") or []):
        cell = Cell(**target["cell"])
        if cell not in grid:
            found.append(f"targets[{index}]: the cell {cell.id} is not in the grid")
        if target["model"] not in models:
            found.append(f"targets[{index}]: the model '{target['model']}' is not in the study")
        if target["metric"] not in body["metrics"]:
            found.append(f"targets[{index}]: the metric '{target['metric']}' is not one of the study's")
        key = (cell, target["model"], target["metric"])
        if key in seen:
            found.append(f"targets[{index}]: a second target for {target['model']}, {target['metric']} on {cell.id}")
        seen.add(key)
    if not any(model["role"] in ("baseline", "reference") for model in body["models"]):
        found.append("models: the studied model is compared with nothing")
    # A name is first used after training: one this code does not compute would fail every run, late.
    found += [f"metrics: '{name}' is not a metric this code computes ({', '.join(sorted(metrics.METRICS))})"
              for name in body["metrics"] if name not in metrics.METRICS]
    found += scale_problems(body["metric_scale"])

    for model in body["models"]:
        found += _model_problems(body, model, models)

    # The same chance for every trained model, or the reason why not, written before the runs.
    spent = {model["name"]: tuning_runs(body, model) for model in body["models"] if model["role"] in TRAINED}
    if len(set(spent.values())) > 1:
        most = max(spent.values())
        for name, runs_allowed in sorted(spent.items()):
            if runs_allowed < most and not models[name]["tuning"].get("reason"):
                found.append(f"models.{name}: {runs_allowed} tuning run(s) where another model has {most}: "
                             "give every model the same budget or state the reason (tuning.reason)")

    for hypothesis in body["hypotheses"]:
        found += _hypothesis_problems(body, hypothesis, models, grid)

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


def preflight(body: dict, directory: str | Path | None = None) -> list[str]:
    """Every problem of a study that can be known before any run and on any machine, so that what a
    later step would refuse is said before the protocol is signed.

    The design (`problems`); the tests this code can make (`hypotheses.problems`, which `study
    conclude` applies); the models this code runs or packages and what each takes
    (`gridrun.static_problems`). With the folder of the study (``directory``) its files too: the
    file of a model written by an agent (there, the one pinned, and clean under the static check
    of generated code), the pinned manifests and the dataset manifests, each range of whose split
    must hold a complete window where a run needs one. What depends on the machine (a dataset in
    the bronze layer, real data under a signature) is the runner's to say. An empty list: nothing
    known now stops the study.

    Who applies it: `study check` and `study sign` (with the folder), `studydraft.assemble` and
    `studydraft.write` (without it); `study run` applies all of it but the tests, which
    `hypotheses` refuses at `study conclude`.
    """
    if directory is not None:
        return [*problems(body), *file_problems(body, directory)]
    from . import gridrun, hypotheses  # both import this module
    return [*problems(body), *hypotheses.problems(body), *gridrun.static_problems(body)]
