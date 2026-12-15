"""The draft of a study protocol, put together from the owner's request and a planner's proposal (ADR-059).

    draft, problems = assemble(request, proposal)

The request is the owner's: the question, the hypotheses, the datasets and the models that may
be used. The proposal is a model's: the grid, the role and budget of each model, the seeds, the
metrics, how each hypothesis is tested, the analysis and the stopping rule. This module is the
code between them, and calls no model:

- the owner's parts are copied as written. A proposal has no field for a question or a
  hypothesis (its contract refuses one), so nothing a model answers can reword them;
- a proposal may use only the datasets, the models and the executors the request allows, and
  must give each hypothesis exactly one test, of a kind this code can run;
- what is put together is a study protocol marked as a draft, checked by the study contract and
  by the checks of the design. It is never signed here.

`assemble` returns the draft and what is wrong with it. An empty list: the draft is ready for the
owner to read, edit and sign. With problems, the draft is returned for the report only; with a
request or a proposal outside its contract, there is no draft at all.
"""

from __future__ import annotations

import copy

from . import design, hypotheses
from .contracts import errors_for

REQUEST, PROPOSAL, PROTOCOL = "study_request", "study_proposal", "study_protocol"
# The choices of a proposal that come with a reason.
REASONS = ("grid", "models", "seeds", "metrics", "tests", "analysis", "stopping_rule")
_COPIED = ("paper", "normalization", "evaluation_mode", "deviations_from_paper", "notes")
_OF_THE_HYPOTHESIS = ("id", "statement", "source", "prediction", "refuted_if")


def _twice(names: list[str]) -> list[str]:
    return sorted({name for name in names if names.count(name) > 1})


def _fit(request: dict, proposal: dict) -> list[str]:
    """What a proposal asks that the request does not allow, or leaves out."""
    said = []
    allowed = {model["name"]: model for model in request["models"]}
    datasets = {entry["name"] for entry in request["datasets"]}
    said += [f"datasets: '{name}' is not a dataset the request allows" for name in proposal["datasets"]
             if name not in datasets]
    said += [f"models: '{name}' is in the proposal twice" for name in _twice([m["name"] for m in proposal["models"]])]
    for model in proposal["models"]:
        name = model["name"]
        if name not in allowed:
            said.append(f"models: '{name}' is not a model the request allows")
            continue
        executors = allowed[name].get("executors") or ["local"]
        if model.get("executor", "local") not in executors:
            said.append(f"models.{name}: the request allows the executor(s) {', '.join(executors)}, "
                        f"not {model.get('executor', 'local')}")
    asked = [hypothesis["id"] for hypothesis in request["hypotheses"]]
    tested = [test["hypothesis"] for test in proposal["tests"]]
    for name in asked:
        if tested.count(name) != 1:
            said.append(f"tests: the hypothesis {name} has " + ("no test" if name not in tested
                                                                 else f"{tested.count(name)} tests"))
    said += [f"tests: {name} is not a hypothesis of the request" for name in dict.fromkeys(tested)
             if name not in asked]
    return said


def assemble(request: dict, proposal: dict) -> tuple[dict | None, list[str]]:
    """The draft of the study, and what is wrong with it. Nothing is written and nothing is signed."""
    wrong = [f"request: {error}" for error in errors_for(REQUEST, request)]
    wrong += [f"proposal: {error}" for error in errors_for(PROPOSAL, proposal)]
    if wrong:
        return None, wrong
    said = _fit(request, proposal)
    tests = {test["hypothesis"]: test for test in proposal["tests"]}
    drafted = []
    for mine in request["hypotheses"]:
        test = tests.get(mine["id"])
        if test is None:
            continue
        entry = {key: copy.deepcopy(mine[key]) for key in _OF_THE_HYPOTHESIS}
        if "cells" in mine:
            entry["cells"] = copy.deepcopy(mine["cells"])
        entry["test"] = {"comparison": list(mine["comparison"]), "metric": mine["metric"],
                         "statistic": test["statistic"], "alpha": test["alpha"],
                         "unit_of_analysis": test["unit_of_analysis"]}
        if "direction" in mine:
            entry["test"]["direction"] = mine["direction"]
        drafted.append(entry)
    allowed = {model["name"]: model for model in request["models"]}
    models = []
    for model in proposal["models"]:
        if model["name"] not in allowed:
            continue
        entry = {key: copy.deepcopy(value) for key, value in allowed[model["name"]].items() if key != "executors"}
        entry |= {"role": model["role"], "tuning": copy.deepcopy(model["tuning"])}
        if "executor" in model:
            entry["executor"] = model["executor"]
        models.append(entry)
    draft = {
        "id": request["id"], "version": request["version"], "status": "draft", "question": request["question"],
        "hypotheses": drafted,
        "datasets": [copy.deepcopy(entry) for entry in request["datasets"] if entry["name"] in proposal["datasets"]],
        "task": {"kind": request["task_kind"], **copy.deepcopy(proposal["task"])},
        "models": models, "seeds": list(proposal["seeds"]), "metrics": list(proposal["metrics"]),
        "metric_scale": request["metric_scale"], "analysis": copy.deepcopy(proposal["analysis"]),
        "stopping_rule": copy.deepcopy(proposal["stopping_rule"]),
        **{key: copy.deepcopy(request[key]) for key in _COPIED if key in request},
    }
    if said:
        return draft, said
    said = [f"protocol: {error}" for error in errors_for(PROTOCOL, draft)]
    if not said:
        said = [*design.problems(draft), *hypotheses.refused(draft)]
    return draft, said
