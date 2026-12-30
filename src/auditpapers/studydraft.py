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
  by `studycheck.preflight` without the folder (the design, the metrics, the tests, the models and
  what each takes): what `study check` and `study sign` say of a protocol before they read its
  folder. It is never signed here.

`write` puts a draft with no problem in a new folder: the protocol, marked at its top as a draft
a model proposed, the request as it was and the model's reasons beside them, and the manifests
the draft names that sit in the request's folder, with the lock beside a pinned manifest (the
files are checked by `study check`, since the request's folder is not always given). A manifest
the request names outside its folder is not copied: the draft names it by the path that reaches
the same file from the new folder (`relocated`). `adopt` copies a
file written by an agent under a study's folder and returns the origin that pins it (ADR-058);
the file is read as text and never run here.

`assemble` returns the draft and what is wrong with it. An empty list: the draft is ready for the
owner to read, edit and sign. With problems, the draft is returned for the report only; with a
request or a proposal outside its contract, there is no draft at all.
"""

from __future__ import annotations

import ast
import copy
import os
import re
import shutil
from pathlib import Path, PurePosixPath

import yaml

from . import design, studycheck, third_party
from .contracts import errors_for
from .hashing import sha256_file

REQUEST, PROPOSAL, PROTOCOL = "study_request", "study_proposal", design.CONTRACT
# The choices of a proposal that come with a reason.
REASONS = ("grid", "models", "seeds", "metrics", "tests", "analysis", "stopping_rule")
_COPIED = ("article", "idea", "paper", "normalization", "evaluation_mode", "deviations_from_paper", "notes")
_OF_THE_HYPOTHESIS = ("id", "statement", "source", "prediction", "refuted_if")
PLANNER = "agent:study-planner"
PROTOCOL_FILE, REQUEST_FILE, REASONS_FILE = "protocol.yaml", "request.yaml", "PLANNER.md"
_HEAD = (
    "# DRAFT of a study protocol, not signed.\n"
    f"# The design around the hypotheses was proposed by a model ({PLANNER}); the question and\n"
    f"# the hypotheses were copied from the owner's request ({REQUEST_FILE}, beside this file).\n"
    f"# The model's reasons are in {REASONS_FILE}. Read it, change what you want, then:\n"
    "#   auditpapers study check <this folder>\n"
    "#   auditpapers study sign <this folder>     (the owner's act; nothing here is signed)\n"
)
_HARNESS = ("lookback", "horizon", "channels", "seed")   # what the harness of ADR-028 gives make_model
# The patterns of `models[].name` and `models[].origin.written_by` in the study_protocol schema.
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$")
_AGENT = re.compile(r"^agent:[a-z0-9_-]+$")


class StudyDraftError(ValueError):
    """A draft cannot be written, or a file cannot be brought into a study's folder."""


def _fit(request: dict, proposal: dict) -> list[str]:
    """What a proposal asks that the request does not allow, or leaves out."""
    said = []
    allowed = {model["name"]: model for model in request["models"]}
    datasets = {entry["name"] for entry in request["datasets"]}
    said += [f"datasets: '{name}' is not a dataset the request allows" for name in proposal["datasets"]
             if name not in datasets]
    said += [f"models: '{name}' is in the proposal twice" for name in design.twice([m["name"] for m in proposal["models"]])]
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


def request_problems(request: object) -> list[str]:
    """What a request has wrong against its contract, and what of it the draft copies as written and this
    code refuses (its `metric_scale`): no proposal could make such a request pass, so it is said before
    any model is asked."""
    wrong = errors_for(REQUEST, request)
    if wrong or not isinstance(request, dict):
        return wrong
    return design.scale_problems(request["metric_scale"])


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
        said = studycheck.preflight(draft)      # what check and sign say of the protocol itself
    return draft, said


def in_use(directory: str | Path) -> bool:
    """Whether the folder holds anything: a draft is never written over something."""
    directory = Path(directory)
    return directory.exists() and (not directory.is_dir() or any(directory.iterdir()))


def write(directory: str | Path, draft: dict, *, request: dict, reasons: dict,
          source: str | Path | None = None) -> list[Path]:
    """Write a draft that has no problem in a new (or empty) folder. Returns the files written.

    ``source``: the folder of the request. The file of a model written by an agent is copied from
    there when it is the one the request pins, and so are the dataset manifests and the pinned
    manifests of third-party models that sit inside it (a path with no `..`), since the draft names
    them relative to its own folder; a pinned manifest comes with the lock beside it, if it has one
    (`third_party.LOCK`: the hashes of the files the owner pinned). A manifest outside the request's
    folder is not copied: the protocol written names it by the path that reaches it from the new
    folder (`relocated`); the request beside it keeps the owner's words. Whatever is neither copied
    nor reached, `study check` says is missing (`studycheck.file_problems`).
    """
    directory = Path(directory)
    if in_use(directory):
        raise StudyDraftError(f"{directory} holds something already: a draft is written in a new folder")
    wrong = [*errors_for(PROTOCOL, draft)] or studycheck.preflight(draft)
    if draft.get("status") != "draft":
        wrong.append("status: what is written here is a draft")
    if wrong:
        raise StudyDraftError("the draft does not pass and is not written: " + "; ".join(wrong))
    directory.mkdir(parents=True, exist_ok=True)
    files = [directory / PROTOCOL_FILE, directory / REQUEST_FILE, directory / REASONS_FILE]
    placed, _ = relocated(draft, source, directory)
    files[0].write_text(_HEAD + yaml.safe_dump(placed, sort_keys=False, allow_unicode=True, width=100),
                        encoding="utf-8")
    files[1].write_text(yaml.safe_dump(request, sort_keys=False, allow_unicode=True, width=100), encoding="utf-8")
    lines = [f"# What the study planner proposed for {draft['id']}, and why", "",
             f"Written by a model ({PLANNER}). These are its reasons, not findings: nothing here was run.",
             "The protocol beside this file is a draft; the owner reads it, may change it, and signs it.", ""]
    for key in REASONS:
        lines += [f"## {key}", "", reasons.get(key, "(no reason given)"), ""]
    files[2].write_text("\n".join(lines), encoding="utf-8")
    files += _copy_agent_files(draft, source, directory)
    files += _copy_manifests(draft, source, directory)
    return files


def _copy_agent_files(draft: dict, source: str | Path | None, directory: Path) -> list[Path]:
    """Copy from ``source`` the file of each model written by an agent, when it is the one its origin
    pins (same sha256). Returns the files copied; none when ``source`` is not given."""
    if source is None:
        return []
    copied = []
    for model in draft["models"]:
        if not design.by_agent(model):
            continue
        origin = model["origin"]
        found = Path(source) / origin["file"]
        if found.is_file() and sha256_file(found) == origin["sha256"]:
            target = directory / origin["file"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(found, target)
            copied.append(target)
    return copied


def _copy_manifests(draft: dict, source: str | Path | None, directory: Path) -> list[Path]:
    """Copy from ``source`` the dataset manifests and the pinned manifests of third-party models, each
    with the lock beside it, that lie inside it and are not in ``directory`` yet. Returns the files
    copied, each once; none when ``source`` is not given."""
    if source is None:
        return []
    manifests = [entry["manifest"] for entry in draft["datasets"]]
    pinned = [model["origin"].get("manifest") for model in draft["models"]
              if model["origin"]["kind"] == design.THIRD_PARTY and model["origin"].get("manifest")]
    manifests += pinned + [str(PurePosixPath(path).with_name(third_party.LOCK)) for path in pinned]
    copied = []
    for relative in dict.fromkeys(manifests):
        found, target = Path(source) / relative, directory / relative
        if design.inside(relative) and found.is_file() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(found, target)
            copied.append(target)
    return copied


def relocated(draft: dict, source: str | Path | None, directory: str | Path) -> tuple[dict, list[tuple[str, str, str]]]:
    """The draft as it is written in ``directory``, and the paths written differently there.

    A draft names its manifests relative to its own folder, in the words of the request, which names
    them relative to the request's folder (``source``). A manifest inside that folder is copied with
    the draft, so the words stay true. One outside it (a relative path with `..`) is not copied, and
    in a folder at another depth the same words point somewhere else: it is written as the relative
    path that reaches the same file from ``directory``. Nothing else of the draft changes, and the
    draft given is not changed.

    Left as written: a path inside the folder, an absolute one, one whose file is not found from the
    request's folder, one no relative path reaches (another drive), and every path when ``source``
    is not given. Each change is (where, as the request names it, as the draft names it).
    """
    placed, changed = copy.deepcopy(draft), []
    if source is None:
        return placed, changed
    named = [(f"datasets.{entry['name']}.manifest", entry) for entry in placed["datasets"]]
    named += [(f"models.{model['name']}.origin.manifest", model["origin"]) for model in placed["models"]
              if model["origin"]["kind"] == design.THIRD_PARTY and model["origin"].get("manifest")]
    for where, holder in named:
        written = holder["manifest"]
        if design.inside(written) or PurePosixPath(written).is_absolute() or Path(written).is_absolute():
            continue
        found = Path(source) / written
        if not found.is_file():
            continue
        try:
            reached = Path(os.path.relpath(found.resolve(), Path(directory).resolve())).as_posix()
        except ValueError:
            continue
        if reached != written:
            holder["manifest"] = reached
            changed.append((where, written, reached))
    return placed, changed


def _is_a_model(path: Path) -> str | None:
    """Why the file is not a model the harness can build; None when it is. The file is not run."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, ValueError, UnicodeDecodeError, RecursionError) as error:   # too deep to parse
        return f"{path.name} is not Python the harness can read ({type(error).__name__})"
    made = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "make_model"]
    if not made:
        return f"{path.name} defines no make_model at its top level"
    # The harness calls make_model by name (`agentjob`): a parameter given by position only cannot be
    # passed, and every keyword-only parameter without a default must be one the harness gives.
    arguments = made[-1].args
    if arguments.posonlyargs:
        return (f"make_model of {path.name} takes {', '.join(item.arg for item in arguments.posonlyargs)} "
                "by position only: the harness gives its arguments by name")
    given = (*(item.arg for item in arguments.args),
             *(item.arg for item, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)
               if default is None))
    if given != _HARNESS:
        return f"make_model of {path.name} takes ({', '.join(given)}): the harness gives it ({', '.join(_HARNESS)})"
    return None


def adopt(source: str | Path, directory: str | Path, name: str, *, written_by: str,
          approval: str | None = None) -> dict:
    """Copy a file written by an agent to ``<directory>/models/<name>.py`` and return the origin that pins it."""
    source, directory = Path(source), Path(directory)
    if not _NAME.match(name):
        raise StudyDraftError(f"'{name}' is not a name a model of a study can have")
    if not _AGENT.match(written_by):
        raise StudyDraftError(f"'{written_by}' is not an agent: a file adopted here was written by one")
    if not source.is_file():
        raise StudyDraftError(f"{source} is not a file")
    wrong = _is_a_model(source)
    if wrong:
        raise StudyDraftError(wrong)
    relative = f"models/{name}.py"
    target, sha256 = directory / relative, sha256_file(source)
    if target.exists() and sha256_file(target) != sha256:
        raise StudyDraftError(f"{relative} is already in {directory} and is another file: nothing was copied")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    origin = {"kind": design.AGENT, "file": relative, "sha256": sha256, "written_by": written_by}
    return origin | ({"approval": approval} if approval else {})
