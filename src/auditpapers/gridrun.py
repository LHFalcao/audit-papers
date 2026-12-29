"""The grid runner for local models: it makes the planned runs of a study the database lacks.

`grid.state` says, for every planned run, what the database has under its key. `run` makes
the runs that are missing or allowed one more attempt, in the order of the plan (tuning
runs first), each through `localrun.execute`, each carrying its plan key (ADR-054):

  only models whose executor is `local` are run. A run of another executor is packaged
    for running by hand and listed, under a signed study; it is never sent from here. What
    comes back is recorded by `record`, under the key of its planned run
  the final runs of a model with a tuning budget wait until every tuning run of the model
    is finished (for their cell, dataset or study, as the budget is counted); then one
    point is chosen and they are trained with it (`_selection`)
  no new planned run starts once the stopping rule (`max_runs`) is reached; a retry is the
    same planned run
  a run that fails is tried once more when the protocol says `retry_once_then_report`,
    then reported; the other runs are still made
  before the first job of a model written by an agent in a call, the runner is asked to start
    a probe job (`_cannot_start`). When it fails in its container (no docker, no image), or the
    image holds other harness files than this code (it was not built again after a change), no
    attempt is spent and nothing is recorded: those runs are left for another call. What the
    image said it runs, and the id of the image when the runner can give it, is recorded with
    each such run made in the call (`job` in its environment)
  a job of a model written by an agent that failed outside its model (`ContainerFailed`: the
    container could not start, or was stopped from outside, or ended before the harness said
    it was loading the model's file) is not tried again in the same call, and no other job of
    such a model is started in it (`runner` in the result says why); the attempt is recorded
    as failed, so the next call takes the run up under the stopping rule. A model that ends
    the interpreter itself is a failure of the model, tried again like any other: `sys.exit`
    is said on the stream with its place, and a process that ends without a word (`os._exit`,
    a crash) after the harness said it was loading the model's file is told from a container
    that failed (`agentrun.job_failure`). An end the exit code cannot show to be the model's
    own doing stays the container's: a time limit, a stop signal (`docker stop`), an error of
    docker's own (the module docstring of `agentrun` says which code is read as which)
  the probe and every job speak with this process on the job's stream (`agentjob`); what a
    job's failure was is read from that stream and from the note the host itself writes of
    the end of the process. No file a job wrote is read
  a call that stops early is taken up by the next one: finished runs are never made again

What a study must say to be run here, checked before anything is written: first what
`study check` and `study sign` check (`design.file_problems`, through `static_problems`), but
the tests it asks for, which `study conclude` refuses (`hypotheses.refused`): its
data come from the dataset manifests it names (split and columns), each range of a split
inside the dataset and holding a complete window where a run needs one; every value a
trained model is trained with is in its `configuration`, with no default in this code; a
tuning point replaces the same names of the configuration; a model trained elsewhere is one
this code packages, for the look-back it was pinned for. Then what depends on the machine
(`problems`): real data need a signed study, and each dataset must be found as its manifest
pins it.

The chosen point is the one whose tuning run has the lowest validation loss, read from
the run manifest that was recorded; ties go to the point written first; the test metrics
are not read. Points whose runs failed are left out and named. The choice is written once,
as an analysis row (`tuning_selection`), and never made again for the same tuning runs; a
choice made among other ones (another space or entry of the model, in an earlier version of
the protocol) is not used, and the tuning runs listed now are chosen among (`grid.selections`).
With no tuning run completed there is no point: the final runs of the model are not made,
and that is recorded; `grid.state` reports them as `unchosen`, so the grid can be finished.

Nothing here concludes: no claim, no test of a hypothesis, no comparison of models.
"""

from __future__ import annotations

import contextlib
import json
import math
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import (
    agentjob,
    charter,
    contracts,
    deeprun,
    design,
    grid,
    leakage,
    localrun,
    store,
    third_party,
    training,
)
from . import protocol as protocol_mod
from .codestate import code_state, environment
from .data import fetch, windows
from .data.ett import load_ett
from .data.synthetic import make_series
from .data.windows import Split, prepare
from .db import Database
from .executors import kaggle
from .executors import manual as manual_executor
from .executors.base import ExecutorError, package_files
from .hashing import sha256_bytes, sha256_file, sha256_tree
from .ids import new_id, utcnow
from .models.dlinear import DLinear
from .models.naive import repeat_last
from .provenance import Provenance

ACTOR = "tool:gridrun"
CONTRACT = "study_protocol"
EXPERIMENT = "grid"
SELECTION = grid.SELECTION
RULE = ("the completed tuning run with the lowest best validation loss, read from its recorded run "
        "manifest; ties go to the point written first; the test metrics are not read")
_TRAINING = ("learning_rate", "batch_size", "max_epochs", "early_stopping_patience", "drop_last_train")
# The models this code runs, by name, with every value each takes. `Linear` is DLinear with a
# moving average of width 1: the remainder is zero and one linear map is left.
TAKES = {"DLinear": ("moving_average_kernel", *_TRAINING), "Linear": _TRAINING, "Repeat": ()}
# The models this code packages for another machine, by name.
PACKAGED = ("PatchTST",)
# A study names roles the model table does not have: the study's own word stays in the model's entry.
_ROLE = {"studied": "paper", "baseline": "baseline", "ablation": "ablation", "reference": "baseline"}
PHASE = 5     # execution, in charter.PHASES
SEGMENTS = ("train", "val", "test")    # the ranges of a dataset's split, in the order of its rows


class GridError(RuntimeError):
    """The study cannot be run here, or a run of it cannot be trusted."""


class ContainerFailed(GridError):
    """The job of a model written by an agent failed outside its model: it says nothing of the model."""


@dataclass(frozen=True)
class _Data:
    manifest: dict
    values: np.ndarray
    split: Split


def _local(model: dict) -> bool:
    return model.get("executor", "local") == "local"


def _load(home: Path, directory: Path, entry: dict) -> tuple[str | None, _Data | str]:
    """The kind of one dataset of the study, and its series or why it cannot be had."""
    try:
        manifest = contracts.load_yaml(directory / entry["manifest"], "dataset_manifest")
    except (OSError, ValueError) as error:
        return None, f"datasets.{entry['name']}: its manifest cannot be read: {error}"
    return manifest["kind"], _series(home, entry, manifest)


def _series(home: Path, entry: dict, manifest: dict) -> _Data | str:
    split = Split.from_dict({name: manifest["split"][name] for name in SEGMENTS})
    if manifest["kind"] == "synthetic":
        values = make_series(manifest["shape"]["rows"], manifest["shape"]["variables"], seed=0)
        if sha256_bytes(np.ascontiguousarray(values).tobytes()) != manifest["sha256"]:
            return f"datasets.{entry['name']}: the generated series is not the one its manifest pins"
        return _Data(manifest, values, split)
    path = fetch.locate(home, manifest)
    if path is None:
        return f"datasets.{entry['name']}: not found in the bronze layer: run `auditpapers data fetch` first"
    _, values = load_ett(path)
    if len(values) != manifest["shape"]["rows"]:
        return f"datasets.{entry['name']}: {len(values)} rows, its manifest says {manifest['shape']['rows']}"
    return _Data(manifest, values, split)


def series(home: str | Path, found: protocol_mod.Protocol) -> dict[str, _Data | str]:
    """The series of each dataset of the study, read as `run` reads it, or why it cannot be had."""
    return {entry["name"]: _load(Path(home), found.directory, entry)[1] for entry in found.body["datasets"]}


def pipeline_findings(data: _Data, cell: design.Cell) -> list[leakage.LeakFinding]:
    """What the leak checks of the pipeline of one cell find (split, scaler, inputs): made before its first run."""
    def prepare_fn(array: np.ndarray):
        return prepare(array, data.split, cell.lookback, cell.horizon)

    return leakage.run_all(data.values, prepare_fn, data.split, list(data.manifest["columns"])).findings


def _manifests(body: dict, directory: Path) -> tuple[dict[str, dict], list[str]]:
    """The dataset manifests of the study, read as `run` reads them, and the ones that cannot be read."""
    found, said = {}, []
    for entry in body["datasets"]:
        try:
            found[entry["name"]] = contracts.load_yaml(directory / entry["manifest"], "dataset_manifest")
        except (OSError, ValueError) as error:
            said.append(f"datasets.{entry['name']}: its manifest cannot be read: {error}")
    return found, said


def _whole_above_zero(value) -> bool:
    """A batch size a run can train with: a whole number above 0 (a bool is not one)."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _batch_sizes(model: dict) -> list:
    """The batch sizes a run of a model may be trained with, as written: its configuration's and the
    listed values of its space (a space value that is not a list is `design._space_problems`'s to say)."""
    written = [model["configuration"]["batch_size"]] if "batch_size" in (model.get("configuration") or {}) else []
    listed = (model["tuning"].get("space") or {}).get("batch_size")
    return written + (listed if isinstance(listed, list) else [])


def _smallest_batch(model: dict) -> int:
    """The fewest training windows any run of a model trained here needs, over the points its tuning runs
    are made at (`design.points`, the configuration alone when there is none): one batch when the last
    short batch is dropped (`DLinear.fit`), one window otherwise. A batch size that is not a whole number
    above 0 is left out: `static_problems` says it."""
    has = model.get("configuration") or {}
    needs = [merged.get("batch_size", 1) if merged.get("drop_last_train", True) else 1
             for merged in ({**has, **point} for point in design.points(model) or [{}])]
    return min((need for need in needs if _whole_above_zero(need)), default=1)


def _windows(rows: int, split: Split, cell: design.Cell) -> dict[str, int]:
    """How many complete windows each range of the split holds for a cell, as the runs window it."""
    ready = prepare(np.zeros((rows, 1)), split, cell.lookback, cell.horizon)
    return {segment: len(ready.origins(segment)) for segment in SEGMENTS}


def _range_problems(body: dict, manifests: dict[str, dict]) -> list[str]:
    """A range of a split outside its dataset, or holding no complete window where a run needs one:
    the test range always; the training and validation ranges when this code trains a model of the
    study, which needs one training batch and one validation window (`DLinear.fit`)."""
    said = []
    batches = {model["name"]: _smallest_batch(model) for model in body["models"]
               if _local(model) and not design.by_agent(model)
               and "batch_size" in TAKES.get(model["name"], ())}
    for name, manifest in manifests.items():
        rows = manifest["shape"]["rows"]
        bounds = {segment: manifest["split"][segment] for segment in SEGMENTS}
        wrong = [f"datasets.{name}: the {segment} range [{start}, {end}] is "
                 + ("empty" if start >= end else f"outside its {rows} rows")
                 for segment, (start, end) in bounds.items() if not 0 <= start < end <= rows]
        said += wrong
        if wrong:
            continue
        split = Split.from_dict(bounds)
        for cell in (cell for cell in design.cells(body) if cell.dataset == name):
            held = _windows(rows, split, cell)
            said += [f"{cell.id}: the {segment} range holds no complete window"
                     for segment in (SEGMENTS if batches else ("test",)) if held[segment] == 0]
            said += [f"{cell.id}: the train range holds {held['train']} complete windows, fewer than one "
                     f"training batch of models.{model} ({need})"
                     for model, need in batches.items() if 0 < held["train"] < need]
    return said


def static_problems(body: dict, directory: str | Path | None = None, *, packaged: bool = True) -> list[str]:
    """Why this study could not be run, known before any run and on any machine.

    The models: one run here must be one this code has (`TAKES`), configured with what it
    takes and no more; one trained elsewhere must be one this code packages (`PACKAGED`), with
    only values of its pinned configuration that can be replaced. With the folder of the study
    (``directory``) the files are read too: the pinned manifest of a model trained elsewhere
    (its look-back) and the dataset manifests (a model trained elsewhere needs a dataset file;
    each range of a split must lie inside the dataset and hold a complete window where a run
    needs one). ``packaged=False`` leaves the models trained elsewhere out: `run` counts them
    and leaves them while the study is not signed. `design.file_problems` calls this.
    """
    said, manifests = [], {}
    if directory is not None:
        manifests, said = _manifests(body, Path(directory))
    for model in body["models"]:
        if not _local(model):
            continue
        name, has = model["name"], model.get("configuration") or {}
        if design.by_agent(model):
            continue
        if name not in TAKES:
            said.append(f"models.{name}: '{name}' is not a model that runs here ({', '.join(TAKES)}); "
                        "give it another executor")
            continue
        said += [f"models.{name}: configuration lacks {value}" for value in TAKES[name] if value not in has]
        said += [f"models.{name}: configuration has {value}, which {name} does not take"
                 for value in has if value not in TAKES[name]]
        said += [f"models.{name}: tuning.space names {value}, which its configuration does not have"
                 for value in (model["tuning"].get("space") or {}) if value not in has]
        wrong = [value for value in _batch_sizes(model) if not _whole_above_zero(value)]
        if wrong and "batch_size" in TAKES[name]:
            said.append(f"models.{name}: batch_size must be a whole number above 0, not "
                        + ", ".join(repr(value) for value in wrong))
    for model in body["models"]:
        # A run trained elsewhere is packaged only under a signed study: unsigned, it is counted and left.
        if _local(model) or not packaged:
            continue
        name = model["name"]
        if name not in PACKAGED:
            said.append(f"models.{name}: '{name}' is not a model this code packages ({', '.join(PACKAGED)})")
            continue
        stated = [*(model.get("configuration") or {}), *(model["tuning"].get("space") or {})]
        said += [f"models.{name}: configuration has {value}, which is not a value of the pinned configuration "
                 "that can be replaced" for value in stated if value not in training.REPLACEABLE]
        if directory is None:
            continue
        try:
            reference = third_party.load(Path(directory) / model["origin"]["manifest"])["reference_configuration"]
        except (OSError, ValueError, KeyError, third_party.ThirdPartyError) as error:
            said.append(f"models.{name}: its pinned manifest cannot be read: {error}")
            continue
        said += [f"models.{name}: the pinned configuration is for a look-back of {reference['seq_len']}, "
                 f"the study has {lookback}" for lookback in body["task"]["lookbacks"]
                 if lookback != reference["seq_len"]]
        said += [f"models.{name}: {entry} is generated here: a model trained elsewhere needs a dataset file"
                 for entry, manifest in manifests.items() if manifest["kind"] == "synthetic"]
    return said + _range_problems(body, manifests)


def problems(found: protocol_mod.Protocol, kinds_of: dict[str, str | None],
             data: dict[str, _Data | str]) -> list[str]:
    """Why this study cannot be run on this machine, once `static_problems` found nothing: real data
    under a protocol that is not signed, a dataset that cannot be had here. ``kinds_of`` and ``data``
    are what `_load` read of each dataset."""
    said = []
    if not found.signed and "real" in kinds_of.values():
        said.append("the study is not signed: real data are run only under a signed study protocol")
    return said + [item for item in data.values() if isinstance(item, str)]


def _validation_loss(db: Database, home: Path, run_id: str) -> float:
    """The best validation loss a run said of itself, from the manifest file that was recorded."""
    kept = db.one("SELECT uri, sha256 FROM artifact WHERE run_id = ? AND kind = 'log' AND uri LIKE ?",
                  (run_id, "%/manifest.json"))
    path = home / kept["uri"] if kept else None
    if path is None or not path.exists() or sha256_file(path) != kept["sha256"]:
        raise GridError(f"the manifest of run {run_id} is not the file that was recorded: no point is chosen from it")
    loss = (json.loads(path.read_text(encoding="utf-8"))["training"] or {}).get("best_val_loss")
    if not isinstance(loss, (int, float)) or not math.isfinite(loss):
        raise GridError(f"run {run_id} recorded no validation loss: no point is chosen from it")
    return float(loss)


def _selection(db: Database, home: Path, found: protocol_mod.Protocol, model: dict, unit: str,
               prov: Provenance | None) -> dict | None:
    """The point chosen for a model in one unit: read if it was chosen, chosen now if it can be.

    ``None`` while a tuning run of the model in that unit is not finished. Otherwise the
    id of the analysis row and the chosen candidate, or no candidate when no tuning run
    completed. ``prov`` is ``None`` when nothing may be written (nothing was run yet). A
    choice is read only when it was made among the tuning runs the plan lists now
    (`grid.selections`): one made under another space or entry of the model is not used.
    """
    body = found.body
    project = db.one("SELECT id FROM project WHERE name = ?", (store.project_name(body),))
    if project is None:
        return None
    made = grid.selections(db, body).get((model["name"], unit))
    if made is not None:
        return made
    planned = {item.key: item for item in design.tuning(body) if item.model == model["name"] and item.unit == unit}
    rows = [row for row in grid.state(db, body).runs if row.key in planned]
    if any(row.status not in ("completed", "failed") for row in rows) or prov is None:
        return None
    candidates = []
    for row in rows:
        if row.status == "completed":
            run = db.one("SELECT id FROM run WHERE project_id = ? AND plan_key = ? AND status = 'completed' "
                         "ORDER BY created_at, id LIMIT 1", (project["id"], row.key))
            candidates.append({"key": row.key, "index": planned[row.key].index, "point": planned[row.key].point,
                               "run_id": run["id"], "best_val_loss": _validation_loss(db, home, run["id"])})
    chosen = min(candidates, key=lambda item: (item["best_val_loss"], item["index"])) if candidates else None
    # No experiment on the row: the analyses of an experiment are read as tests of it (`conclusions`).
    # The row records a rule applied, not a test of a hypothesis. It has no deviation, and the table lets
    # only a confirmatory row have none (the CHECK on analysis in 001_core.sql); with no experiment, no
    # reader of tests takes it.
    analysis_id = store.insert(db, "analysis", {
        "project_id": project["id"], "experiment_id": None, "kind": "confirmatory", "test": SELECTION,
        "design_json": {"study": body["id"], "model": model["name"], "unit": unit, "rule": RULE,
                        "candidates": candidates,
                        "failed": [row.key for row in rows if row.status == "failed"]},
        "result_json": {"chosen": chosen}, "protocol_sha256": found.sha256, "deviation": None,
    }, prov)
    return {"id": analysis_id, "chosen": chosen}


def _get_or_create(db: Database, table: str, match: dict, row: dict, prov: Provenance) -> str:
    clauses = " AND ".join(f"{name} = ?" for name in match)
    before = db.one(f"SELECT id FROM {table} WHERE {clauses}", list(match.values()))  # nosec B608
    return before["id"] if before else store.insert(db, table, {**match, **row}, prov)


def _agent_predictor(job: Path, source: Path, sha256: str, values: np.ndarray, split, cell: design.Cell,
                     seed: int, runner):
    """Run a file written by an agent through the harness of ADR-028, for one seed (ADR-058).

    The job is given three folders, in a folder only the owner opens: the file and the entry, the rows
    of training and validation and the job's description, and an empty folder for what it writes. The
    test inputs are sent to it one window at a time, in time order, each after its answer to the last
    was read: it never has a test target before it has answered for that window. What it says of its
    training, or of why it stopped, comes on the same stream: no file it wrote is read. The predictions
    are scored outside it, like those of any local model.
    """
    def run_job():
        from . import agentrun  # the runners' module; it does not import this one

        if job.exists():
            shutil.rmtree(job)
        job.parent.mkdir(parents=True, exist_ok=True)
        job.mkdir(mode=0o700)
        code, data, out = job / "code", job / "data", job / "out"
        for folder in (code, data, out):
            folder.mkdir()
        shutil.copyfile(source, code / agentjob.MODEL_FILE)
        if sha256_file(code / agentjob.MODEL_FILE) != sha256:
            raise GridError(f"{source.name} is not the file the protocol pins: it is not run")
        (code / "run_job.py").write_text(agentjob.ENTRY, encoding="utf-8")
        agentjob.write_data(data, values, split, cell.lookback, cell.horizon, seed)
        ready = prepare(values, split, cell.lookback, cell.horizon)
        feed = agentjob.Feed(ready.inputs(ready.origins("test")), cell.horizon)
        if not runner(code, data, out, feed) or feed.failed is not None:
            failure = agentrun.job_failure(out, feed)
            # The model's own failure is a failed run like another; anything else is not the model's.
            raise (GridError if isinstance(failure, agentrun.ModelFailed) else ContainerFailed)(str(failure))
        if not feed.complete:
            raise GridError("the job said it ran and left no predictions")
        return feed.predicted, feed.info.get("training")
    return run_job


def _predictor(name: str, configuration: dict, ready, x_test: np.ndarray, cell: design.Cell, seed: int):
    if name == "Repeat":
        return lambda: (repeat_last(x_test, cell.horizon), None)

    # Linear takes no kernel (TAKES): it is DLinear with a width of 1.
    kernel = configuration["moving_average_kernel"] if name == "DLinear" else 1

    def train_and_predict():
        model = DLinear(cell.lookback, cell.horizon, kernel=kernel, seed=seed)
        history = model.fit(
            ready, max_epochs=configuration["max_epochs"], batch_size=configuration["batch_size"],
            learning_rate=configuration["learning_rate"], patience=configuration["early_stopping_patience"],
            seed=seed, drop_last=configuration["drop_last_train"])
        return model.predict(x_test), {"best_epoch": history.best_epoch, "best_val_loss": history.best_val_loss,
                                       "epochs_run": len(history.epochs), "stopped_early": history.stopped_early}
    return train_and_predict


def _checked(home: Path, directory: Path) -> tuple[protocol_mod.Protocol, dict[str, _Data | str]]:
    """The study, and its data, if it can be run here."""
    found = protocol_mod.load(directory, CONTRACT)
    wrong = design.problems(found.body)
    if wrong:
        raise GridError("the design has problems: " + "; ".join(wrong))
    # What `study check` and `study sign` say too (`design.file_problems`), then what depends on this machine.
    # The tests the study asks for are not looked at here: `hypotheses` and `conclude` refuse them.
    wrong = [*design.agent_file_problems(found.body, directory),
             *static_problems(found.body, directory, packaged=found.signed)]
    if wrong:
        raise GridError("this study cannot be run here: " + "; ".join(wrong))
    loaded = {entry["name"]: _load(home, directory, entry) for entry in found.body["datasets"]}
    wrong = problems(found, {name: kind for name, (kind, _) in loaded.items()}, {
        name: series for name, (_, series) in loaded.items()})
    if wrong:
        raise GridError("this study cannot be run here: " + "; ".join(wrong))
    return found, {name: series for name, (_, series) in loaded.items()}


PROBE = "probe"     # the folder of the probe job; a plan key starts with `run-` or `tune-`
# The files of the harness a job runs (ADR-028): `agentjob` and what it imports from this package.
HARNESS = {"agentjob.py": agentjob, "data/windows.py": windows}

# The entry of the probe job, written here, never by an agent. In a container it says what the job's
# image runs: its versions and the sha256 of the harness files it holds. It says so on the job's stream,
# as one last word (`agentjob.INFO`), written with nothing of the harness: an image built before the
# harness had a stream still answers.
PROBE_ENTRY = '''"""What the image of the jobs runs, asked by the grid runner before the first job of a call."""
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy

from auditpapers import agentjob
from auditpapers.data import windows

said = {"python": sys.version.split()[0], "numpy": numpy.__version__, "system": platform.system(),
        "machine": platform.machine(),
        "harness": {name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                    for name, module in (("agentjob.py", agentjob), ("data/windows.py", windows))}}
words = json.dumps(said, sort_keys=True).encode("utf-8")
sys.stdout.buffer.write(b"I" + len(words).to_bytes(4, "little") + words)
sys.stdout.buffer.flush()
'''


def harness() -> dict[str, str]:
    """The sha256 of the harness files this code holds, named as the probe names those of an image."""
    return {name: sha256_file(Path(module.__file__)) for name, module in HARNESS.items()}


class Probe:
    """The host's side of the stream of the probe job: it sends nothing and reads the one word the job
    says. ``said`` is what an image said it runs (`PROBE_ENTRY`); ``failed``, what the harness said when
    a runner in this process ran it on the empty job."""

    def __init__(self):
        self.said: dict | None = None
        self.failed: dict | None = None

    def __call__(self, to_job, from_job) -> None:
        tag, words = agentjob.read_frame(from_job, (agentjob.INFO, agentjob.FAILED))
        if tag == agentjob.INFO:
            self.said = words
        else:
            self.failed = words


def _image(found) -> dict | None:
    """What the probe said of the image, kept to the names and lengths it writes; None if it is not that."""
    if not isinstance(found, dict) or not isinstance(found.get("harness"), dict):
        return None
    said = {name: str(found.get(name))[:40] for name in ("python", "numpy", "system", "machine")}
    return {**said, "harness": {name: str(found["harness"].get(name))[:64] for name in HARNESS}}


def _cannot_start(job: Path, runner) -> tuple[str | None, dict | None]:
    """Whether the runner can start a job of this harness, asked before the first attempt of a model
    written by an agent in a call, so that a runner that cannot spends no attempt.

    The probe job has an entry written here (`PROBE_ENTRY`) and no model or data. Run in a container,
    the entry says on the job's stream what the image runs. A runner that calls the harness in this
    process runs no entry: the harness fails on the empty job and says so on the stream, which is the
    answer wanted, and there is no image. Returns why the jobs cannot be run in this call, or None,
    and what the image said, or None:
      nothing came on the stream and the host's own note of the end says the container failed
        (`where: container`): no docker, no image, an image without this package
      the harness files of the image are not this code's: the image was not built again after a
        change, and its jobs would prepare the windows with other code than the code that scores them
    A runner that cannot be asked this is judged by its attempts. Nothing is recorded, no file the
    job wrote is read, and the folder is removed. With what the image said goes the id of the image
    (``image_id``) when the runner can give it (`agentrun.docker_runner`).
    """
    from . import agentrun  # the runners' module; it does not import this one

    try:
        if job.exists():
            shutil.rmtree(job)
        job.parent.mkdir(parents=True, exist_ok=True)
        job.mkdir(mode=0o700)
        code, data, out = job / "code", job / "data", job / "out"
        for folder in (code, data, out):
            folder.mkdir()
        (code / "run_job.py").write_text(PROBE_ENTRY, encoding="utf-8")
        probe = Probe()
        runner(code, data, out, probe)
        if probe.said is None and probe.failed is None:
            note = agentrun.host_note(out)
            if note is not None and note.get("where") == "container":
                return ("the runner of the jobs could not start one: "
                        + str(note.get("message") or "the container failed")[:400]), None
            return None, None
        image = _image(probe.said)
        if image is None:
            return None, None
        ask = getattr(runner, "image_id", None)
        named = ask() if callable(ask) else None
        if named:
            image["image_id"] = str(named)[:80]
        other = [name for name, sha256 in harness().items() if image["harness"][name] != sha256]
        if other:
            return (f"the image of the jobs holds another harness than this code ({', '.join(other)} "
                    "differ): build the image again before models written by an agent are run"), image
        return None, image
    except Exception:  # noqa: BLE001 - a runner that cannot be asked this is judged by its attempts
        return None, None
    finally:
        shutil.rmtree(job, ignore_errors=True)


def _work(home: Path, body: dict) -> Path:
    """Where the packages of a study are written."""
    return home / "remote" / "study" / body["id"]


def _manifest_of(found: protocol_mod.Protocol, dataset: str) -> Path:
    return found.directory / next(entry["manifest"] for entry in found.body["datasets"] if entry["name"] == dataset)


def _package(home: Path, found: protocol_mod.Protocol, row, item, model: dict, point: dict | None,
             selection_id: str | None, download) -> dict:
    """The by-hand package of one planned run, written once. Nothing is sent. Its plan names the version of
    the protocol it was staged under: a return is a run of that version, whenever it is recorded."""
    work = _work(home, found.body)
    said = {"key": row.key, "kind": row.kind, "model": model["name"], "cell": item.cell.id, "seed": item.seed,
            "executor": model["executor"], "new": False}
    staged = manual_executor.find(row.key, work)
    if staged is None:
        try:
            spec = training.patchtst_package(
                work / "packages" / row.key, home, code_manifest=found.directory / model["origin"]["manifest"],
                dataset_manifest=_manifest_of(found, item.cell.dataset), lookback=item.cell.lookback,
                horizon=item.cell.horizon, seed=item.seed, download=download,
                replace={**(model.get("configuration") or {}), **(point or {})},
                plan={"study": found.body["id"], "key": row.key, "kind": row.kind, "tuning_point": point,
                      "selection": selection_id, "protocol_sha256": found.sha256})
            staged = manual_executor.build_package(spec, row.key, work)["staged_dir"]
        except (ExecutorError, third_party.ThirdPartyError, fetch.HashMismatch) as error:
            raise GridError(f"{row.key} cannot be packaged: {error}") from error
        said["new"] = True
    return {**said, "archive": str(staged / f"{kaggle.slug(row.key)}.zip")}


def _package_changes(staged: Path, package: Path) -> list[str]:
    """The files of a package folder that are not the ones staged and sent, by the hashes the staged
    manifest keeps of them (`kaggle.stage`), and the hash of its code. `deeprun.record` reads the job
    file and hashes the code of this folder: what it records must be what was sent."""
    manifest = json.loads((staged / kaggle.MANIFEST).read_text(encoding="utf-8"))
    said = []
    for part in ("code", "data"):
        folder = package / part
        now = {path.relative_to(folder).as_posix(): sha256_file(path)
               for path in package_files(folder)} if folder.is_dir() else {}
        sent = manifest["files"].get(part) or {}
        said += [f"{part}/{name}" for name in sorted(set(now) | set(sent)) if now.get(name) != sent.get(name)]
    if not said and sha256_tree(package / "code", patterns=("**/*.py",)) != manifest["code_sha256"]:
        said.append("the hash of its code")
    return said


def record(db: Database, home: str | Path, directory: str | Path, *, plan_key: str, returned: str | Path,
           repo_root: str | Path | None = None) -> dict:
    """Record what came back from the package of one planned run, under the key of that run.

    ``returned`` is the folder the job left, or a zip of it. Refused: a key the plan does
    not have, the key of a run made on this machine, a run that was never packaged here, a
    package folder that is no longer what was staged and sent (the run would record its job
    file and code), a return of another package. What is recorded is what `deeprun.record`
    records: the run, its prediction table, the metrics computed here, a failed run when the
    check fails. A return is recorded whether or not the study's phase is still in the article's
    track: what was trained is evidence either way.
    """
    home, directory = Path(home), Path(directory)
    found, _ = _checked(home, directory)
    body = found.body
    if not found.signed:
        raise GridError("the study is not signed: a return is recorded only under a signed study protocol")
    item = {run.key: run for run in [*design.tuning(body), *design.runs(body)]}.get(plan_key)
    if item is None:
        raise GridError(f"{plan_key} is not a planned run of this study (`auditpapers study grid`)")
    model = next(entry for entry in body["models"] if entry["name"] == item.model)
    if _local(model):
        raise GridError(f"{plan_key} is made on this machine by `auditpapers study run`: it has no return")
    work = _work(home, body)
    staged = manual_executor.find(plan_key, work)
    if staged is None:
        raise GridError(f"no package was written here for {plan_key}: `auditpapers study run` writes it")
    changed = _package_changes(staged, work / "packages" / plan_key)
    if changed:
        raise GridError(f"the package of {plan_key} is not what was staged and sent: {', '.join(changed)} "
                        "changed: the return is not recorded")
    try:
        _, folder = manual_executor.accept(staged, returned)
        return deeprun.record(
            db, home, folder, work / "packages" / plan_key, dataset_manifest=_manifest_of(found, item.cell.dataset),
            protocol_dir=directory, executor=model["executor"], key=plan_key, repo_root=repo_root,
            model_name=model["name"], experiment=EXPERIMENT, plan_key=plan_key, contract=CONTRACT,
            role=_ROLE[model["role"]], metric_names=tuple(body["metrics"]))
    except ExecutorError as error:
        raise GridError(f"this return cannot be recorded: {error}") from error


def run(db: Database, home: str | Path, directory: str | Path, *, limit: int | None = None,
        repo_root: str | Path | None = None, log=None, download=None, runner=None,
        runner_name: str = "local-job") -> dict:
    """Make the local runs of the study in ``directory`` that the database lacks.

    ``limit`` is how many local runs this call may make; packaged runs are not counted. Returns what was made (one
    entry per attempt), how many planned runs ended completed and failed, and what was
    left: ``left`` for another call, ``waiting`` for the tuning runs of their model,
    ``unchosen`` because no tuning run of their model completed, ``stopped`` by the
    stopping rule. ``packaged`` lists the runs of other executors with the package of each
    (``new`` when this call wrote it); ``remote`` counts those left unpackaged because the
    study is not signed. ``runner`` says why the runs of models written by an agent were left
    (the runner could not start a job, its image holds another harness, or a job failed
    outside its model), None otherwise. ``leak_findings`` lists what the leak checks of each cell find.
    ``download`` fetches third-party code in tests.
    """
    log = log or (lambda message: None)
    home, directory = Path(home), Path(directory)
    found, data = _checked(home, directory)
    body = found.body
    refused = charter.outside_track(db, store.project_name(body), PHASE)
    if refused:
        raise GridError(f"this study is not run: {refused}")
    if design.agent_models(body) and runner is None:
        raise GridError("this study has a model written by an agent (" + ", ".join(design.agent_models(body))
                        + "): its file runs in a job, and no runner was given for the job")

    models = {model["name"]: model for model in body["models"]}
    planned = {item.key: item for item in [*design.tuning(body), *design.runs(body)]}
    state = grid.state(db, body)
    result = {"made": [], "completed": 0, "failed": 0, "left": 0, "waiting": 0, "unchosen": 0, "remote": 0,
              "stopped": 0, "packaged": [], "leak_findings": [], "runner": None}
    source = f"protocol:{found.sha256}"
    ids: dict = {}

    def registered() -> dict:
        """The rows every run of the study hangs from, written when the first thing is written."""
        if not ids:
            prov = Provenance(ACTOR, source, run_ref=new_id("pip"))
            with db.tx():
                project_id = store.ensure_project(db, store.project_name(body), prov)
                protocol_id = _get_or_create(
                    db, "protocol", {"project_id": project_id, "sha256": found.sha256},
                    {"name": body["id"], "version": body["version"], "signed": found.signed, "body_json": body},
                    prov)
                experiment_id = _get_or_create(
                    db, "experiment", {"project_id": project_id, "name": EXPERIMENT, "protocol_id": protocol_id},
                    {"protocol_signed": found.signed, "branch": None}, prov)
            ids.update(prov=prov, project_id=project_id, experiment_id=experiment_id,
                       code=code_state(repo_root), env=environment())
        return ids

    chosen: dict[tuple[str, str], dict | None] = {}

    def selection(model: dict, cell: design.Cell) -> dict | None:
        unit = (model["name"], design.tuning_unit(body, model, cell))
        if chosen.get(unit) is None:
            # _selection writes only when every tuning run of the unit is finished; it needs the project, and the
            # protocol and experiment rows are written as soon as the project exists.
            ready = db.one("SELECT 1 AS yes FROM project WHERE name = ?", (store.project_name(body),)) is not None
            chosen[unit] = _selection(db, home, found, model, unit[1], registered()["prov"] if ready else None)
        return chosen[unit]

    settings: dict[str, tuple] = {}

    def setting(cell: design.Cell):
        """What the runs of one cell share, made the first time the cell is run."""
        if cell.id not in settings:
            series = data[cell.dataset]
            manifest = series.manifest
            ready = prepare(series.values, series.split, cell.lookback, cell.horizon)
            result["leak_findings"] += [f"{cell.id}: {finding.message}" for finding in pipeline_findings(series, cell)]
            known = registered()
            dataset_id = _get_or_create(
                db, "dataset", {"project_id": known["project_id"], "sha256": manifest["sha256"]},
                {"name": manifest["name"], "kind": manifest["kind"], "license": manifest["license"],
                 "origin": manifest["origin"]["url"], "split_json": series.split.to_dict()}, known["prov"])
            origins = ready.origins("test")
            settings[cell.id] = (localrun.Setting(
                home=home, actor=ACTOR, source=source, project_id=known["project_id"],
                experiment_id=known["experiment_id"], dataset_id=dataset_id, dataset_sha256=manifest["sha256"],
                protocol_sha256=found.sha256, code=known["code"], env=known["env"], values=series.values, split=series.split, prepared=ready,
                test_origins=origins, y_test=ready.targets(origins), channels=list(manifest["columns"]),
                lookback=cell.lookback, horizon=cell.horizon, metric_names=tuple(body["metrics"]),
                metric_scale=body["metric_scale"], leak_variant=None, error=GridError), ready.inputs(origins))
        return settings[cell.id]

    retry = body["stopping_rule"]["on_failed_run"] == "retry_once_then_report"
    attempted, taken, probed, image = state.attempted, 0, False, None

    def findings_written() -> None:
        # `ids` is empty when the project could not be registered: then no run was made either.
        if result["leak_findings"] and ids:
            store.insert(db, "observation", {
                "project_id": ids["project_id"], "observed_at": utcnow(),
                "text": "temporal-leakage detector fired: " + "; ".join(result["leak_findings"]),
            }, ids["prov"])

    try:
        for row in state.runs:
            if row.status == "unchosen":            # recorded with no point: never made, already reported
                result["unchosen"] += 1
                continue
            if row.status not in ("missing", "retry"):
                continue
            item, model = planned[row.key], models[row.model]
            local = _local(model)
            if not local and not found.signed:
                result["remote"] += 1
                continue
            if not row.attempts and attempted >= state.max_runs:
                result["stopped"] += 1
                continue
            if local and limit is not None and taken >= limit:
                result["left"] += 1
                continue
            if design.by_agent(model) and not probed:
                probed = True                   # once per call, before the first job: can the runner start one?
                said, image = _cannot_start(home / "jobs" / "study" / body["id"] / PROBE, runner)
                if said is not None:
                    result["runner"] = said
                    log(result["runner"] + "; the runs of models written by an agent are left for another call")
            if design.by_agent(model) and result["runner"] is not None:
                result["left"] += 1             # the runner cannot run it in this call: the next call takes it up
                continue
            # A point is chosen only when a final run is about to use it.
            point, selection_id = (item.point if row.kind == "tuning" else None), None
            if row.kind == "final" and model["tuning"]["budget_runs"]:
                picked = selection(model, item.cell)
                if picked is None or picked["chosen"] is None:
                    result["waiting" if picked is None else "unchosen"] += 1
                    continue
                point, selection_id = picked["chosen"]["point"], picked["id"]
            attempted += 0 if row.attempts else 1
            if not local:
                result["packaged"].append(_package(home, found, row, item, model, point, selection_id, download))
                continue
            taken += 1
            configuration = {**(model.get("configuration") or {}), **(point or {})}
            shared, x_test = setting(item.cell)
            known = registered()
            project_id, prov = known["project_id"], known["prov"]
            model_id = _get_or_create(db, "model", {"project_id": project_id, "name": model["name"]},
                                      {"role": _ROLE[model["role"]], "config_json": model}, prov)
            seed = 0 if item.seed is None else item.seed
            config = {"study": body["id"], "kind": row.kind, "model": model["name"], "dataset": item.cell.dataset,
                      "lookback": item.cell.lookback, "horizon": item.cell.horizon, "seed": item.seed,
                      "configuration": configuration, "tuning_point": point, "selection": selection_id}
            by_agent = design.by_agent(model)
            if by_agent:
                config |= {"origin": design.AGENT, "code_sha256": model["origin"]["sha256"]}
                predict = _agent_predictor(
                    home / "jobs" / "study" / body["id"] / row.key, found.directory / model["origin"]["file"],
                    model["origin"]["sha256"], shared.values, shared.split, item.cell, seed, runner)
                if image is not None:           # the job runs in the image the probe asked: its versions too
                    shared = replace(shared, env={**shared.env, "job": image})
            else:
                predict = _predictor(model["name"], configuration, shared.prepared, x_test, item.cell, seed)
            status = "failed"
            for _ in range(2 if retry and not row.attempts else 1):
                entry = {"key": row.key, "kind": row.kind, "model": model["name"], "cell": item.cell.id,
                         "seed": item.seed, "run_id": None, "status": "failed", "error": None, "metrics": {}}
                result["made"].append(entry)
                try:
                    made = localrun.execute(
                        db, shared, model_name=model["name"], model_id=model_id, seed=seed, config=config,
                        predict=predict, plan_key=row.key, **({"executor": runner_name} if by_agent else {}))
                # The run is kept as failed by `localrun.execute`; whatever broke it, the others go on.
                except Exception as error:  # noqa: BLE001
                    entry["error"] = f"{type(error).__name__}: {error}"
                    log(f"{row.key}  {row.kind}  {item.cell.id}  {model['name']}: failed: {entry['error']}")
                    # A job that failed outside its model says nothing of the model: no second attempt now,
                    # and no other job of a written model in this call. The attempt stays failed.
                    if isinstance(error, ContainerFailed):
                        result["runner"] = f"the job of {model['name']} failed in its container: {error}"
                        log(result["runner"] + "; the runs of models written by an agent are left for another call")
                        break
                    continue
                status = "completed"
                entry.update(run_id=made["run_id"], status=status, metrics=made["metrics"])
                result["leak_findings"] += [f"{item.cell.id}, run {made['run_id']}: {finding.message}"
                                            for finding in made["leak_findings"]]
                log(f"{row.key}  {row.kind}  {item.cell.id}  {model['name']}: "
                    + ", ".join(f"{name}={value:.4f}" for name, value in made["metrics"].items()))
                break
            result[status] += 1
    except BaseException:
        # Written whatever ends the loop (a package that cannot be made, a manifest changed on disk,
        # an interruption): the runs already made are in the database as completed and are not made
        # again, so a finding of theirs that is not written here is written nowhere. What ended the
        # loop is what the caller is told: an error of this write does not take its place.
        with contextlib.suppress(Exception):
            findings_written()
        raise
    findings_written()
    return result
