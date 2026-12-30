"""A training job for a remote machine: the authors' model, this project's data code.

`patchtst_package` writes the two folders an executor sends: code (the training script,
the project's loading, scaling and windowing code copied unchanged, the authors' model at
its pinned commit) and data (the dataset file as published, and `job.json`, which fixes
the cell, the seed, the model's configuration and the training settings).

`patchtst_check` reads what came back. The job computes no test metric: here the same
windows are cut again from the local copy of the dataset, their hash is compared with the
one the job recorded, and the metrics are computed from the returned predictions.

`compare_returns` and `measurements` read several checked returns of the same job, run in
several places. `compare_returns` says how far apart their predictions are; `measurements`
gives the three measurements of ADR-041 (the same executor twice, across seeds, between
executors) and applies the rule of ADR-057 to them under ``agreement``. Neither trains anything.

Nothing here writes to the database: `deeprun.record` turns a checked return into a run.
A return is not a result of a protocol until a protocol says what it is compared with.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import yaml

from . import metrics, third_party
from .contracts import yaml_problem
from .data import fetch
from .data.ett import load_ett
from .data.windows import Split, prepare
from .executors.base import ExecutorError, JobSpec
from .hashing import sha256_file, sha256_tree
from .jobs import train_patchtst as job_script
from .models.naive import repeat_last

ENTRY = "train_patchtst.py"
OUTPUTS = job_script.OUTPUTS
_HERE = Path(__file__).resolve().parent
_MODEL_FIELDS = ("enc_in", "seq_len", "e_layers", "n_heads", "d_model", "d_ff", "dropout", "fc_dropout",
                 "head_dropout", "individual", "patch_len", "stride", "padding_patch", "revin", "affine",
                 "subtract_last", "decomposition", "kernel_size")
# The values of the pinned configuration a study may replace by name. The look-back is the
# study's cell and the seed is the planned run's: neither is replaced here.
REPLACEABLE = tuple(name for name in _MODEL_FIELDS if name != "seq_len") + (
    "train_epochs", "batch_size", "learning_rate", "patience")


def _dataset(home: str | Path, dataset_manifest: str | Path) -> tuple[dict, Path]:
    try:
        manifest = yaml.safe_load(Path(dataset_manifest).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ExecutorError(f"{Path(dataset_manifest).name} is not YAML: {yaml_problem(error)}") from error
    path = fetch.locate(home, manifest)
    if path is None:
        raise ExecutorError("dataset not found in the bronze layer: run `auditpapers data fetch` first")
    return manifest, path


def dataset_of_job(home: str | Path, dataset_manifest: str | Path, description: dict) -> tuple[dict, Path]:
    """The dataset a job was written for, as this home holds it. ``ExecutorError`` when it is not
    here or is another file: an answer about this home, not about anything the job returned."""
    dataset, path = _dataset(home, dataset_manifest)
    if dataset["sha256"] != description["dataset"]["sha256"]:
        raise ExecutorError("the job was written for another dataset file")
    return dataset, path


def _split(manifest: dict) -> Split:
    return Split.from_dict({name: manifest["split"][name] for name in ("train", "val", "test")})


def job_description(code_manifest: dict, dataset_manifest: dict, *, lookback: int, horizon: int, seed: int,
                    epochs: int | None, gpu: bool, replace: dict | None = None, plan: dict | None = None) -> dict:
    """What `job.json` says: everything the remote script needs, and nothing it must guess.

    ``replace`` puts a study's own values in the place of the pinned ones, by name
    (`REPLACEABLE`); ``epochs`` set here wins over both. ``plan`` says which planned run
    of a study the job answers; the job does not read it.
    """
    unknown = sorted(set(replace or {}) - set(REPLACEABLE))
    if unknown:
        raise ExecutorError(f"not values of the pinned configuration that can be replaced: {', '.join(unknown)}")
    reference = {**code_manifest["reference_configuration"], **(replace or {})}
    epochs = reference["train_epochs"] if epochs is None else epochs
    if lookback != reference["seq_len"]:
        raise ExecutorError(f"the authors' configuration is for a look-back of {reference['seq_len']}")
    model = {name: reference[name] for name in _MODEL_FIELDS}
    model["pred_len"] = horizon
    return {
        **({"plan": plan} if plan is not None else {}),
        "cell": {"dataset": dataset_manifest["name"], "lookback": lookback, "horizon": horizon},
        "dataset": {"file": dataset_manifest["name"] + ".csv", "sha256": dataset_manifest["sha256"],
                    "rows": dataset_manifest["shape"]["rows"]},
        "split": _split(dataset_manifest).to_dict(), "lookback": lookback, "horizon": horizon,
        "seed": seed, "gpu": gpu, "model": model,
        "training": {"epochs": epochs, "batch_size": reference["batch_size"],
                     "learning_rate": reference["learning_rate"], "patience": reference["patience"]},
        "third_party": {"folder": code_manifest["name"], "repository": code_manifest["origin"]["repository"],
                        "commit": code_manifest["origin"]["commit"]},
    }


def patchtst_package(root: str | Path, home: str | Path, *, code_manifest: str | Path,
                     dataset_manifest: str | Path, lookback: int = 336, horizon: int = 96,
                     seed: int | None = None, epochs: int | None = None, gpu: bool = True,
                     timeout_s: int = 3 * 3600, download: third_party.Download | None = None,
                     replace: dict | None = None, plan: dict | None = None) -> JobSpec:
    """Write the code and data folders of the training job under ``root`` and describe the job."""
    root = Path(root)
    code, data = root / "code", root / "data"
    for folder in (code, data):
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
    manifest = third_party.load(code_manifest)
    dataset, dataset_path = _dataset(home, dataset_manifest)
    reference = manifest["reference_configuration"]
    description = job_description(
        manifest, dataset, lookback=lookback, horizon=horizon, gpu=gpu,
        seed=reference["random_seed"] if seed is None else seed, epochs=epochs, replace=replace, plan=plan)
    shutil.copyfile(_HERE / "jobs" / ENTRY, code / ENTRY)
    (code / "apdata").mkdir()
    (code / "apdata" / "__init__.py").write_text(
        '"""The loading, scaling and windowing code of audit.papers, copied unchanged."""\n',
        encoding="utf-8", newline="\n")
    # Copied alone into the job as `apdata/`: these two files import nothing of this package but each other.
    for name in ("windows.py", "ett.py"):
        shutil.copyfile(_HERE / "data" / name, code / "apdata" / name)
    third_party.unpack(code_manifest, home, code, download=download)
    shutil.copyfile(dataset_path, data / description["dataset"]["file"])
    if sha256_file(data / description["dataset"]["file"]) != dataset["sha256"]:
        raise ExecutorError("the copy of the dataset file does not have the hash of its manifest")
    (data / "job.json").write_text(json.dumps(description, indent=1, sort_keys=True), encoding="utf-8",
                                   newline="\n")
    return JobSpec(run_id=f"patchtst-{dataset['name'].lower()}-{lookback}-{horizon}-s{description['seed']}",
                   code_dir=str(code), entrypoint=ENTRY, code_sha256=sha256_tree(code, patterns=("**/*.py",)),
                   data_dir=str(data), expected_outputs=OUTPUTS, timeout_s=timeout_s, gpu=gpu)


def patchtst_check(returned_dir: str | Path, package_root: str | Path, home: str | Path, *,
                   dataset_manifest: str | Path) -> dict:
    """Check the returned predictions against the local windows and compute the metrics here.

    Raises ``ExecutorError`` when the job did not train on the windows cut here, or when
    the predictions have another shape or hold a value that is not a number.
    """
    return patchtst_return(returned_dir, package_root, home, dataset_manifest=dataset_manifest)["summary"]


def patchtst_return(returned_dir: str | Path, package_root: str | Path, home: str | Path, *,
                    dataset_manifest: str | Path) -> dict:
    """The checked return with its arrays, for `deeprun.record`: what `patchtst_check` says
    under ``summary``, and the series, the windows cut here, the targets and the predictions.

    Raises ``ExecutorError`` as `patchtst_check` does.
    """
    returned_dir = Path(returned_dir)
    description = json.loads((Path(package_root) / "data" / "job.json").read_text(encoding="utf-8"))
    dataset, dataset_path = dataset_of_job(home, dataset_manifest, description)
    _, values = load_ett(dataset_path)
    prepared = prepare(values, _split(dataset), description["lookback"], description["horizon"])
    origins = prepared.origins("test")
    inputs, targets = prepared.inputs(origins), prepared.targets(origins)
    try:
        returned = np.load(returned_dir / "predictions.npy", allow_pickle=False)
        log = json.loads((returned_dir / "train_log.json").read_text(encoding="utf-8"))
        machine = json.loads((returned_dir / "environment.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ExecutorError(f"the training job's outputs cannot be read: {error}") from error
    if not isinstance(log, dict) or not isinstance(machine, dict):
        raise ExecutorError("the training job's outputs cannot be read: its log or its environment is not an object")
    if log.get("test_inputs_sha256") != job_script.array_sha256(inputs):
        raise ExecutorError("the job's test windows are not the ones cut here from the same file")
    if returned.shape != targets.shape:
        raise ExecutorError(f"predictions of shape {returned.shape}, expected {targets.shape}")
    if not np.isfinite(returned).all():
        raise ExecutorError("the returned predictions hold NaN or infinity")
    epochs = log.get("epochs") or []
    summary = {
        "predictions_sha256": sha256_file(returned_dir / "predictions.npy"),
        "cell": description["cell"], "seed": description["seed"], "windows": int(targets.shape[0]),
        "mse": metrics.mse(targets, returned), "mae": metrics.mae(targets, returned),
        "repeat_mse": metrics.mse(targets, repeat_last(inputs, description["horizon"])),
        "epochs_asked": description["training"]["epochs"], "epochs_run": len(epochs),
        "best_epoch": log.get("best_epoch"), "best_val_loss": log.get("best_val_loss"),
        "stopped_early": bool(log.get("stopped_early")), "seconds": log.get("seconds"),
        "parameters": log.get("parameters"), "machine": machine,
        "deterministic": log.get("deterministic"),
    }
    return {"description": description, "values": values, "prepared": prepared, "origins": origins,
            "targets": targets, "predictions": returned, "log": log, "machine": machine, "summary": summary}


def _load_predictions(folder: str | Path, who: str) -> np.ndarray:
    """The ``predictions.npy`` in ``folder`` as float64; ``who`` names the run in the refusal."""
    try:
        return np.load(Path(folder) / "predictions.npy", allow_pickle=False).astype(np.float64)
    except (OSError, ValueError) as error:
        raise ExecutorError(f"the predictions of {who} cannot be read: {error}") from error


def _gap(one: np.ndarray, two: np.ndarray) -> dict:
    """How far apart two prediction arrays of the same shape are, element by element."""
    gap = np.abs(one - two)
    return {"identical": bool(not gap.any()), "max_abs_difference": float(gap.max()),
            "mean_abs_difference": float(gap.mean())}


def compare_returns(returned: dict[str, str | Path]) -> dict:
    """Differences between the predictions of the same job run in several places.

    ``returned`` maps a label to a folder holding ``predictions.npy``. The numbers are
    reported as they are: whether a difference is small enough is decided by a tolerance
    written in a protocol, not here.
    """
    arrays = {label: _load_predictions(folder, label) for label, folder in returned.items()}
    labels = sorted(arrays)
    if len(labels) < 2:
        raise ExecutorError("a comparison needs the predictions of at least two runs")
    pairs = []
    for index, first in enumerate(labels):
        for second in labels[index + 1:]:
            if arrays[first].shape != arrays[second].shape:
                raise ExecutorError(f"{first} and {second} have predictions of different shapes")
            pairs.append({"first": first, "second": second, **_gap(arrays[first], arrays[second]),
                          "mse_between": float(np.mean((arrays[first] - arrays[second]) ** 2))})
    return {"runs": labels, "pairs": pairs}


def _distance(first: dict, second: dict) -> dict:
    one = _load_predictions(first["folder"], f"{first['label']}, seed {first['seed']},")
    two = _load_predictions(second["folder"], f"{second['label']}, seed {second['seed']},")
    if one.shape != two.shape:
        raise ExecutorError(f"{first['label']} and {second['label']} have predictions of different shapes")
    return {"first": first["label"], "second": second["label"], **_gap(one, two),
            "machines": [first.get("machine") or {}, second.get("machine") or {}],
            "mse_difference": abs(first["mse"] - second["mse"]), "mae_difference": abs(first["mae"] - second["mae"])}


def _device(row: dict) -> tuple[str, str | None]:
    """The device a run trained on and its release of PyTorch: what "the same executor" has to share.

    A return with no device trained on the CPU (the job writes none there). A return with no
    release is one whose release is not known: None.
    """
    machine = row.get("machine") or {}
    release = machine.get("torch")
    return str(machine.get("device") or "cpu"), None if release is None else str(release)


def _same_device(first: dict, second: dict) -> bool:
    """Whether two runs are shown to share device and release: an unknown release shows nothing."""
    one, two = _device(first), _device(second)
    return one[1] is not None and one == two


def _spread(values: list[float]) -> dict:
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)), "min": float(np.min(values)),
            "max": float(np.max(values)), "range": float(np.max(values) - np.min(values))}


RULE_SEEDS = 5          # ADR-057: the spread is taken across at least this many seeds
RULE_METRICS = ("mse", "mae")


def _smaller(difference: float, spread: float) -> bool:
    """ADR-057: strictly smaller; a difference equal to the spread is not."""
    return bool(difference < spread)


def _agreement(pair: dict, twice: list[dict], seeds: list[dict]) -> dict:
    """ADR-057 for one pair of executors on one seed.

    They agree when every metric differs by less than its sample standard deviation across
    `RULE_SEEDS` seeds or more on one of the two, and that one, run twice on one seed on the
    same device and release, gave identical predictions. ``agree`` is None when what the rule
    needs was not measured.
    """
    said = {"rule": "ADR-057", "seed": pair["seed"], "first": pair["first"], "second": pair["second"]}
    reasons = []
    for executor in (pair["first"].rsplit("-", 1)[0], pair["second"].rsplit("-", 1)[0]):
        spread = next((row for row in seeds if row["executor"] == executor), None)
        if spread is None or spread["n"] < RULE_SEEDS:
            reasons.append(f"{executor} has fewer than five seeds")
            continue
        repeats = [row for row in twice if row["executor"] == executor and row["same_device"]]
        if not repeats:
            reasons.append(f"{executor} was not run twice on one seed, on the same device and release")
            continue
        if not all(row["identical"] for row in repeats):
            return {**said, "against": executor, "agree": False,
                    "reason": f"{executor} did not repeat itself: it agrees with no executor"}
        verdicts = {name: {"difference": pair[f"{name}_difference"], "spread": spread[name]["std"],
                           "smaller": _smaller(pair[f"{name}_difference"], spread[name]["std"])}
                    for name in RULE_METRICS}
        return {**said, "against": executor, "seeds": spread["n"], "metrics": verdicts,
                "agree": all(found["smaller"] for found in verdicts.values())}
    return {**said, "agree": None, "reason": "; ".join(reasons)}


def measurements(checked: list[dict]) -> dict:
    """The three measurements of ADR-041, from checked returns of the same job, and the rule of
    ADR-057 applied to them under ``agreement``. The three measurements themselves judge nothing.

    Each row is one checked return: ``label`` (`<where>-<device>-<attempt>`), ``seed``,
    ``mse``, ``mae``, ``folder`` (holding ``predictions.npy``), ``deterministic`` (what the
    job's log said of its mode) and ``machine``. A return that was not run in the
    deterministic mode is left out and named.

      same_executor_twice   attempts of one seed on one executor, each against the first, with
                            whether both ran on the same device and release of PyTorch
      across_seeds          the first attempt of every seed on one executor (two seeds or more)
      between_executors     the first attempts of one seed on two executors
      agreement             ADR-057 for each of those pairs: agree True, False, or None (not measured)
    """
    if not checked:
        raise ExecutorError("no checked return to measure")
    rows, left_out = [], []
    for row in checked:
        if (row.get("deterministic") or {}).get("use_deterministic_algorithms") is True:
            executor, attempt = row["label"].rsplit("-", 1)
            rows.append({**row, "executor": executor, "attempt": int(attempt)})
        else:
            left_out.append({"label": row["label"], "seed": row["seed"], "reason": "not run in the deterministic mode"})
    rows.sort(key=lambda row: (row["executor"], row["seed"], row["attempt"]))
    attempts: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        attempts.setdefault((row["executor"], row["seed"]), []).append(row)
    twice = [{"executor": executor, "seed": seed, **_distance(found[0], other),
              "same_device": _same_device(found[0], other)}
             for (executor, seed), found in attempts.items() for other in found[1:]]
    seeds = []
    for executor in sorted({executor for executor, _ in attempts}):
        firsts_of_executor = [found[0] for (name, _), found in attempts.items() if name == executor]
        if len(firsts_of_executor) > 1:
            seeds.append({"executor": executor, "seeds": [row["seed"] for row in firsts_of_executor], "n": len(firsts_of_executor),
                          "devices": sorted({_device(row)[0] for row in firsts_of_executor}),
                          "mse": _spread([row["mse"] for row in firsts_of_executor]),
                          "mae": _spread([row["mae"] for row in firsts_of_executor]),
                          "note": "the first attempt of each seed; std is the sample standard deviation"})
    between = []
    for seed in sorted({seed for _, seed in attempts}):
        firsts_of_seed = [found[0] for (_, value), found in attempts.items() if value == seed]
        for index, one in enumerate(firsts_of_seed):
            between += [{"seed": seed, **_distance(one, two)} for two in firsts_of_seed[index + 1:]]
    return {"same_executor_twice": twice, "across_seeds": seeds, "between_executors": between,
            "agreement": [_agreement(pair, twice, seeds) for pair in between],
            "left_out": left_out,
            "note": "the rule between executors is ADR-057 (a difference smaller than the sample standard "
                    "deviation across seeds); a reproduction is judged by the tolerance of its cell, not by this rule"}
