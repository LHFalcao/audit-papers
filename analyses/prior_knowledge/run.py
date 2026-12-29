"""Exploratory runs for analyses/prior_knowledge/PLAN.md. Read the plan first.

Run from the repository root, with the dataset already fetched:

    uv run python analyses/prior_knowledge/run.py            # runs what is missing, then stops
    uv run python analyses/prior_knowledge/run.py --budget 480

It appends one JSON line per run to results.jsonl and skips runs that are already there,
so it can be interrupted and resumed. It never touches the database, the claims or the
registered report.
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from auditpapers import contracts, metrics, protocol  # noqa: E402
from auditpapers.data import fetch  # noqa: E402
from auditpapers.data.ett import load_ett  # noqa: E402
from auditpapers.data.windows import Split, prepare  # noqa: E402
from auditpapers.models.dlinear import DLinear  # noqa: E402
from auditpapers.models.naive import repeat_last  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE / "results.jsonl"
PROTOCOL_DIR = ROOT / "protocols" / "dlinear-etth1-h96"

LEARNING_RATES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
BATCH_SIZES = (16, 32, 64, 128)
SCHEDULES = {"constant": 1.0, "halve_each_epoch": 0.5}
GRID_SEEDS = (2021, 2022)
GRID_MAX_EPOCHS, GRID_PATIENCE = 20, 3


def fractions(n_rows: int, train: float, val: float) -> Split:
    # Floating-point products: 0.7 + 0.1 is 0.7999..., so 70/10/20 of 17,420 rows ends
    # validation at 13,935, not 13,936. data.windows.proportional_split is the exact version;
    # this one stays because the runs in results.jsonl were cut with it (section C of RESULTS.md).
    a, b = int(n_rows * train), int(n_rows * (train + val))
    return Split((0, a), (a, b), (b, n_rows))


def environment() -> dict:
    return {"system": platform.system(), "python": platform.python_version(), "numpy": np.__version__}


def train_and_score(prepared, *, seed, learning_rate, batch_size, lr_decay, max_epochs, patience, kernel) -> dict:
    origins = prepared.origins("test")
    x, y = prepared.inputs(origins), prepared.targets(origins)
    model = DLinear(prepared.lookback, prepared.horizon, kernel=kernel, seed=seed)
    started = time.time()
    history = model.fit(prepared, max_epochs=max_epochs, batch_size=batch_size, learning_rate=learning_rate,
                        patience=patience, seed=seed, lr_decay=lr_decay, drop_last=True)
    prediction = model.predict(x)
    return {"test_mse": metrics.mse(y, prediction), "test_mae": metrics.mae(y, prediction),
            "best_val_loss": history.best_val_loss, "best_epoch": history.best_epoch,
            "epochs_run": len(history.epochs), "stopped_early": history.stopped_early,
            "seconds": round(time.time() - started, 1)}


def planned(proto) -> list[dict]:
    training = proto.body["training"]
    kernel = proto.body["model"]["moving_average_kernel"]
    registered = {"learning_rate": training["learning_rate"], "batch_size": training["batch_size"], "lr_decay": 0.5,
                  "max_epochs": training["max_epochs"], "patience": training["early_stopping_patience"],
                  "kernel": kernel}
    jobs = [{"experiment": "A", "key": f"A/seed={seed}", "seed": seed, "split": "registered", **registered}
            for seed in proto.body["seeds"]]
    for rate, batch, (schedule, decay), seed in itertools.product(LEARNING_RATES, BATCH_SIZES, SCHEDULES.items(),
                                                                 GRID_SEEDS):
        jobs.append({"experiment": "B", "key": f"B/lr={rate:g}/batch={batch}/{schedule}/seed={seed}", "seed": seed,
                     "split": "registered", "learning_rate": rate, "batch_size": batch, "lr_decay": decay,
                     "schedule": schedule, "max_epochs": GRID_MAX_EPOCHS, "patience": GRID_PATIENCE,
                     "kernel": kernel})
    for name in ("registered", "70/10/20", "60/20/20", "80/10/10"):
        jobs.append({"experiment": "C", "key": f"C/{name}", "seed": 2021, "split": name, **registered})
    return jobs


def split_named(name: str, proto, n_rows: int) -> Split:
    if name == "registered":
        return proto.split
    train, val, _ = (float(part) / 100 for part in name.split("/"))
    return fractions(n_rows, train, val)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=float, default=float("inf"), help="stop starting new runs after this many seconds")
    parser.add_argument("--home", default=str(ROOT / "var"))
    args = parser.parse_args()

    proto = protocol.load(PROTOCOL_DIR)
    manifest = contracts.load_yaml(PROTOCOL_DIR / "dataset_manifest.yaml", "dataset_manifest")
    path = fetch.locate(args.home, manifest)
    if path is None:
        raise SystemExit("dataset not found: run `auditpapers data fetch` first")
    _, values = load_ett(path)

    done = set()
    if RESULTS.exists():
        done = {json.loads(line)["key"] for line in RESULTS.read_text(encoding="utf-8").splitlines() if line.strip()}
    jobs = [job for job in planned(proto) if job["key"] not in done]
    print(f"{len(done)} runs recorded, {len(jobs)} to go", flush=True)

    started = time.time()
    prepared_by_split: dict[str, object] = {}
    for job in jobs:
        if time.time() - started > args.budget:
            print("budget reached; run again to continue", flush=True)
            return
        if job["split"] not in prepared_by_split:
            split = split_named(job["split"], proto, len(values))
            prepared_by_split[job["split"]] = prepare(values, split, proto.lookback, proto.horizon)
        prepared = prepared_by_split[job["split"]]
        record = {**job, "environment": environment(), "dataset_sha256": manifest["sha256"],
                  "protocol_sha256": proto.sha256, "split_rows": prepared.split.to_dict()}
        if job["experiment"] == "C":
            origins = prepared.origins("test")
            x, y = prepared.inputs(origins), prepared.targets(origins)
            baseline = repeat_last(x, proto.horizon)
            record.update({"repeat_mse": metrics.mse(y, baseline), "repeat_mae": metrics.mae(y, baseline),
                           "test_windows": int(len(origins))})
        record.update(train_and_score(prepared, seed=job["seed"], learning_rate=job["learning_rate"],
                                      batch_size=job["batch_size"], lr_decay=job["lr_decay"],
                                      max_epochs=job["max_epochs"], patience=job["patience"], kernel=job["kernel"]))
        with RESULTS.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        print(f"{job['key']}: mse={record['test_mse']:.4f} mae={record['test_mae']:.4f} "
              f"val={record['best_val_loss']:.4f} epochs={record['epochs_run']} ({record['seconds']} s)", flush=True)
    print("all planned runs are recorded", flush=True)


if __name__ == "__main__":
    main()
