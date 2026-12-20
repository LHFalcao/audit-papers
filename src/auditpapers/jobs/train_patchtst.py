"""Train the official PatchTST on one cell and write its test predictions. Runs remotely.

This file is copied into a job and stands alone there: it imports nothing from
audit.papers. Beside it the job holds `apdata/` (the project's own, framework-free loading,
scaling and windowing code, copied unchanged) and the authors' model code at a pinned
commit. The data folder holds the dataset file as published and `job.json`.

What is the authors' and what is not. The model is theirs, built with the configuration
of their script for this cell. The loop below is ours, written after reading theirs at the
pinned commit: Adam, mean squared error, shuffled batches with the last incomplete one
dropped, the learning rate kept for four epochs and then multiplied by 0.9 at each epoch
(their `type3`), the weights of the best validation epoch kept. It differs where theirs
would not suit an audit: validation uses every window, in order (theirs shuffles and
drops the last batch); the predictions cover every test window (2,785 at horizon 96 on
ETTh1), where their test loader drops the last incomplete batch, so a test number of
theirs is computed on fewer windows than one from this job; nothing is computed on the
test targets during training (theirs prints a test loss at each epoch); the windows come
from this project's code.

The job computes no metric on the test set. It writes predictions; the metrics are
computed where the job was sent from.

It trains in PyTorch's deterministic mode (`torch.use_deterministic_algorithms(True)`,
without `warn_only`: an operation with no deterministic implementation stops the job) and
the log says so. The mode is for one machine, one device and one release of PyTorch: its
documentation promises nothing across releases or platforms, nor between CPU and GPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

OUTPUTS = ("predictions.npy", "train_log.json", "environment.json")


def file_sha256(path: Path) -> str:
    found = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            found.update(block)
    return found.hexdigest()


def array_sha256(array: np.ndarray) -> str:
    """Hash of the values as binary64 in row order: the same here and where the job came from."""
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()


def windows(job: dict, data_dir: Path, code_dir: Path) -> dict:
    """Load the dataset as published, check its hash, scale on the training rows, cut the windows."""
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    from apdata.ett import load_ett
    from apdata.windows import Split, prepare

    path = data_dir / job["dataset"]["file"]
    if file_sha256(path) != job["dataset"]["sha256"]:
        raise SystemExit("the dataset file is not the one the job was written for")
    _, values = load_ett(path)
    if len(values) != job["dataset"]["rows"]:
        raise SystemExit(f"the dataset has {len(values)} rows, the job expects {job['dataset']['rows']}")
    prepared = prepare(values, Split.from_dict(job["split"]), job["lookback"], job["horizon"])
    found = {}
    for segment in ("train", "val", "test"):
        origins = prepared.origins(segment)
        if len(origins) == 0:
            raise SystemExit(f"the {segment} range holds no complete window")
        found["x_" + segment] = prepared.inputs(origins)
        if segment != "test":
            found["y_" + segment] = prepared.targets(origins)
    found["test_inputs_sha256"] = array_sha256(found["x_test"])
    return found


def learning_rate(base: float, finished_epochs: int) -> float:
    """The rate for the epoch after ``finished_epochs``: the base up to the fourth epoch, then 0.9 times at each."""
    return base if finished_epochs < 3 else base * 0.9 ** (finished_epochs - 3)


def machine() -> dict:
    import pandas
    import torch

    found = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pandas.__version__,
             "torch": torch.__version__, "cuda": bool(torch.cuda.is_available()), "device": None}
    if found["cuda"]:
        found["device"] = torch.cuda.get_device_name(0)
        found["cudnn"] = torch.backends.cudnn.version()
    return found


def before_torch() -> None:
    """What must be in the environment before PyTorch starts CUDA.

    Releases of PyTorch before the current one asked for this cuBLAS setting in the
    deterministic mode on a GPU, and stopped without it; the documentation of 2.15 no
    longer names it. It is set for the releases that still ask; a value already there is kept.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def deterministic(torch) -> dict:
    """Turn PyTorch's deterministic mode on and say what was set. The job stops if it did not turn on."""
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if not torch.are_deterministic_algorithms_enabled():
        raise SystemExit("PyTorch's deterministic mode did not turn on")
    return {"use_deterministic_algorithms": True, "warn_only": False,
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def train(job: dict, arrays: dict, code_dir: Path) -> tuple[np.ndarray, dict]:
    """Train and return the test predictions and the log. Imports torch and the authors' model."""
    before_torch()
    import torch
    from torch import nn

    mode = deterministic(torch)

    sys.path.insert(0, str(code_dir / job["third_party"]["folder"]))
    from models.PatchTST import Model

    seed, settings = int(job["seed"]), job["training"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if job["gpu"] and not torch.cuda.is_available():
        raise SystemExit("the job asks for a GPU and this machine has none")
    device = torch.device("cuda" if job["gpu"] else "cpu")
    if job["gpu"]:
        torch.cuda.manual_seed_all(seed)

    def tensor(array: np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).to(device)

    x_train, y_train = tensor(arrays["x_train"]), tensor(arrays["y_train"])
    x_val, y_val = tensor(arrays["x_val"]), tensor(arrays["y_val"])
    x_test = tensor(arrays["x_test"])
    model = Model(SimpleNamespace(**job["model"])).float().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    loss_fn = nn.MSELoss()
    batch, steps = int(settings["batch_size"]), len(x_train) // int(settings["batch_size"])
    if steps == 0:
        raise SystemExit("fewer training windows than one batch")
    shuffle = torch.Generator()
    shuffle.manual_seed(seed)

    def forward_all(inputs) -> torch.Tensor:
        model.eval()
        parts = []
        with torch.no_grad():
            for start in range(0, len(inputs), 512):
                parts.append(model(inputs[start:start + 512]))
        return torch.cat(parts)

    log = {"epochs": [], "best_epoch": None, "best_val_loss": None, "stopped_early": False,
           "steps_per_epoch": steps, "parameters": sum(p.numel() for p in model.parameters()),
           "windows": {"train": len(x_train), "val": len(x_val), "test": len(x_test)},
           "test_inputs_sha256": arrays["test_inputs_sha256"], "seed": seed, "deterministic": mode}
    best_state, waited, began = None, 0, time.time()
    for epoch in range(1, int(settings["epochs"]) + 1):
        epoch_began, total = time.time(), 0.0
        rate = optimizer.param_groups[0]["lr"]
        model.train()
        order = torch.randperm(len(x_train), generator=shuffle).to(device)
        for step in range(steps):
            index = order[step * batch:(step + 1) * batch]
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[index]), y_train[index])
            if not torch.isfinite(loss):
                raise SystemExit(f"the training loss is not finite at epoch {epoch}, step {step}")
            loss.backward()
            optimizer.step()
            total += float(loss.item())
        val_loss = float(loss_fn(forward_all(x_val), y_val).item())
        log["epochs"].append({"epoch": epoch, "train_loss": total / steps, "val_loss": val_loss,
                              "learning_rate": rate, "seconds": round(time.time() - epoch_began, 3)})
        print(f"epoch {epoch}: train {total / steps:.6f}  val {val_loss:.6f}  lr {rate:.3e}", flush=True)
        if log["best_val_loss"] is None or val_loss < log["best_val_loss"]:
            log["best_val_loss"], log["best_epoch"], waited = val_loss, epoch, 0
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        else:
            waited += 1
            if waited >= int(settings["patience"]):
                log["stopped_early"] = True
                break
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(settings["learning_rate"], epoch)
    model.load_state_dict(best_state)
    predictions = forward_all(x_test).cpu().numpy().astype(np.float32)
    expected = (len(x_test), int(job["horizon"]), x_test.shape[2])
    if predictions.shape != expected:
        raise SystemExit(f"predictions of shape {predictions.shape}, expected {expected}")
    if not np.isfinite(predictions).all():
        raise SystemExit("the predictions hold NaN or infinity")
    log["seconds"] = round(time.time() - began, 3)
    return predictions, log


def main() -> None:
    code_dir = Path(os.environ["AP_CODE_DIR"])
    data_dir = Path(os.environ["AP_DATA_DIR"])
    out_dir = Path(os.environ.get("AP_OUT_DIR", "."))
    job = json.loads((data_dir / "job.json").read_text(encoding="utf-8"))
    arrays = windows(job, data_dir, code_dir)
    predictions, log = train(job, arrays, code_dir)
    np.save(out_dir / "predictions.npy", predictions, allow_pickle=False)
    (out_dir / "train_log.json").write_text(json.dumps(log, sort_keys=True), encoding="utf-8")
    (out_dir / "environment.json").write_text(json.dumps(machine(), sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
