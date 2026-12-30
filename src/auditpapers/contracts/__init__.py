"""Data contracts.

Manifests, protocols and agent outputs are validated against JSON Schema files
(one format shared by data files, structured generation and MCP tool schemas).
Prediction tables are validated by explicit frame checks. A payload that fails raises
ContractError from `validate`, or is listed by `prediction_errors`; what happens next is the
caller's: a local or an agents' run writes the refused prediction table to quarantine
(`quarantine_payload`), a deep run refuses without writing it, and the router counts a model's
answer that fails as an attempt.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import pandas as pd
import yaml

from ..hashing import canonical_json, sha256_bytes

SCHEMA_DIR = Path(__file__).parent / "schemas"


class ContractError(ValueError):
    """The payload violates its contract."""

    def __init__(self, contract: str, errors: list[str]):
        self.contract = contract
        self.errors = errors
        super().__init__(f"{contract}: " + "; ".join(errors[:5]) + ("" if len(errors) <= 5 else " ..."))


@cache
def schema(name: str) -> dict:
    """The JSON Schema of a contract, read once from the schemas folder."""
    path = SCHEMA_DIR / f"{name}.schema.json"
    if not path.exists():
        raise KeyError(f"unknown contract: {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def errors_for(name: str, payload: Any) -> list[str]:
    """Every way the payload breaks the contract, one line each; empty when it holds."""
    validator = jsonschema.Draft7Validator(schema(name))
    found = []
    for error in sorted(validator.iter_errors(payload), key=lambda e: list(e.absolute_path)):
        where = "/".join(str(part) for part in error.absolute_path) or "<root>"
        found.append(f"{where}: {error.message}")
    return found


def validate(name: str, payload: Any) -> Any:
    """The payload itself if it holds the contract; ContractError listing the breaks if not."""
    found = errors_for(name, payload)
    if found:
        raise ContractError(name, found)
    return payload


def yaml_problem(error: yaml.YAMLError) -> str:
    """One line for a YAML syntax error: what the parser met and, when it says so, on which line."""
    said = [part for part in (getattr(error, "context", None), getattr(error, "problem", None)) if part]
    line = ": ".join(said) or (str(error).splitlines() or ["the file cannot be parsed"])[0]
    mark = getattr(error, "problem_mark", None)
    return f"{line} (line {mark.line + 1})" if mark is not None else line


def load_yaml(path: str | Path, contract: str) -> dict:
    """Read a YAML file and validate it. YAML is loaded with the safe loader.

    A file that is not YAML breaks its contract like any other: the syntax error is raised as
    ContractError (a ValueError), so a caller that refuses a bad file refuses this one too.
    """
    try:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ContractError(contract, [f"{Path(path).name} is not YAML: {yaml_problem(error)}"]) from error
    return validate(contract, payload)


# --- prediction tables -----------------------------------------------------

QUARANTINE_ROWS = 1000     # a refused prediction table is kept only up to this many rows
PREDICTION_COLUMNS = ["run_id", "model", "window_id", "t0", "step", "channel", "y_true", "y_pred"]


def prediction_errors(frame: pd.DataFrame, *, horizon: int | None = None) -> list[str]:
    """Every way a prediction table breaks its contract; empty when it holds."""
    found: list[str] = []
    missing = [c for c in PREDICTION_COLUMNS if c not in frame.columns]
    if missing:
        return [f"missing columns: {missing}"]
    if len(frame) == 0:
        return ["no rows"]
    for column in ("window_id", "t0", "step"):
        if not pd.api.types.is_integer_dtype(frame[column]):
            found.append(f"{column}: must be integer")
    for column in ("y_true", "y_pred"):
        if not pd.api.types.is_float_dtype(frame[column]):
            found.append(f"{column}: must be float")
        elif not np.isfinite(frame[column].to_numpy()).all():
            found.append(f"{column}: contains NaN or infinity")
    if frame[PREDICTION_COLUMNS].isna().any().any():
        found.append("null values present")
    if found:
        return found
    if (frame["step"] < 1).any():
        found.append("step: below 1 (steps start at 1)")
    if horizon is not None and (frame["step"] > horizon).any():
        found.append(f"step: exceeds horizon {horizon}")
    if (frame["t0"] < 0).any():
        found.append("t0: negative index")
    if frame["run_id"].nunique() != 1:
        found.append("run_id: one table holds exactly one run")
    if frame.duplicated(["window_id", "step", "channel"]).any():
        found.append("duplicate (window_id, step, channel) rows")
    per_window = frame.groupby("window_id")["t0"].nunique()
    if (per_window != 1).any():
        found.append("t0: a window has more than one forecast origin")
    if frame.groupby("t0")["window_id"].nunique().gt(1).any():
        found.append("more than one window for the same origin")
    if horizon is not None:
        expected = horizon * frame["channel"].nunique()
        if frame.groupby("window_id").size().ne(expected).any():
            found.append("incomplete horizon or channel grid")
    return found


# --- quarantine ------------------------------------------------------------

def quarantine_payload(directory: str | Path, contract: str, payload: Any, errors: list[str],
                       *, home: str | Path | None = None) -> dict:
    """Write a rejected payload to the quarantine directory. Returns the record to store.

    With ``home``, the record names the file by its path under the home, as every other artifact
    does: a full path would put the machine's folders, and the account's name, in the database.
    A prediction table is cut to its first QUARANTINE_ROWS rows; `payload_sha256` is the hash of
    the text written to the file, not of the table that was refused.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, pd.DataFrame):
        body = payload.head(QUARANTINE_ROWS).to_json(orient="records")
    else:
        try:
            body = canonical_json(payload)
        except (TypeError, ValueError):
            body = json.dumps(payload, default=str, sort_keys=True)
    digest = sha256_bytes(body.encode("utf-8"))
    target = directory / f"{contract}-{digest[:16]}.json"
    target.write_text(body, encoding="utf-8")
    return {
        "contract": contract,
        "errors_json": errors,
        "payload_uri": (target.relative_to(home) if home is not None else target).as_posix(),
        "payload_sha256": digest,
    }
