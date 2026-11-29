"""Shared helpers for the tests. Tests use the standard library `unittest` and also run under pytest."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Parquet is the format of record. Where pyarrow is missing, tests run on the CSV fallback.
os.environ.setdefault("AUDITPAPERS_ALLOW_CSV", "1")

from auditpapers import store  # noqa: E402
from auditpapers.db import connect  # noqa: E402
from auditpapers.provenance import Provenance  # noqa: E402

PROTOCOL_DIR = ROOT / "protocols" / "dlinear-etth1-h96"
HUMAN = Provenance("human:owner", "tests")
SMOKE = {"lookback": 24, "horizon": 12, "max_epochs": 2, "seeds": [1, 2]}
BUNDLE = {"code": "c" * 64, "data": "d" * 64, "config": "f" * 64}
PROTOCOL_SHA = "9" * 64


def tool(run: str = "run_test", name: str = "tool:pilot") -> Provenance:
    return Provenance(name, "tests", run_ref=run)


def agent(role: str = "agent:programmer", run: str = "run_test") -> Provenance:
    return Provenance(role, "tests", run_ref=run)


def memory_db():
    return connect("sqlite:///:memory:")


def world():
    """A database with two projects."""
    db = memory_db()
    return db, store.ensure_project(db, "alpha", HUMAN), store.ensure_project(db, "beta", HUMAN)


def temp_home() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(prefix="auditpapers-test-")
