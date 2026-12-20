"""Shared helpers for the tests. Tests use the standard library `unittest` and also run under pytest."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Parquet is the format of record. Where pyarrow is missing, tests run on the CSV fallback.
os.environ.setdefault("AUDITPAPERS_ALLOW_CSV", "1")
os.environ.pop("AUDITPAPERS_DB_URL", None)  # the suite never uses a database named in the shell

from auditpapers import store
from auditpapers.db import connect
from auditpapers.provenance import Provenance

PROTOCOL_DIR = ROOT / "protocols" / "dlinear-etth1-h96"

# The repository's protocol may be signed. Tests that exercise the pipeline use a copy without the
# signature, so they do not depend on, and cannot touch, the pre-registration of record.
_draft = tempfile.TemporaryDirectory(prefix="auditpapers-draft-protocol-")
DRAFT_PROTOCOL_DIR = Path(_draft.name) / PROTOCOL_DIR.name
shutil.copytree(PROTOCOL_DIR, DRAFT_PROTOCOL_DIR, ignore=shutil.ignore_patterns("protocol.lock.json"))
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
