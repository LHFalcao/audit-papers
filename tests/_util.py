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
os.environ.pop("AUDITPAPERS_HUMAN", None)  # nor an actor named in the shell: the owner acts unless a test says who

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


PROVIDER_ADAPTERS = ("ClaudeCodeProvider", "CodexProvider", "AntigravityProvider")


def _refuse_real_providers() -> None:
    """Make the three real adapters of the command line fail any test that builds one.

    Done once, when this module is imported, so it holds for every test of the suite: each test
    module imports these helpers, directly or through another one (tests/test_hygiene.py checks
    that). A test that reaches a provider by mistake (an edit, a mutation check that flips a
    branch) starts no program of a vendor: building the adapter raises AssertionError. Under
    `CliRunner` that error is caught, so the command ends with exit code 1 and the error on the
    result: a test of a refusal checks the refusal's words, not only a non-zero exit. A test that
    scripts a provider puts its own stand-in over this one with `mock.patch.object(cli, ...)`, and
    the guard comes back when that patch ends.
    """
    from auditpapers import cli

    def never(*args, **kwargs):
        raise AssertionError("a real provider was about to be built in a test")

    for name in PROVIDER_ADAPTERS:
        setattr(cli, name, never)


_refuse_real_providers()
