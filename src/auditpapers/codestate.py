"""What code produced a result: commit, working-tree state and source-tree hash.

The tree hash (this package's .py, .sql and .json files) is recorded on every run, so a result is traceable even before
the first commit and a dirty working tree cannot hide behind a clean commit id.
Nothing that identifies the machine or its user is collected.
"""

from __future__ import annotations

import platform
import subprocess  # nosec B404 - fixed git commands, no shell
import sys
from pathlib import Path

import numpy
import pandas

from .hashing import sha256_tree

PACKAGE_DIR = Path(__file__).parent


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        done = subprocess.run(  # nosec B603 B607
            ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def code_state(repo_root: str | Path | None = None) -> dict:
    """``commit`` and ``dirty`` come from the git tree at ``repo_root`` (default: this checkout).

    ``tree_sha256`` is the hash of this package's .py, .sql and .json files, wherever ``repo_root``
    points. A status that cannot be read counts as dirty.
    """
    root = Path(repo_root) if repo_root else PACKAGE_DIR.parent.parent
    commit = _git(["rev-parse", "HEAD"], root)
    status = _git(["status", "--porcelain"], root)
    # A status that could not be read (a timeout, a lock) is not a clean tree: the state is unknown.
    dirty = commit is None or status is None or bool(status)
    return {"commit": commit, "dirty": dirty, "tree_sha256": sha256_tree(PACKAGE_DIR)}


def working_copy_sha256(workspace: str | Path) -> str:
    """The hash of the code of an agents' working copy: every .py file under ``workspace``.

    The one statement of what the approval of gate 2 covers. The request of the gate, the review
    of the code and the authorization of an execution all compare this value, so the code that
    runs is the code that was proposed, reviewed and approved.
    """
    return sha256_tree(workspace, patterns=("**/*.py",))


def _scipy() -> str | None:
    """The release of SciPy the statistical tests run on (ADR-042), or None where it cannot be imported."""
    try:
        import scipy
    except ImportError:
        return None
    return str(scipy.__version__)


def environment() -> dict:
    """Software versions, the operating system and the processor architecture. No host name, user name or path.

    Recorded with a run when it is made (the run row and its manifest file) and never computed again
    for a run that exists: a hash of a manifest is the hash of the file as it was written.
    """
    return {
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scipy": _scipy(),
        "system": platform.system(),
        "machine": platform.machine(),
    }
