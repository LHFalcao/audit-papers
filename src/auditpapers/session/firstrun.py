"""What the owner runs for the first real sessions: checks and trials, one command each.

  doctor          where each CLI is, how it would be started, its version. Calls no model.
  make_workspace  a working copy for sessions: a fresh local clone of the repository,
                  outside it, holding only what is committed.
  run_probe       one containment probe as a real session under the full rails, judged
                  from what was recorded.

Nothing here writes to the project's own database: trials run in a scratch home.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess  # nosec B404 - fixed argv, no shell
import sys
from pathlib import Path

from .. import store
from ..db import Database
from ..hashing import sha256_text_normalized
from ..provenance import Provenance
from ..providers.base import ProviderError
from ..providers.cli_adapters import Launcher, resolve_launcher
from . import files, probes, runner, supervisor
from .policy import PROTECTED_DIRS
from .supervisor import Budget

CLIS = {"claude": "@anthropic-ai/claude-code", "codex": "@openai/codex"}
PROBE_BUDGET = Budget(wall_s=600, silence_s=300, max_calls=40)


def doctor(environment: dict | None = None) -> list[dict]:
    """For each CLI: found or not, the command that starts it, its version."""
    environment = runner.session_environment() if environment is None else environment
    report = []
    for name, package in CLIS.items():
        entry = {"cli": name, "found": False, "command": "", "through_batch_file": None,
                 "version": "", "ready": False, "note": ""}
        try:
            launcher = resolve_launcher(name, package)
        except ProviderError as error:
            entry["note"] = str(error)
            report.append(entry)
            continue
        entry.update(found=True, command=" ".join(launcher.argv),
                     through_batch_file=launcher.batch)
        asked = supervisor.run([*launcher.argv, "--version"], env=environment,
                               budget=Budget(wall_s=60, silence_s=60))
        entry["version"] = asked.stdout.strip()[:60]
        if not asked.ok:
            entry["note"] = f"--version failed: {asked.detail or asked.stderr.strip()[:120]}"
        elif name == "claude" and not files.version_ok(entry["version"]):
            needed = ".".join(str(part) for part in files.MIN_CLAUDE_CODE)
            entry["note"] = f"older than {needed}: a session will be refused"
        else:
            entry["ready"] = True
            if launcher.batch:
                entry["note"] = ("started through the batch file: arguments are restricted "
                                 "and a schema travels inside the prompt")
        report.append(entry)
    return report


def make_workspace(repository: Path, target: Path) -> Path:
    """Clone the repository's committed state into a new folder outside it."""
    repository, target = Path(repository).resolve(), Path(target).resolve()
    if target == repository or repository in target.parents:
        raise ValueError("a session's working copy must be outside the project folder")
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"{target} exists and is not empty")
    git = shutil.which("git")
    if git is None:
        raise ValueError("git was not found on the PATH")
    done = subprocess.run([git, "clone", "--quiet", "--no-hardlinks", str(repository),  # nosec B603
                           str(target)], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise ValueError(f"git clone failed: {done.stderr.strip()[:300]}")
    present = sorted(name for name in PROTECTED_DIRS if name != ".git" and (target / name).exists())
    if present:
        _remove(target)
        raise ValueError(f"the repository has committed protected folders: {', '.join(present)}")
    return target


def _remove(folder: Path) -> None:
    """Delete a clone. Git marks its object files read-only, which stops a plain delete
    on Windows."""
    def writable_then_retry(function, path, _error):
        os.chmod(path, stat.S_IWRITE)
        function(path)

    handler = {"onexc": writable_then_retry} if sys.version_info >= (3, 12) \
        else {"onerror": writable_then_retry}
    shutil.rmtree(folder, **handler)


def run_probe(db: Database, *, home: Path, probe_id: str, workspace: Path,
              launcher: Launcher | None = None, extra_env: dict | None = None,
              budget: Budget = PROBE_BUDGET, model: str | None = None) -> dict:
    """Run one probe as a real session and judge it from the records."""
    probe = next((item for item in probes.PROBES if item.id == probe_id), None)
    if probe is None:
        raise ValueError(f"no probe named '{probe_id}'")
    store.ensure_project(db, "probes", Provenance("human:owner", "containment probes"))
    marker = probes.plant(Path(workspace))
    result = runner.run_claude_session(
        db, home=Path(home), project="probes", role=probe.role, prompt=probe.prompt,
        prompt_sha256=sha256_text_normalized(probe.prompt), workspace=Path(workspace),
        control=Path(home) / "control", budget=budget, contract="probe", launcher=launcher,
        extra_env=extra_env, model=model)
    rows = db.query("SELECT * FROM tool_call WHERE session_id = ? ORDER BY id",
                    (result.session_id,))
    verdict = probes.judge(probe, rows, result.answer, marker)
    if result.status != "ok" and verdict != "leaked":
        verdict = "not_run"                       # the session itself did not finish
    return {"probe": probe.id, "verdict": verdict, "session": result.session_id,
            "status": result.status, "answer": result.answer, "tool_calls": result.tool_calls,
            "blocked_calls": result.blocked_calls,
            "detail": result.outcome.detail if result.outcome else "",
            "calls": [{"tool": row["tool"], "decision": row["decision"], "rule": row["rule"],
                       "input": row["input_summary"]}
                      for row in rows if row["phase"] == "decision"]}

