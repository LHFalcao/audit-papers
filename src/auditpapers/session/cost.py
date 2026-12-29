"""What the rails cost per tool call: the time the hook adds, measured.

Every tool call of a session waits for the hook, which is a new process each time. This
module starts the hook exactly as a session's settings do, many times, for three kinds
of call, and reports how long each took:

  project tool   allowed without a record: the fast path, no database
  allowed call   decided, then recorded in the database
  refused call   decided, recorded, refused

The measurement runs in a scratch home of its own, so it never touches the owner's
database. Its numbers hold for the machine it ran on and for nothing else.
"""

from __future__ import annotations

import json
import statistics
import subprocess  # nosec B404 - fixed argv, no shell
import tempfile
import time
from pathlib import Path

from .. import store
from ..db import connect
from ..provenance import Provenance
from . import files, hook, runner

# Kind of call: tool, input, and the exit code the hook must give for it.
KINDS = {
    "project tool": ("mcp__auditpapers__project_status", {}, hook.ALLOW),
    "allowed call": ("Read", {"file_path": "analyses/plan.md"}, hook.ALLOW),
    "refused call": ("WebFetch", {"url": "https://example.org"}, hook.BLOCK),
}


def measure(runs: int = 20, env: dict | None = None) -> list[dict]:
    """Start the PreToolUse hook `runs` times per kind of call. Times in milliseconds."""
    if runs < 1:
        raise ValueError("at least one run")
    if env is None:
        # What a real session's hook runs under: the allow-list, so that a database address
        # exported in the owner's shell does not send the hook to another database.
        env = runner.session_environment()
    with tempfile.TemporaryDirectory(prefix="auditpapers-hook-cost-") as scratch:
        base = Path(scratch).resolve()
        home, workspace = base / "home", base / "copy"
        home.mkdir()
        (workspace / "analyses").mkdir(parents=True)
        db = connect(f"sqlite:///{(home / 'auditpapers.sqlite').as_posix()}")
        store.ensure_project(db, "hook-cost", Provenance("human:owner", "hook cost measurement"))
        db.close()
        spec = files.SessionSpec(project="hook-cost", role="agent:programmer",
                                 session_id="ses_cost", workspace=workspace, home=home)
        pre_tool_use = files.settings(spec)["hooks"]["PreToolUse"]
        # The one matcher and its one hook: the command a session's harness starts.
        entry = pre_tool_use[0]["hooks"][0]
        argv = [entry["command"], *entry["args"]]
        results = []
        for kind, (tool, tool_input, expected) in KINDS.items():
            times, codes = [], set()
            for number in range(runs):
                event = json.dumps({"tool_name": tool, "tool_input": tool_input,
                                    "tool_use_id": f"{kind[:3]}_{number}"}).encode("utf-8")
                began = time.perf_counter()
                done = subprocess.run(argv, input=event, capture_output=True, env=env,  # nosec B603
                                      cwd=str(workspace), check=False)
                times.append((time.perf_counter() - began) * 1000)
                codes.add(done.returncode)
            ordered = sorted(times)
            results.append({
                "kind": kind, "runs": runs, "exit_codes": sorted(codes),
                # False: the hook did not decide as it must, and the times mean nothing.
                "as_expected": codes == {expected},
                "median_ms": statistics.median(ordered), "min_ms": ordered[0],
                "p95_ms": ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))],
                "max_ms": ordered[-1]})
        return results
