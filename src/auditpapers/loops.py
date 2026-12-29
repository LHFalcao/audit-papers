"""Loop contracts: a cycle that repeats until code says it is done, inside fixed limits.

Agents will work in cycles: write, check, fix, check again. A cycle left to itself has
two failures. It can run for ever. And, in a reproduction, it can keep changing things
until the number lands inside the tolerance, which is fitting the result to the target
and not reproducing it. A loop contract closes both:

  done          decided by code (a judge), never by the agent that did the work;
  boundaries    files that may not change while the loop runs: the protocol and its
                tolerance, the tests, the metric code, the data. They are hashed before
                the first attempt and after every attempt; a change ends the loop at
                once, before the judge is asked, because a verdict reached by moving
                the target is worth nothing;
  cap           a number of attempts. Reaching it does not fail quietly: the loop ends
                as "escalated", for the owner;
  fresh judge   the judge sees the result of the attempt and nothing else: not the
                earlier attempts, not its own earlier verdicts;
  the count     how many attempts it took is part of the outcome and goes into the
                audit log, so that a result can be reported with it.

The loop does not call a model. `step` does the work of one attempt (it may dispatch an
agent, with this loop's cycle id and the attempt number) and `judge` checks it.

STATUS: tested by tests/test_loops.py; nothing in the program runs a loop yet.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

from . import audit
from .db import Database
from .hashing import sha256_file, sha256_json
from .ids import new_id

ACTOR = "tool:loop"


@dataclass(frozen=True)
class LoopContract:
    name: str
    done: str                       # what "done" means, in words; the judge is the code for it
    boundaries: tuple               # files or folders, relative to the root, that may not change
    max_attempts: int

    def __post_init__(self):
        if not self.name.strip() or not self.done.strip():
            raise ValueError("a loop contract needs a name and a statement of what done means")
        if self.max_attempts < 1:
            raise ValueError("a loop needs room for at least one attempt")
        if isinstance(self.boundaries, str):
            # A string is a sequence of characters: each would pass as a path and guard nothing.
            raise TypeError(f"boundaries are a tuple of paths, not one string: {self.boundaries!r}")
        if not self.boundaries:
            raise ValueError("a loop with no boundary can move its own target: name what "
                             "must not change")
        for path in self.boundaries:
            # Checked as a POSIX path and as a Windows path, whatever the machine: "/etc" is
            # not absolute for Windows, and yet it leaves the root there.
            for flavour in (PurePosixPath, PureWindowsPath):
                shaped = flavour(path)
                if not path or shaped.anchor or ".." in shaped.parts:
                    raise ValueError(f"a boundary is a path inside the root: {path!r}")

    @property
    def sha256(self) -> str:
        return sha256_json({"name": self.name, "done": self.done,
                            "boundaries": sorted(self.boundaries),
                            "max_attempts": self.max_attempts})


@dataclass(frozen=True)
class Verdict:
    done: bool
    reason: str = ""


@dataclass(frozen=True)
class LoopResult:
    cycle: str
    status: str                 # done, escalated, boundary_violated, failed
    attempts: int
    reason: str = ""
    changed: tuple = ()         # boundary files that changed, when that ended the loop
    results: tuple = field(default=(), compare=False)

    @property
    def ok(self) -> bool:
        return self.status == "done"


def snapshot(root: Path, boundaries) -> dict:
    """Hash of every file under the boundaries. A boundary that does not exist is empty."""
    root, found = Path(root), {}
    for boundary in boundaries:
        place = root / boundary
        members = [place] if place.is_file() else sorted(p for p in place.rglob("*") if p.is_file())
        for member in members:
            found[member.relative_to(root).as_posix()] = sha256_file(member)
    return found


def changes(before: dict, after: dict) -> tuple:
    """Paths added, removed or modified between two snapshots."""
    return tuple(sorted(path for path in set(before) | set(after)
                        if before.get(path) != after.get(path)))


def run(contract: LoopContract, *, db: Database, project_id: str, root: Path,
        step: Callable[[int, str], object], judge: Callable[[object], Verdict]) -> LoopResult:
    """Run the loop. `step(attempt_no, cycle)` does one attempt; `judge(result)` checks it."""
    cycle = new_id("cyc")
    before = snapshot(root, contract.boundaries)

    def finish(status: str, attempts: int, reason: str = "", changed=(), results=()) -> LoopResult:
        audit.append(db, actor=ACTOR, action=f"loop:{status}", subject_type="loop",
                     subject_id=cycle, project_id=project_id,
                     details={"contract": contract.name, "contract_sha256": contract.sha256,
                              "attempts": attempts, "max_attempts": contract.max_attempts,
                              "reason": audit.as_words(reason), "changed": list(changed)[:20],
                              "boundary_files": len(before)})
        return LoopResult(cycle, status, attempts, reason, tuple(changed), tuple(results))

    audit.append(db, actor=ACTOR, action="loop:started", subject_type="loop", subject_id=cycle,
                 project_id=project_id,
                 details={"contract": contract.name, "contract_sha256": contract.sha256,
                          "boundaries": sorted(contract.boundaries), "boundary_files": len(before)})
    results, reason = [], ""
    for attempt in range(1, contract.max_attempts + 1):
        try:
            result = step(attempt, cycle)
        except Exception as error:  # noqa: BLE001 - an attempt that breaks ends the loop, on record
            return finish("failed", attempt, f"{type(error).__name__}: {error}", results=results)
        results.append(result)
        changed = changes(before, snapshot(root, contract.boundaries))
        if changed:
            return finish("boundary_violated", attempt,
                          "files that must not change were changed during the loop",
                          changed, results)
        try:
            verdict = judge(result)                  # sees this result only
        except Exception as error:  # noqa: BLE001 - a judge that breaks cannot say "done"
            return finish("failed", attempt, f"judge: {type(error).__name__}: {error}",
                          results=results)
        reason = verdict.reason
        if verdict.done:
            return finish("done", attempt, reason, results=results)
    return finish("escalated", contract.max_attempts,
                  f"not done after {contract.max_attempts} attempt(s): {reason}", results=results)
