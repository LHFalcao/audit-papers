"""Executor contract: submit, find, status, cancel, collect.

Every submission carries an idempotency key and the executor must be able to
find a job by that key. That is what lets the system recover from a crash
between "the job was sent" and "the job id was saved" without sending twice.

Two rules shared by the executors that send files away and take files back:
`package_files` says what a package may take from a folder, `inside` says where a name
read from a return may lead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import Protocol

from ..session.policy import PROTECTED_DIRS, SECRET_NAMES


class ExecutorError(RuntimeError):
    pass


class NotSupported(ExecutorError):
    """The executor declared it lacks this capability."""


def package_files(folder: str | Path) -> list[Path]:
    """The files under ``folder`` that a package takes, in a fixed order. Refused otherwise.

    A package leaves this machine (a shared cluster, a dataset on Kaggle, a zip carried by
    hand), so the folder must hold the job and nothing beside it. Refused, naming what was
    found: a symbolic link (its target may be anywhere), a name that starts with a dot
    (`.env`, `.git/`), a folder the session policy protects (`private/`, `var/`, `notes/`)
    and a name it takes for a secret, at any depth and in any case. ``__pycache__``
    folders are left out silently: Python makes them, they are not part of the job. Nothing is written here.
    """
    folder = Path(folder)
    taken, refused = [], []
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if "__pycache__" in relative.parts:
            continue
        parts = [part.lower() for part in relative.parts]
        if path.is_symlink() or any(part.startswith(".") or part in PROTECTED_DIRS
                                    or any(fnmatch(part, pattern) for pattern in SECRET_NAMES) for part in parts):
            refused.append(relative.as_posix())
        elif path.is_file():
            taken.append(path)
    if refused:
        shown = ", ".join(refused[:8]) + (f" and {len(refused) - 8} more" if len(refused) > 8 else "")
        raise ExecutorError(f"{folder.name} holds what may not leave this machine in a package: {shown}. "
                            "Give a folder that holds the job's own files only")
    return taken


def inside(folder: str | Path, name: str) -> Path:
    """``folder / name`` for a name read from a return. Refused if it leads out or through a link.

    A returned folder, and the names its report gives, are written by someone else. A name
    that is absolute or climbs out with '..', or a path that is or passes through a symbolic
    link, would let a file of this machine stand for an output of the job. A name the system
    cannot look up (a NUL character, a part too long) is refused the same way, never raised
    as another error. Names in sub-folders are fine. Whether the file exists is for the
    caller to say.
    """
    folder, relative = Path(folder), Path(name)
    if not relative.parts or relative.anchor or ".." in relative.parts:
        raise ExecutorError(f"the return names a file outside itself: {name[:80]}")
    try:
        path = folder
        for part in relative.parts:
            path = path / part
            if path.is_symlink():
                raise ExecutorError(f"the return holds a link where a file of the job is expected: {name[:80]}")
        outside = folder.resolve() not in path.resolve().parents   # a Windows junction is no link and leads out
    except (OSError, ValueError) as error:
        raise ExecutorError(f"the return names what cannot be a file of the job: {name[:80]!r}") from error
    if outside:
        raise ExecutorError(f"the return names a file outside itself: {name[:80]}")
    return path


@dataclass(frozen=True)
class Capabilities:
    """What an executor declares about itself; only ``cancel`` is read (by FakeExecutor in tests)."""

    cancel: bool = True
    gpu: bool = False
    network: bool = False
    automated: bool = True     # False = a human submits by hand (Apuana)
    billing: str = "gpu"       # what kind of cost a job has (declared, not read)


@dataclass(frozen=True)
class JobSpec:
    run_id: str
    code_dir: str               # directory holding the entrypoint; mounted read-only
    entrypoint: str             # file name inside code_dir
    code_sha256: str
    data_dir: str | None = None  # mounted read-only
    expected_outputs: tuple[str, ...] = ()
    cpus: float = 1.0
    memory_mb: int = 2048
    timeout_s: int = 3600
    gpu: bool = False
    args: tuple[str, ...] = ()


@dataclass(frozen=True)
class JobStatus:
    job_id: str
    state: str                  # queued, running, completed, failed or cancelled
    detail: str = ""


@dataclass(frozen=True)
class Collected:
    name: str
    path: Path
    sha256: str
    bytes: int


class Executor(Protocol):
    name: str
    capabilities: Capabilities

    def submit(self, spec: JobSpec, idempotency_key: str) -> str: ...
    def find(self, idempotency_key: str) -> str | None: ...
    def status(self, job_id: str) -> JobStatus: ...
    def cancel(self, job_id: str) -> None: ...
    def collect(self, job_id: str, destination: Path) -> list[Collected]: ...


@dataclass
class FakeExecutor:
    """In-memory executor for tests. Can crash right after accepting a job."""

    name: str = "fake"
    capabilities: Capabilities = field(default_factory=Capabilities)
    crash_after_submit: bool = False
    outputs: dict = field(default_factory=dict)   # output name -> bytes
    jobs: dict = field(default_factory=dict)       # job id -> record
    submit_calls: int = 0

    def submit(self, spec: JobSpec, idempotency_key: str) -> str:
        self.submit_calls += 1
        for job_id, job in self.jobs.items():
            if job["key"] == idempotency_key:
                return job_id      # remote side de-duplicates by key
        job_id = f"job-{len(self.jobs) + 1}"
        self.jobs[job_id] = {"key": idempotency_key, "spec": spec, "state": "running"}
        if self.crash_after_submit:
            self.crash_after_submit = False
            raise ConnectionError("simulated crash after the job was accepted")
        return job_id

    def find(self, idempotency_key: str) -> str | None:
        for job_id, job in self.jobs.items():
            if job["key"] == idempotency_key:
                return job_id
        return None

    def status(self, job_id: str) -> JobStatus:
        return JobStatus(job_id, self.jobs[job_id]["state"])

    def finish(self, job_id: str, state: str = "completed") -> None:
        self.jobs[job_id]["state"] = state

    def cancel(self, job_id: str) -> None:
        if not self.capabilities.cancel:
            raise NotSupported("this executor cannot cancel jobs")
        self.jobs[job_id]["state"] = "cancelled"

    def collect(self, job_id: str, destination: Path) -> list[Collected]:
        from ..hashing import sha256_file

        destination.mkdir(parents=True, exist_ok=True)
        out = []
        for name, payload in self.outputs.items():
            path = destination / name
            path.write_bytes(payload)
            out.append(Collected(name, path, sha256_file(path), path.stat().st_size))
        return out
