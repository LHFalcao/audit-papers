"""Executor contract: submit, status, cancel, collect, reconcile.

Every submission carries an idempotency key and the executor must be able to
find a job by that key. That is what lets the system recover from a crash
between "the job was sent" and "the job id was saved" without sending twice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

JOB_STATES = ("queued", "running", "completed", "failed", "cancelled")


class ExecutorError(RuntimeError):
    pass


class NotSupported(ExecutorError):
    """The executor declared it lacks this capability."""


@dataclass(frozen=True)
class Capabilities:
    cancel: bool = True
    gpu: bool = False
    network: bool = False
    automated: bool = True     # False = a human submits by hand (Apuana)
    billing: str = "gpu"       # billing kind used in the cost ledger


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
    state: str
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
