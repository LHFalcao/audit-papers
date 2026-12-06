"""Local disposable container for light CPU tests and for generated code.

Isolation comes from the container flags, not from trust in the code:
no network, read-only root, all capabilities dropped, no privilege
escalation, unprivileged user, CPU / memory / pid / time limits, code and
data mounted read-only, one writable output directory and no environment
variables from the host (so no credentials).

STATUS: the command builder is unit-tested. The container itself was not run
in the session that created this file (no Docker there); the escape tests in
tests/test_sandbox_docker.py run only where Docker is available.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess  # nosec B404 - fixed argv, no shell
import tempfile
from pathlib import Path

from ..hashing import sha256_bytes, sha256_file
from .base import Capabilities, Collected, ExecutorError, JobSpec, JobStatus

NAME = "local-docker"
DEFAULT_IMAGE = "python:3.12-slim"
_LABEL = "auditpapers.key"


def _bounded_stderr(text: str) -> str:
    if len(text) <= 20000:
        return text
    return text[:10000] + "\n[stderr truncated]\n" + text[-10000:]


def _name(key: str) -> str:
    return "ap-" + sha256_bytes(key.encode("utf-8"))


def _record_state(directory: Path, state: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False, encoding="utf-8") as handle:
        handle.write(state)
    os.replace(handle.name, directory / "STATE")


def build_command(spec: JobSpec, output_dir: str | Path, idempotency_key: str, *, image: str = DEFAULT_IMAGE,
                  python_entrypoint: bool = False, deadline_s: int | None = None) -> list[str]:
    """The exact `docker run` argv. Pure function, so the isolation flags can be tested.

    ``python_entrypoint`` replaces the image's own entry point with `python`: needed for an
    image that starts another program by default (the project's image starts its CLI).
    ``deadline_s`` (with ``python_entrypoint``) puts the time limit inside the container:
    the entry point becomes `timeout`, which ends the job by itself, so that a job does
    not outlive its limit when the process that started it is gone (seen on 2026-12-06:
    a submitter was killed and its container kept a processor busy).
    """
    command = [
        "docker", "run",
        "--name", _name(idempotency_key),
        "--label", f"{_LABEL}={idempotency_key}",
        "--network", "none",
        "--read-only",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--user", "65534:65534",
        "--pids-limit", "256",
        "--memory", f"{spec.memory_mb}m",
        "--memory-swap", f"{spec.memory_mb}m",
        "--cpus", str(spec.cpus),
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=256m",  # nosec B108 (container-only mount)
        "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--env", "HOME=/tmp",
        "--volume", f"{Path(spec.code_dir).resolve().as_posix()}:/work/code:ro",
        "--volume", f"{Path(output_dir).resolve().as_posix()}:/work/out:rw",
        "--workdir", "/work/out",
    ]
    if spec.data_dir:
        command += ["--volume", f"{Path(spec.data_dir).resolve().as_posix()}:/work/data:ro"]
    if python_entrypoint and deadline_s:
        command += ["--entrypoint", "timeout", image, "--kill-after=10", str(int(deadline_s)),
                    "python", f"/work/code/{spec.entrypoint}", *spec.args]
    elif python_entrypoint:
        command += ["--entrypoint", "python", image, f"/work/code/{spec.entrypoint}", *spec.args]
    else:
        command += [image, "python", f"/work/code/{spec.entrypoint}", *spec.args]
    return command


class LocalDockerExecutor:
    name = NAME
    capabilities = Capabilities(cancel=True, gpu=False, network=False, automated=True, billing="gpu")

    def __init__(self, work_root: str | Path, image: str = DEFAULT_IMAGE):
        self.work_root = Path(work_root)
        self.image = image
        if shutil.which("docker") is None:
            raise ExecutorError("docker is not installed or not on PATH")

    def _dir(self, key: str) -> Path:
        directory = self.work_root / _name(key)
        # Pre-migration jobs used the first 32 characters of their key.
        prefix = key[:32]
        if not directory.exists() and re.fullmatch(r"[a-zA-Z0-9_-]+", prefix):
            legacy = self.work_root / prefix
            if (legacy / "STATE").is_file():
                return legacy
        return directory

    def submit(self, spec: JobSpec, idempotency_key: str) -> str:
        """Runs synchronously with a hard timeout. The job id is the idempotency key."""
        existing = self.find(idempotency_key)
        if existing:
            return existing
        directory = self._dir(idempotency_key)
        self.work_root.mkdir(parents=True, exist_ok=True)
        try:
            directory.mkdir(mode=0o700)
        except FileExistsError:
            return idempotency_key
        out = directory / "out"
        out.mkdir()
        if os.name == "posix":
            # Only the isolated output mount is shared with the container UID. Its parent is private.
            out.chmod(0o777)  # nosec B103
        state = "completed"
        try:
            done = subprocess.run(  # nosec B603
                build_command(spec, out, idempotency_key, image=self.image),
                capture_output=True, text=True, timeout=spec.timeout_s, check=False,
            )
            if done.returncode != 0:
                state = "failed"
            (self._dir(idempotency_key) / "stderr.txt").write_text(_bounded_stderr(done.stderr), encoding="utf-8")
        except subprocess.TimeoutExpired as expired:
            subprocess.run(["docker", "kill", _name(idempotency_key)], capture_output=True, check=False)  # nosec B603 B607
            captured = expired.stderr or ""
            if isinstance(captured, bytes):
                captured = captured.decode("utf-8", "replace")
            (self._dir(idempotency_key) / "stderr.txt").write_text(
                _bounded_stderr(captured) + f"\n[stopped after the {spec.timeout_s} s limit]\n", encoding="utf-8")
            state = "failed"
        _record_state(directory, state)
        self._remove_container(idempotency_key)
        return idempotency_key

    @staticmethod
    def _remove_container(key: str) -> None:
        subprocess.run(["docker", "rm", _name(key)], capture_output=True, check=False)  # nosec B603 B607

    def find(self, idempotency_key: str) -> str | None:
        return idempotency_key if self._dir(idempotency_key).is_dir() else None

    def status(self, job_id: str) -> JobStatus:
        directory = self._dir(job_id)
        if (directory / "CANCELLED").exists():
            return JobStatus(job_id, "cancelled")
        marker = directory / "STATE"
        if marker.exists():
            return JobStatus(job_id, marker.read_text(encoding="utf-8").strip())
        inspected = subprocess.run(  # nosec B603 B607
            ["docker", "inspect", "--type", "container", "--format", "{{json .State}}", _name(job_id)],
            capture_output=True, text=True, check=False,
        )
        if inspected.returncode:
            raise ExecutorError("cannot establish Docker job state; automatic resubmission is blocked")
        info = json.loads(inspected.stdout)
        if info["Status"] in {"exited", "dead"}:
            state = "completed" if info["Status"] == "exited" and info["ExitCode"] == 0 else "failed"
            _record_state(marker.parent, state)
            self._remove_container(job_id)
            return JobStatus(job_id, state)
        return JobStatus(job_id, "queued" if info["Status"] == "created" else "running")

    def cancel(self, job_id: str) -> None:
        stopped = subprocess.run(["docker", "kill", _name(job_id)], capture_output=True, check=False)  # nosec B603 B607
        if stopped.returncode:
            raise ExecutorError("could not confirm Docker cancellation")
        # The submitter may still record the exit code from the same successful kill.
        (self._dir(job_id) / "CANCELLED").touch()
        self._remove_container(job_id)

    def collect(self, job_id: str, destination: Path) -> list[Collected]:
        destination.mkdir(parents=True, exist_ok=True)
        collected = []
        for path in sorted((self._dir(job_id) / "out").glob("*")):
            if path.is_symlink():
                raise ExecutorError("refusing a symbolic link in job output")
            if path.is_file():
                target = destination / path.name
                shutil.copyfile(path, target)
                collected.append(Collected(path.name, target, sha256_file(target), target.stat().st_size))
        return collected
