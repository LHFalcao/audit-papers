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

import shutil
import subprocess  # nosec B404 - fixed argv, no shell
from pathlib import Path

from ..hashing import sha256_file
from .base import Capabilities, Collected, ExecutorError, JobSpec, JobStatus

NAME = "local-docker"
DEFAULT_IMAGE = "python:3.12-slim"
_LABEL = "auditpapers.key"


def _bounded_stderr(text: str) -> str:
    if len(text) <= 20000:
        return text
    return text[:10000] + "\n[stderr truncated]\n" + text[-10000:]


def build_command(spec: JobSpec, output_dir: str | Path, idempotency_key: str, *, image: str = DEFAULT_IMAGE) -> list[str]:
    """The exact `docker run` argv. Pure function, so the isolation flags can be tested."""
    command = [
        "docker", "run", "--rm",
        "--name", f"ap-{idempotency_key[:24]}",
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
        return self.work_root / key[:32]

    def submit(self, spec: JobSpec, idempotency_key: str) -> str:
        """Runs synchronously with a hard timeout. The job id is the idempotency key."""
        existing = self.find(idempotency_key)
        if existing:
            return existing
        out = self._dir(idempotency_key) / "out"
        out.mkdir(parents=True, exist_ok=True)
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
            subprocess.run(["docker", "kill", f"ap-{idempotency_key[:24]}"], capture_output=True, check=False)  # nosec B603 B607
            captured = expired.stderr or ""
            if isinstance(captured, bytes):
                captured = captured.decode("utf-8", "replace")
            (self._dir(idempotency_key) / "stderr.txt").write_text(
                _bounded_stderr(captured) + f"\n[stopped after the {spec.timeout_s} s limit]\n", encoding="utf-8")
            state = "failed"
        (self._dir(idempotency_key) / "STATE").write_text(state, encoding="utf-8")
        return idempotency_key

    def find(self, idempotency_key: str) -> str | None:
        return idempotency_key if (self._dir(idempotency_key) / "STATE").exists() else None

    def status(self, job_id: str) -> JobStatus:
        marker = self._dir(job_id) / "STATE"
        return JobStatus(job_id, marker.read_text(encoding="utf-8").strip() if marker.exists() else "running")

    def cancel(self, job_id: str) -> None:
        subprocess.run(["docker", "kill", f"ap-{job_id[:24]}"], capture_output=True, check=False)  # nosec B603 B607
        (self._dir(job_id) / "STATE").write_text("cancelled", encoding="utf-8")

    def collect(self, job_id: str, destination: Path) -> list[Collected]:
        destination.mkdir(parents=True, exist_ok=True)
        collected = []
        for path in sorted((self._dir(job_id) / "out").glob("*")):
            if path.is_file():
                target = destination / path.name
                shutil.copyfile(path, target)
                collected.append(Collected(path.name, target, sha256_file(target), target.stat().st_size))
        return collected
