"""Local disposable container for light CPU tests and for generated code.

Isolation comes from the container flags, not from trust in the code:
no network, read-only root, all capabilities dropped, no privilege
escalation, unprivileged user, CPU / memory / pid / time limits, code and
data mounted read-only, one writable output directory and no environment
variables from the host (so no credentials). The output directory is a
folder of the host, or, for a job whose results travel on its standard
output (the job of an agent-written model, `agentrun.docker_runner`), a
folder in memory of a fixed size: then nothing the job writes reaches the
host's disk.

STATUS: the command builder is unit-tested. The escape tests in
tests/test_executors.py (DockerSandbox) run only where Docker and the
python:3.12-slim image are present; they ran on 2026-12-15. The folder in
memory was tried that day by hand with throwaway containers, not by a test:
its owner and mode, its size limit, and a job of an agent-written model.
Not handled: the host output folder of `LocalDockerExecutor` has no disk limit, and the job's
standard error is held whole in memory until the job ends.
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
_USER = _GROUP = 65534                # nobody: the user every container runs as

# The isolation every container of a job or a reading gets: no fetch of an image (a missing
# image is a failure, never a pull from a registry), no network, a read-only root, no
# capabilities, no privilege gain, the user `nobody`.
ISOLATION = [
    "--pull", "never",
    "--network", "none",
    "--read-only",
    "--cap-drop", "ALL",
    "--security-opt", "no-new-privileges",
    "--user", f"{_USER}:{_GROUP}",
]


def _bounded_stderr(text: str) -> str:
    if len(text) <= 20000:
        return text
    return text[:10000] + "\n[stderr truncated]\n" + text[-10000:]


def _text(said: bytes | str | None) -> str:
    """What a job wrote, as text: bytes that are not UTF-8 are replaced, never a reason to fail."""
    if isinstance(said, bytes):
        return said.decode("utf-8", "replace")
    return said or ""


def container_name(key: str) -> str:
    """The name of the container of a job, and of its work folder: a hash of the job's idempotency key."""
    return "ap-" + sha256_bytes(key.encode("utf-8"))


def _record_state(directory: Path, state: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False, encoding="utf-8") as handle:
        handle.write(state)
    os.replace(handle.name, directory / "STATE")


def build_command(spec: JobSpec, output_dir: str | Path, idempotency_key: str, *, image: str = DEFAULT_IMAGE,
                  python_entrypoint: bool = False, deadline_s: int | None = None,
                  interactive: bool = False, out_tmpfs_mb: int | None = None) -> list[str]:
    """The exact `docker run` argv. Pure function, so the isolation flags can be tested.

    ``python_entrypoint`` replaces the image's own entry point with `python`: needed for an
    image that starts another program by default (the project's image starts its CLI).
    ``deadline_s`` (refused without ``python_entrypoint``) puts the time limit inside the
    container: the entry point becomes `timeout`, which ends the job by itself, so that a job
    ends at its limit even when the process that started it is gone (seen on 2026-12-06:
    a submitter was killed and its container kept a processor busy).
    ``interactive`` keeps the container's standard input open (no terminal): the job of an
    agent-written model is sent its test inputs through it (`agentjob`). ``out_tmpfs_mb``
    puts /work/out in memory, at most that many megabytes, instead of mounting
    ``output_dir``: what the job writes there cannot fill the host's disk, and nothing the
    job leaves (a link, a FIFO, a file of its choice) is ever in a folder the host reads.
    The isolation flags are ``ISOLATION``, shared with the PDF reader (`pdf_reading.command`);
    the session container (`session/container.py`) builds its own.
    """
    if deadline_s and not python_entrypoint:
        raise ValueError("deadline_s needs python_entrypoint: the limit is the container's entry point")
    if out_tmpfs_mb:
        # Owned by the container's user: a folder that is not in the image is made root's, 0755.
        memory = (f"/work/out:rw,noexec,nosuid,size={int(out_tmpfs_mb)}m,"
                  f"uid={_USER},gid={_GROUP},mode=0700")
        out = ["--tmpfs", memory]
    else:
        out = ["--volume", f"{Path(output_dir).resolve().as_posix()}:/work/out:rw"]
    command = [
        "docker", "run",
        *(["--interactive"] if interactive else []),
        "--name", container_name(idempotency_key),
        "--label", f"{_LABEL}={idempotency_key}",
        *ISOLATION,
        "--pids-limit", "256",
        "--memory", f"{spec.memory_mb}m",
        "--memory-swap", f"{spec.memory_mb}m",
        "--cpus", str(spec.cpus),
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=256m",  # nosec B108 (container-only mount)
        "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--env", "HOME=/tmp",
        "--volume", f"{Path(spec.code_dir).resolve().as_posix()}:/work/code:ro",
        *out,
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


DOCKER_ASK_S = 60       # how long an order or a question to docker is waited for


def ask_docker(argv: list[str], *, text: bool = False):
    """Run one docker helper command with a limit. None when docker did not answer in time: a
    daemon that hangs must not hold the caller without end."""
    try:
        return subprocess.run(argv, capture_output=True, text=text, check=False,  # nosec B603 - fixed argv
                              timeout=DOCKER_ASK_S)
    except subprocess.TimeoutExpired:
        return None


class LocalDockerExecutor:
    name = NAME
    capabilities = Capabilities(cancel=True, gpu=False, network=False, automated=True, billing="gpu")

    def __init__(self, work_root: str | Path, image: str = DEFAULT_IMAGE):
        self.work_root = Path(work_root)
        self.image = image
        if shutil.which("docker") is None:
            raise ExecutorError("docker is not installed or not on PATH")

    def _dir(self, key: str) -> Path:
        directory = self.work_root / container_name(key)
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
            # Standard output is the job's to fill and nobody reads it: it is not held here.
            # Standard error is read whole into memory, then its head and its end are kept,
            # decoded whatever its bytes: a job that prints without end grows this process
            # (not drained as agentrun._converse drains it; a proposal).
            done = subprocess.run(  # nosec B603
                build_command(spec, out, idempotency_key, image=self.image),
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=spec.timeout_s, check=False,
            )
            if done.returncode != 0:
                state = "failed"
            (directory / "stderr.txt").write_text(_bounded_stderr(_text(done.stderr)), encoding="utf-8")
        except subprocess.TimeoutExpired as expired:
            killed = ask_docker(["docker", "kill", container_name(idempotency_key)])
            said = _bounded_stderr(_text(expired.stderr)) + f"\n[stopped after the {spec.timeout_s} s limit]\n"
            if killed is None or killed.returncode:
                said += "[the container could not be confirmed stopped]\n"
            (directory / "stderr.txt").write_text(said, encoding="utf-8")
            state = "failed"
        _record_state(directory, state)
        self._remove_container(idempotency_key)
        return idempotency_key

    @staticmethod
    def _remove_container(key: str) -> None:
        # --force also stops a container that is still running (a kill that was not answered).
        ask_docker(["docker", "rm", "--force", container_name(key)])

    def find(self, idempotency_key: str) -> str | None:
        return idempotency_key if self._dir(idempotency_key).is_dir() else None

    def status(self, job_id: str) -> JobStatus:
        directory = self._dir(job_id)
        if (directory / "CANCELLED").exists():
            return JobStatus(job_id, "cancelled")
        marker = directory / "STATE"
        if marker.exists():
            return JobStatus(job_id, marker.read_text(encoding="utf-8").strip())
        inspected = ask_docker(
            ["docker", "inspect", "--type", "container", "--format", "{{json .State}}", container_name(job_id)], text=True)
        if inspected is None or inspected.returncode:
            raise ExecutorError("cannot establish Docker job state; automatic resubmission is blocked")
        info = json.loads(inspected.stdout)
        if info["Status"] in {"exited", "dead"}:
            state = "completed" if info["Status"] == "exited" and info["ExitCode"] == 0 else "failed"
            _record_state(marker.parent, state)
            self._remove_container(job_id)
            return JobStatus(job_id, state)
        return JobStatus(job_id, "queued" if info["Status"] == "created" else "running")

    def cancel(self, job_id: str) -> None:
        stopped = ask_docker(["docker", "kill", container_name(job_id)])
        if stopped is None or stopped.returncode:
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
