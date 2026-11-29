"""Kaggle executor (first remote destination, by default).

STATUS: NOT VERIFIED. This adapter was written against the documented Kaggle
CLI (`kaggle kernels push | status | output`) but was not executed in the
session that created it: no network and no credentials there. Treat every
line as a draft until tests/test_executor_contract.py passes against a real
account with a minimal-scope credential.

Credentials: the Kaggle token lives in a dedicated directory outside the
repository, pointed to by KAGGLE_CONFIG_DIR, and is passed only to this
process. Agents never see it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess  # nosec B404 - fixed argv, no shell
from pathlib import Path

from ..hashing import sha256_file
from .base import Capabilities, Collected, ExecutorError, JobSpec, JobStatus, NotSupported

NAME = "kaggle"


class KaggleExecutor:
    name = NAME
    # The public CLI has no documented way to stop a running kernel.
    capabilities = Capabilities(cancel=False, gpu=True, network=True, automated=True, billing="gpu")

    def __init__(self, username: str, work_root: str | Path, config_dir: str | Path):
        if shutil.which("kaggle") is None:
            raise ExecutorError("the kaggle CLI is not installed")
        self.username = username
        self.work_root = Path(work_root)
        self._env = {"KAGGLE_CONFIG_DIR": str(config_dir), "PATH": os.environ.get("PATH", "")}

    def _slug(self, key: str) -> str:
        return f"ap-{key[:32]}"

    def _run(self, args: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=300,  # nosec B603 B607
                              check=False, env=self._env)

    def submit(self, spec: JobSpec, idempotency_key: str) -> str:
        slug = self._slug(idempotency_key)
        staging = self.work_root / slug
        if staging.exists():
            shutil.rmtree(staging)
        shutil.copytree(spec.code_dir, staging)
        metadata = {
            "id": f"{self.username}/{slug}", "title": slug, "code_file": spec.entrypoint,
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": bool(spec.gpu), "enable_internet": False,
        }
        (staging / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        done = self._run(["kernels", "push", "-p", str(staging)])
        if done.returncode != 0:
            raise ExecutorError(f"kaggle push failed: {done.stderr.strip()[:300]}")
        return f"{self.username}/{slug}"

    def find(self, idempotency_key: str) -> str | None:
        job_id = f"{self.username}/{self._slug(idempotency_key)}"
        return job_id if self._run(["kernels", "status", job_id]).returncode == 0 else None

    def status(self, job_id: str) -> JobStatus:
        done = self._run(["kernels", "status", job_id])
        text = (done.stdout + done.stderr).lower()
        for needle, state in (("complete", "completed"), ("error", "failed"), ("cancel", "cancelled"),
                              ("running", "running"), ("queued", "queued")):
            if needle in text:
                return JobStatus(job_id, state, text.strip()[:200])
        raise ExecutorError(f"could not read kernel status: {text.strip()[:200]}")

    def cancel(self, job_id: str) -> None:
        raise NotSupported("the Kaggle CLI cannot cancel a running kernel; stop it in the web interface")

    def collect(self, job_id: str, destination: Path) -> list[Collected]:
        destination.mkdir(parents=True, exist_ok=True)
        done = self._run(["kernels", "output", job_id, "-p", str(destination)])
        if done.returncode != 0:
            raise ExecutorError(f"kaggle output failed: {done.stderr.strip()[:300]}")
        return [Collected(p.name, p, sha256_file(p), p.stat().st_size)
                for p in sorted(destination.glob("*")) if p.is_file()]
