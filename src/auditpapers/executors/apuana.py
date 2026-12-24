"""Apuana (university GPU cluster): manual submission only.

Automation is not allowed on this cluster. The system builds a package the
owner submits by hand, and validates what comes back by hash before accepting
any of it. Nothing here opens a connection to the cluster.

The package takes the job's own files only: a code folder that holds a link, a
dot-file, a protected folder or a secret-looking name is refused before anything is
written. The hashes of a return are the ones the job computed on the cluster: they
show that the outputs came back as written there and that the return echoes this
package, not that the job computed what the package asks.
"""

from __future__ import annotations

import json
import shlex
import shutil
from pathlib import Path

from ..hashing import sha256_file, sha256_json
from .base import Capabilities, ExecutorError, JobSpec, inside, package_files

NAME = "apuana-manual"
CAPABILITIES = Capabilities(cancel=False, gpu=True, network=False, automated=False, billing="gpu")

_SLURM = """#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --output=slurm-%j.out
#SBATCH --time={time}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={memory_mb}M
{gres_line}
set -euo pipefail

# audit.papers package {package_sha256}
# Submit by hand from inside this directory:  sbatch submit.slurm
# Adjust the partition and environment lines to the cluster's current rules.

mkdir -p outputs
python {entrypoint} {args}

# Hashes of every output, so the return can be validated before it is accepted.
( cd outputs && sha256sum * > ../OUTPUTS.sha256 )
cp MANIFEST.json outputs/MANIFEST.returned.json
"""

_README = """audit.papers package for manual submission
==========================================

1. Copy this whole directory to the cluster.
2. Prepare the environment listed in ENVIRONMENT.txt.
3. From inside the directory run:   sbatch submit.slurm
4. When the job ends, copy back the 'outputs' directory and 'OUTPUTS.sha256'.
5. Locally run:   auditpapers apuana validate <package dir> <returned dir>

Do not edit the script or the manifest: the return is rejected if they changed.
"""


def _hms(seconds: int) -> str:
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def build_package(destination: str | Path, spec: JobSpec, *, idempotency_key: str, environment: list[str]) -> dict:
    """Write the package directory. Returns its manifest, whose ``files`` lists every file packed.

    The code folder goes through `base.package_files`: a folder holding a link, a dot-file,
    a protected folder or a secret-looking name is refused before anything is written.
    """
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise ExecutorError(f"{destination} is not empty")
    source = Path(spec.code_dir)
    taken = package_files(source)
    if spec.entrypoint not in {path.relative_to(source).as_posix() for path in taken}:
        raise ExecutorError(f"entrypoint {spec.entrypoint} not found in {source}")
    destination.mkdir(parents=True, exist_ok=True)
    files = {}
    for path in taken:
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        files[path.relative_to(source).as_posix()] = sha256_file(target)
    (destination / "ENVIRONMENT.txt").write_text("\n".join(environment) + "\n", encoding="utf-8")
    (destination / "EXPECTED_OUTPUTS.json").write_text(
        json.dumps(sorted(spec.expected_outputs), indent=2) + "\n", encoding="utf-8")
    (destination / "README.txt").write_text(_README, encoding="utf-8")
    files["ENVIRONMENT.txt"] = sha256_file(destination / "ENVIRONMENT.txt")
    files["EXPECTED_OUTPUTS.json"] = sha256_file(destination / "EXPECTED_OUTPUTS.json")
    package_sha = sha256_json(files)
    slurm = _SLURM.format(
        job_name=f"ap-{spec.run_id[-10:]}", time=_hms(spec.timeout_s), cpus=max(1, int(spec.cpus)),
        memory_mb=spec.memory_mb, gres_line="#SBATCH --gres=gpu:1" if spec.gpu else "",
        package_sha256=package_sha, entrypoint=shlex.quote(spec.entrypoint), args=shlex.join(spec.args),
    )
    (destination / "submit.slurm").write_text(slurm, encoding="utf-8", newline="\n")
    manifest = {
        "executor": NAME, "run_id": spec.run_id, "idempotency_key": idempotency_key,
        "entrypoint": spec.entrypoint, "code_sha256": spec.code_sha256, "files": files,
        "package_sha256": package_sha, "submit_sha256": sha256_file(destination / "submit.slurm"),
        "expected_outputs": sorted(spec.expected_outputs),
    }
    (destination / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def validate_return(package_dir: str | Path, returned_dir: str | Path) -> list[dict]:
    """Check a manual return against the package. Returns the accepted outputs or raises.

    Rejected when: the returned manifest is not the one that was sent, an
    expected output is missing, an output is not listed in OUTPUTS.sha256 or
    its hash differs from the one computed on the cluster, an output or the
    `outputs` folder is a symbolic link.
    """
    package_dir, returned_dir = Path(package_dir), Path(returned_dir)
    manifest = json.loads((package_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    outputs_dir = inside(returned_dir, "outputs") if (returned_dir / "outputs").is_dir() else returned_dir
    echoed = inside(outputs_dir, "MANIFEST.returned.json")
    if not echoed.exists():
        raise ExecutorError("return has no MANIFEST.returned.json: it cannot be tied to the package that was sent")
    try:
        returned = json.loads(echoed.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ExecutorError(f"MANIFEST.returned.json cannot be read: {error}") from error
    if not isinstance(returned, dict):
        raise ExecutorError("MANIFEST.returned.json is not the manifest that was sent")
    if returned.get("package_sha256") != manifest["package_sha256"] or returned.get("idempotency_key") != manifest["idempotency_key"]:
        raise ExecutorError("the return belongs to a different package")
    if sha256_file(package_dir / "submit.slurm") != manifest["submit_sha256"]:
        raise ExecutorError("submission script changed since the package was built")
    for name, digest in manifest["files"].items():
        local = package_dir / name
        if not local.exists() or sha256_file(local) != digest:
            raise ExecutorError(f"package file changed since it was built: {name}")
    sums_path = inside(returned_dir, "OUTPUTS.sha256")
    if not sums_path.exists():
        sums_path = inside(outputs_dir.parent, "OUTPUTS.sha256")
    if not sums_path.exists():
        raise ExecutorError("return has no OUTPUTS.sha256")
    declared = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                raise ExecutorError("OUTPUTS.sha256 holds a line that is not a hash and a file name")
            digest, name = parts
            declared[name.strip().lstrip("*")] = digest
    accepted = []
    for name in manifest["expected_outputs"]:
        path = inside(outputs_dir, name)
        if not path.exists():
            raise ExecutorError(f"expected output missing: {name}")
        if name not in declared:
            raise ExecutorError(f"output not listed in OUTPUTS.sha256: {name}")
        actual = sha256_file(path)
        if actual != declared[name]:
            raise ExecutorError(f"output {name} differs from the hash computed on the cluster")
        accepted.append({"name": name, "path": path.as_posix(), "sha256": actual, "bytes": path.stat().st_size})
    return accepted
