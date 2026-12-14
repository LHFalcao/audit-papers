"""A job run by hand: on Colab, on another machine, anywhere with Python.

The package is one zip: the job's inputs, the same generated script that runs a job on
Kaggle (it checks every input file's hash, runs the entry point and records the hash of
every file it leaves) and a note on how to run it. What comes back is the output folder,
zipped or not. It is accepted only if it names the inputs of this package, reports
success, and every file still has the hash recorded where it was written.

Nothing here opens a connection: a person carries the package there and the return back.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

from . import kaggle
from .base import Capabilities, Collected, ExecutorError, JobSpec

NAME = "manual"
CAPABILITIES = Capabilities(cancel=False, gpu=True, network=False, automated=False, billing="gpu")
_LIMIT = 2 * 1024 ** 3   # a return larger than this is not unpacked
_README = """audit.papers job, to be run by hand
===================================

Needs Python with numpy, pandas and torch. Unpack this zip and run, from inside the folder:

  Linux, macOS, Colab:
      AP_INPUT_DIR=input AP_OUT_DIR=out AP_JOB_DIR=job python run.py

  Windows PowerShell:
      $env:AP_INPUT_DIR="input"; $env:AP_OUT_DIR="out"; $env:AP_JOB_DIR="job"; python run.py

Then bring back the folder `out` (zipped or not) and give it to the command that made
this package, with `accept`.

On Colab, in one cell (choose a GPU runtime first if the job asks for a GPU):

  from google.colab import files
  files.upload()                      # choose this zip
  !unzip -q -o ap-*.zip -d ap
  !cd ap && AP_INPUT_DIR=input AP_OUT_DIR=out AP_JOB_DIR=job python run.py
  !cd ap && zip -q -r ../returned.zip out
  files.download("returned.zip")

On a Slurm cluster, unpack the zip there and submit a script of your own with `sbatch`:
audit.papers never submits a job. A script to adapt (every <...> is yours to fill in, by
the cluster's current rules):

  #!/bin/bash
  #SBATCH --job-name=ap-job
  #SBATCH --partition=<partition>
  #SBATCH --gres=gpu:1
  #SBATCH --cpus-per-task=4
  #SBATCH --mem=24G
  #SBATCH --time=<hh:mm:ss>
  #SBATCH --output=slurm-%j.out
  set -euo pipefail
  <the lines that load a Python with numpy, pandas and torch>
  cd <the folder this zip was unpacked in>
  AP_INPUT_DIR=input AP_OUT_DIR=out AP_JOB_DIR=job python run.py

Leave `--gres=gpu:1` out for a job that asks for no GPU. The job keeps no checkpoint: if
the cluster stops it, it starts again from the beginning. For two runs that are meant to
be compared, ask for the same kind of GPU: the job records the device it ran on.

Do not edit anything: the script refuses inputs that changed, and a return whose files
changed on the way is refused where it is accepted.
"""


def build_package(spec: JobSpec, idempotency_key: str, work_root: str | Path) -> dict:
    """Stage the job under ``work_root`` and write its zip. Returns the paths and the job's name."""
    staged = kaggle.stage(spec, idempotency_key, "run-by-hand", work_root)
    base = Path(staged["dataset_dir"]).parent
    name = kaggle.slug(idempotency_key)
    archive = base / f"{name}.zip"
    members = (("input/code.zip", (staged["dataset_dir"] / "code.zip").read_bytes()),
               ("input/data.zip", (staged["dataset_dir"] / "data.zip").read_bytes()),
               ("run.py", (staged["kernel_dir"] / "run.py").read_bytes()),
               ("README.txt", _README.encode("utf-8")))
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as out:
        for member, content in members:
            out.writestr(zipfile.ZipInfo(member, date_time=(1980, 1, 1, 0, 0, 0)), content)
    shutil.rmtree(staged["dataset_dir"])
    shutil.rmtree(staged["kernel_dir"])
    return {"name": name, "staged_dir": base, "archive": archive, "manifest": staged["manifest"]}


def find(idempotency_key: str, work_root: str | Path) -> Path | None:
    """The folder of a package built here under this key, if any."""
    base = Path(work_root) / kaggle.slug(idempotency_key)
    return base if (base / kaggle.MANIFEST).is_file() else None


def _unpack(archive: Path, target: Path) -> None:
    with zipfile.ZipFile(archive) as packed:
        infos = packed.infolist()
        if sum(info.file_size for info in infos) > _LIMIT:
            raise ExecutorError("the returned archive is too large to be a job's outputs")
        for info in infos:
            place = (target / info.filename).resolve()
            if target.resolve() not in place.parents and place != target.resolve():
                raise ExecutorError(f"the returned archive holds a path outside itself: {info.filename[:80]}")
        packed.extractall(target)  # nosec B202 - every member was checked to stay inside target


def accept(staged_dir: str | Path, returned: str | Path) -> tuple[list[Collected], Path]:
    """Check a return brought back by hand. Returns the accepted files and the folder they are in."""
    staged_dir, returned = Path(staged_dir), Path(returned)
    if returned.is_file():
        target = staged_dir / "returned"
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        try:
            _unpack(returned, target)
        except (zipfile.BadZipFile, OSError) as error:
            raise ExecutorError(f"the returned archive cannot be read: {error}") from error
        returned = target
    elif not returned.is_dir():
        raise ExecutorError("the return is neither a folder nor a zip")
    reports = sorted(returned.rglob(kaggle.RETURN_FILE))
    if len(reports) != 1:
        raise ExecutorError(f"the return holds {len(reports)} files named {kaggle.RETURN_FILE}, expected one")
    folder = reports[0].parent
    return kaggle.validate_return(staged_dir, folder, same_package=True), folder
