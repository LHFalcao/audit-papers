"""A job run by hand: on Colab, on another machine, anywhere with Python.

The package is one zip: the job's inputs, the same generated script that runs a job on
Kaggle (it checks every input file's hash, runs the entry point and records the hash of
every file it leaves) and a note on how to run it. What comes back is the output folder,
zipped or not. It is accepted only if it names the inputs of this package, reports
success, and every file still has the hash recorded where it was written. Those hashes
are the job's own: they show that the files came back as it left them and that the
return is of this package, not that the job computed what the package asks. A refused
zip leaves the return accepted before in place, and so does one whose content the
caller's check refuses (`accept`, ``check``). A return that came as a folder is kept
beside its package by a second act, a copy (`refuse_folder`, `keep_folder`).

Nothing here opens a connection: a person carries the package there and the return back.
"""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from . import kaggle
from .base import Collected, ExecutorError, JobSpec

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
    """Stage the job under ``work_root`` and write its zip. Returns the paths and the job's name.

    Rebuilds ``<work_root>/<slug>/``, removing anything there, a return accepted there
    included: callers ask `find` first.
    """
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
            out.writestr(kaggle.zip_entry(member), content)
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


def _checked(staged_dir: Path, returned: Path) -> tuple[list[Collected], Path]:
    reports = sorted(returned.rglob(kaggle.RETURN_FILE))
    if len(reports) != 1:
        raise ExecutorError(f"the return holds {len(reports)} files named {kaggle.RETURN_FILE}, expected one")
    folder = reports[0].parent
    return kaggle.validate_return(staged_dir, folder, same_package=True), folder


def accept(staged_dir: str | Path, returned: str | Path, *,
           check: Callable[[Path], object] | None = None) -> tuple[list[Collected], Path]:
    """Check a return brought back by hand. Returns the accepted files and the folder they are in.

    A zip is unpacked into a new folder beside the package and checked there. Only an
    accepted one takes the place of ``returned/``, so a refused archive leaves the return
    accepted before as it was, and leaves nothing of its own behind. ``check``, when given,
    checks the content (the predictions, say): it is called with the folder that holds the
    job's report once the hashes passed, before the return takes the place of the one
    accepted before, and whatever it raises refuses the return. For a zip that folder is
    renamed afterwards: keep no path to it. A folder is checked where it is and left there:
    a caller that keeps returns beside their package asks `refuse_folder` before this
    function and `keep_folder` after it.
    """
    staged_dir, returned = Path(staged_dir), Path(returned)
    if not returned.is_file():
        if not returned.is_dir():
            raise ExecutorError("the return is neither a folder nor a zip")
        collected, folder = _checked(staged_dir, returned)
        if check:
            check(folder)
        return collected, folder
    fresh = Path(tempfile.mkdtemp(prefix="returned-", dir=staged_dir))
    try:
        try:
            _unpack(returned, fresh)
        except (zipfile.BadZipFile, OSError) as error:
            raise ExecutorError(f"the returned archive cannot be read: {error}") from error
        collected, folder = _checked(staged_dir, fresh)
        if check:
            check(folder)
    except BaseException:
        shutil.rmtree(fresh, ignore_errors=True)
        raise
    target = staged_dir / "returned"
    if target.exists():
        shutil.rmtree(target)
    fresh.rename(target)
    return ([replace(item, path=target / item.path.relative_to(fresh)) for item in collected],
            target / folder.relative_to(fresh))


def _to_copy(staged_dir: Path, returned: Path) -> bool:
    """Whether a return is a folder that `keep_folder` copies: not a zip (`accept` keeps
    that one itself), and not the folder kept before or one inside it."""
    given, kept = returned.resolve(), (staged_dir / "returned").resolve()
    return not returned.is_file() and given != kept and kept not in given.parents


def refuse_folder(staged_dir: str | Path, returned: str | Path) -> None:
    """Refuse a returned folder for what it is, before anything in it is checked or listed.

    One that holds the package (the package's own folder, or one above it) is not the
    folder `out` the job left, and copying it beside the package would copy the package
    into itself. One that is to be copied and holds a symbolic link is refused, since a
    copy would bring in whatever the link points at. A zip is not looked at here.
    """
    staged_dir, returned = Path(staged_dir), Path(returned)
    if returned.is_file():
        return
    given, package = returned.resolve(), staged_dir.resolve()
    if given == package or given in package.parents:
        raise ExecutorError("the return is a folder that holds the package itself: give the "
                            "folder `out` the job left")
    if _to_copy(staged_dir, returned) and any(path.is_symlink() for path in given.rglob("*")):
        raise ExecutorError("the returned folder holds a symbolic link: refused")


def keep_folder(staged_dir: str | Path, returned: str | Path, folder: str | Path) -> Path:
    """Keep an accepted folder beside its package, as `accept` keeps a zip. Returns the
    folder of the job's report where it is kept.

    ``folder`` is what `accept` returned for ``returned``. The folder is copied into a new
    one beside the package, and only a whole copy takes the place of ``returned/``: a copy
    that fails leaves the return accepted before as it was. A zip, the kept folder itself
    and a folder inside it are not copied, and ``folder`` comes back as it was given.
    """
    staged_dir, returned = Path(staged_dir), Path(returned)
    if not _to_copy(staged_dir, returned):
        return Path(folder)
    given, kept = returned.resolve(), (staged_dir / "returned").resolve()
    fresh = Path(tempfile.mkdtemp(prefix="returned-", dir=staged_dir))
    try:
        shutil.copytree(given, fresh, dirs_exist_ok=True)
    except BaseException:
        shutil.rmtree(fresh, ignore_errors=True)
        raise
    if kept.exists():
        shutil.rmtree(kept)
    fresh.rename(kept)
    return kept / Path(folder).resolve().relative_to(given)
