"""Kaggle executor: a job that runs on Kaggle's machines and comes back as files.

How a job gets there. A kernel takes one code file and has no internet, so:

1. the code folder and the data folder are zipped and uploaded as one **private dataset**
   (`kaggle datasets create`), with a manifest of their hashes;
2. the kernel is a generated **bootstrap** script that finds the code and the data among
   its inputs (Kaggle unpacks an uploaded archive, as the first real job showed, so it
   looks for the folder and for the archive), checks the hash of **every file** against
   the list written into the script when it was staged, runs the entry point with the
   working directory as output, and writes `AP_RETURN.json`: the exit code and the hash
   of every file it leaves;
3. `kaggle kernels push` uploads the bootstrap and runs it; `kernels status` is polled by
   the caller; `kernels output` downloads what it left.

The code and data folders hold the job only: a link, a dot-file, a protected folder or a
secret-looking name is refused before anything is staged (`base.package_files`). Each
remote step of a send is recorded before its call, beside the job's folder, which staging
rebuilds (`send_record`): the job, the hashes of its inputs, how far it went. A key stays
bound to the job and inputs of its first send. A send that stopped half-way (an error, or
the program not answering within its 900 s) is taken up where it stopped
(`KaggleExecutor.submit`, `find`): a kernel Kaggle already has is adopted and never
pushed again; inputs whose upload was answered with success are not uploaded again; an
upload that got no answer is asked again, and Kaggle's answer that the dataset is already
there then means that these inputs went up the first time.

What comes back is predictions and logs, never metrics: metrics are recomputed here from
the returned predictions, like everywhere else. `validate_return` refuses a return whose
files do not match the hashes the bootstrap recorded, or that reports a failure. Those
hashes are the job's own: they show that the files came back as the job left them and,
through the inputs it names, that the return is of this package. They cannot show that the
job computed what the package asks: a return made or rewritten elsewhere, with hashes to
match, passes.

A GPU job asks for the T4: the documentation warns that the default P100 cannot be used
with the default image. The CLI documents no way to cancel a running kernel.

Credentials. The token is the owner's: `KAGGLE_API_TOKEN` in the environment of the
process that starts this executor, or a token file in the owner's home, read by the
`kaggle` program itself. This module passes the variable on to the `kaggle` program and never prints or stores it, and a session's
environment never carries it.

Written against the official documentation of the Kaggle CLI as read on 2026-12-07
(github.com/Kaggle/kaggle-cli, docs/: README, kernels, kernels_metadata, datasets).
STATUS: two real jobs on 2026-12-07 with Kaggle CLI 2.2.5, one on a CPU machine and one
on a Tesla T4: the inputs went up, the kernel ran, `kernels status` answered as the
mapping below expects, the outputs came back and matched; on the T4 a CUDA operation
worked and every input file was checked against its hash. NOT VERIFIED: a training job, a
failing job, a job that is still running when asked, a second version of the same kernel.
The first download failed once on a certificate error of the network and worked when
repeated. Tested with a stand-in for the program only, never against Kaggle: a send taken
up after an upload or a push that got an error or no answer. Read in the source of Kaggle
CLI 2.2.5, never seen: `datasets create` and `kernels push` print Kaggle's refusal and
exit with 0 (a dataset the account already has is refused that way), and `kernels status`
turns a 401 or 403 into "Permission 'kernels.get' was denied", which it gives as the
likely answer to a wrong slug. So Kaggle may answer that way, and not with a 404, of a
kernel it never got; a send whose push got an error or no answer is then not taken up
under its key, and goes under another.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess  # nosec B404 - fixed argv, no shell
import zipfile
from collections.abc import Callable
from pathlib import Path

from ..hashing import sha256_bytes, sha256_file
from .base import (
    Capabilities,
    Collected,
    ExecutorError,
    JobSpec,
    JobStatus,
    NotSupported,
    inside,
    package_files,
)

NAME = "kaggle"
TOKEN_ENV = "KAGGLE_API_TOKEN"  # nosec B105 - the name of a variable, not a secret
GPU = "NvidiaTeslaT4"
RETURN_FILE = "AP_RETURN.json"
MANIFEST = "AP_MANIFEST.json"
_PASSED_ON = ("PATH", "PATHEXT", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE", "HOMEDRIVE",
              "HOMEPATH", "APPDATA", "LOCALAPPDATA", "KAGGLE_CONFIG_DIR", TOKEN_ENV)
_USERNAME = re.compile(r"^[a-z0-9][a-z0-9-]{1,48}$")
_STATUS_PHRASE = re.compile(r"has status\s+\"?([a-z_.]+)")
_STATES = (("complete", "completed"), ("error", "failed"), ("cancel", "cancelled"),
           ("running", "running"), ("queued", "queued"), ("pending", "queued"))
# What `kernels status` is taken to say of a kernel Kaggle does not have: a 404 (as a word, never
# inside a longer run of letters or digits) or "not found", in what it printed once the kernel's
# own name is taken out. NOT VERIFIED: no such answer was seen, and Kaggle CLI 2.2.5 reports a
# 401 or 403 of that call as "Permission 'kernels.get' was denied", naming a wrong slug as the
# likely cause, so Kaggle may answer a missing kernel that way and this may never match. Any
# answer but these is read as "Kaggle does not say", never as "absent".
_NOT_FOUND = re.compile(r"\b404\b|not found")
# What Kaggle CLI 2.2.5 prints, exiting with 0, when Kaggle refuses an upload or a push, and
# what it says of a dataset the account already has (read in its source, never seen).
_CREATE_ERROR, _PUSH_ERROR, _IN_USE = "dataset creation error", "kernel push error", "already in use"
# A signed download address in what the program printed: a credential for a while.
_SIGNED_PART = re.compile(r"[A-Za-z0-9_\-.%=+/]{40,}")
_PROGRAM_TIMEOUT_S = 900
SENDING = "sending.json"  # beside the job's folder (`send_record`): the job, its inputs, how far it went
SUBMITTED = "SUBMITTED"   # in the job's folder, once a push was answered with success or a kernel adopted
# How far a send went. UPLOADING and PUSHING are written before the call and stay when no
# answer came. UPLOAD_REFUSED follows any failure the program answered to an upload;
# PUSH_REFUSED only Kaggle's printed refusal of a push, since a push that failed otherwise
# may have reached Kaggle, and stays PUSHING.
UPLOADING, UPLOAD_REFUSED, PUSHING, PUSH_REFUSED = "uploading", "upload refused", "pushing", "push refused"

Run = Callable[[list[str]], tuple[int, str]]


def _said(text: str) -> str:
    """The end of what the program said, with long strings replaced: a signed address is a credential.

    A signed download address is one for a while and has no place in a message. A failed
    request on the first real download (2026-12-07) printed part of one.
    """
    return _SIGNED_PART.sub("[...]", text.strip())[-300:]


def _state(said: str) -> str | None:
    """The job state in what `kernels status` printed, or None for words not known here."""
    # Only the words after "has status" are read: the kernel's name (which holds the account's
    # name) and a warning on standard error may hold "error" or "complete" too.
    found = _STATUS_PHRASE.search(said.lower())
    if found is None:
        return None
    return next((state for needle, state in _STATES if needle in found.group(1)), None)


_BOOTSTRAP = r'''"""Generated by audit.papers. Runs one job on Kaggle and records what it leaves."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import traceback
import zipfile
from pathlib import Path

ENTRY = __ENTRY__
ARGS = __ARGS__
EXPECTED = __EXPECTED__
RETURN_FILE = "AP_RETURN.json"


def digest(path):
    found = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            found.update(block)
    return found.hexdigest()


def bring(name, job, inputs):
    """Unpack `<name>.zip`, or copy the folder Kaggle made of it, then check every file."""
    target = job / name
    archives = sorted(inputs.rglob(name + ".zip"))
    if archives:
        with zipfile.ZipFile(archives[0]) as archive:
            archive.extractall(target)
        found = "archive"
    else:
        folders = [path for path in sorted(inputs.rglob(name)) if path.is_dir()]
        if folders:
            shutil.copytree(folders[0], target)
        elif EXPECTED[name]:
            raise SystemExit("no " + name + " among the inputs")
        else:
            target.mkdir()
        found = "folder unpacked by the platform"
    here = {path.relative_to(target).as_posix(): digest(path)
            for path in sorted(target.rglob("*")) if path.is_file()}
    if here != EXPECTED[name]:
        wrong = sorted(set(here) ^ set(EXPECTED[name])
                       | {key for key in here if EXPECTED[name].get(key) not in (None, here[key])})
        raise SystemExit(name + " is not what was staged: " + ", ".join(wrong)[:300])
    return found + ", " + str(len(here)) + " file(s), every hash checked"


def main():
    out = Path(os.environ.get("AP_OUT_DIR", "/kaggle/working")).resolve()
    job = Path(os.environ.get("AP_JOB_DIR", "/tmp/ap-job")).resolve()
    inputs = Path(os.environ.get("AP_INPUT_DIR", "/kaggle/input")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    staged = hashlib.sha256(json.dumps(EXPECTED, sort_keys=True).encode("utf-8")).hexdigest()
    report = {"exit_code": None, "inputs": {}, "outputs": {}, "python": sys.version.split()[0],
              "staged_sha256": staged}
    try:
        if job.exists():
            shutil.rmtree(job)
        job.mkdir(parents=True)
        for name in ("code", "data"):
            report["inputs"][name] = bring(name, job, inputs)
        environment = dict(os.environ, AP_CODE_DIR=str(job / "code"), AP_DATA_DIR=str(job / "data"),
                           AP_OUT_DIR=str(out), PYTHONDONTWRITEBYTECODE="1")
        done = subprocess.run([sys.executable, str(job / "code" / ENTRY), *ARGS], cwd=str(out),
                              env=environment, check=False, stderr=subprocess.PIPE, text=True,
                              errors="replace")
        sys.stderr.write(done.stderr)
        report["exit_code"] = done.returncode
        if done.returncode != 0:
            report["error"] = done.stderr.strip()[-600:]
    except SystemExit as stopped:
        report["exit_code"] = 70
        report["error"] = str(stopped)
    except Exception as failed:
        # A damaged archive or a copy that fails: the report is written all the same, and
        # the trace stays in the log of the far side.
        traceback.print_exc()
        report["exit_code"] = 70
        report["error"] = type(failed).__name__ + ": " + str(failed)[:300]
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != RETURN_FILE:
            report["outputs"][path.relative_to(out).as_posix()] = digest(path)
    (out / RETURN_FILE).write_text(json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
'''


def slug(idempotency_key: str) -> str:
    """The name of a job on Kaggle: lower-case letters, digits and dashes, from the key's hash.

    The title of a kernel and its slug are linked, so the same text is used for both.
    """
    return "ap-" + sha256_bytes(idempotency_key.encode("utf-8"))[:24]


def send_record(work_root: str | Path, idempotency_key: str) -> Path:
    """Where the send under this key is recorded: beside the job's folder, which staging rebuilds."""
    return Path(work_root) / f"{slug(idempotency_key)}.{SENDING}"


def _recorded(path: Path) -> dict | None:
    """The record of a send begun here under this key, if any."""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ExecutorError(f"the record of an earlier send under this key cannot be read ({error}): "
                            "look at the kernels and datasets of the account before sending under it") from error


def _record(path: Path, sent: dict, state: str) -> None:
    """Write how far the send went, whole or not at all.

    A write that fails stops the send before the call it was to precede; after a call, the
    record keeps the step before, which is asked of Kaggle again or sent again safely.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        written = path.with_name(path.name + ".new")
        written.write_text(json.dumps({**sent, "state": state}, sort_keys=True), encoding="utf-8")
        os.replace(written, path)
    except OSError as error:
        raise ExecutorError(f"the record of this send could not be written: {error}") from error


def bootstrap(entrypoint: str, args: tuple[str, ...], expected: dict) -> str:
    """The text of the kernel: values are written in as literals, never executed as code."""
    return (_BOOTSTRAP.replace("__ENTRY__", json.dumps(entrypoint))
            .replace("__ARGS__", json.dumps(list(args)))
            .replace("__EXPECTED__", json.dumps(expected, sort_keys=True)))


def zip_entry(name: str) -> zipfile.ZipInfo:
    """The header of one file in a zip made here: the same on every system that makes it.

    A fixed date; made "on Unix" (``create_system`` 3) wherever it is made, since Python
    writes 0 on Windows; a plain file readable by all (``-rw-r--r--``), since without a mode
    Info-ZIP's `unzip` gives the file the mode 000 and no one but root can read it.
    """
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    return info


def _zip_folder(folder: Path, paths: list[Path], archive: Path) -> dict:
    """A zip whose bytes depend only on the files and on the zlib that compresses them.

    Fixed order and the same header for every file (`zip_entry`). Returns each file's
    hash. ``paths`` are the files `base.package_files` took from ``folder``.
    """
    files = {}
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as out:
        for path in paths:
            name = path.relative_to(folder).as_posix()
            info = zip_entry(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            out.writestr(info, path.read_bytes())
            files[name] = sha256_file(path)
    return files


def stage(spec: JobSpec, idempotency_key: str, username: str, root: str | Path) -> dict:
    """Write the two folders the CLI uploads: the input dataset and the kernel. No network.

    Returns their paths, the job id and the manifest (hashes of what was staged). The code
    and data folders go through `base.package_files`: one that holds a link, a dot-file, a
    protected folder or a secret-looking name is refused before anything is written. A
    failure to write (a full disk) is an `ExecutorError` too. It rebuilds ``<root>/<slug>/``,
    removing anything there, a return accepted there and `SUBMITTED` included: callers ask
    `find` first.
    """
    if not _USERNAME.match(username):
        raise ExecutorError("the Kaggle username is lower-case letters, digits and dashes")
    try:
        return _stage(spec, idempotency_key, username, Path(root))
    except OSError as error:
        raise ExecutorError(f"the job could not be staged: {error}") from error


def _stage(spec: JobSpec, idempotency_key: str, username: str, root: Path) -> dict:
    code_files = package_files(spec.code_dir)
    data_files = package_files(spec.data_dir) if spec.data_dir else []
    name = slug(idempotency_key)
    base = root / name
    if base.exists():
        shutil.rmtree(base)
    dataset, kernel = base / "dataset", base / "kernel"
    dataset.mkdir(parents=True)
    kernel.mkdir()
    files = {"code": _zip_folder(Path(spec.code_dir), code_files, dataset / "code.zip"), "data": {}}
    if spec.data_dir:
        files["data"] = _zip_folder(Path(spec.data_dir), data_files, dataset / "data.zip")
    else:
        with zipfile.ZipFile(dataset / "data.zip", "w"):
            pass
    inputs = {"code.zip": sha256_file(dataset / "code.zip"), "data.zip": sha256_file(dataset / "data.zip")}
    manifest = {"job": f"{username}/{name}", "idempotency_key": idempotency_key, "run_id": spec.run_id,
                "entrypoint": spec.entrypoint, "args": list(spec.args), "code_sha256": spec.code_sha256,
                "inputs": inputs, "files": files, "expected_outputs": list(spec.expected_outputs), "gpu": bool(spec.gpu),
                "timeout_s": int(spec.timeout_s)}
    (dataset / "dataset-metadata.json").write_text(json.dumps({
        "title": f"{name}-in", "id": f"{username}/{name}-in", "licenses": [{"name": "other"}],
    }, indent=1), encoding="utf-8")
    (kernel / "run.py").write_text(bootstrap(spec.entrypoint, spec.args, files), encoding="utf-8",
                                   newline="\n")
    metadata = {"id": f"{username}/{name}", "title": name, "code_file": "run.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": bool(spec.gpu),
                "enable_internet": False, "dataset_sources": [f"{username}/{name}-in"],
                "competition_sources": [], "kernel_sources": [], "model_sources": []}
    if spec.gpu:
        metadata["machine_shape"] = GPU
    (kernel / "kernel-metadata.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    (base / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    return {"dataset_dir": dataset, "kernel_dir": kernel, "job_id": manifest["job"], "manifest": manifest}


def staged_sha256(files: dict) -> str:
    """What a bootstrap says of the inputs it was written for: the hash of their file hashes."""
    return sha256_bytes(json.dumps(files, sort_keys=True).encode("utf-8"))


def validate_return(staged_dir: str | Path, returned_dir: str | Path, *,
                    same_package: bool = False) -> list[Collected]:
    """Check what a job sent back against what was staged and what its bootstrap recorded.

    Refused: no return file, a job that reported a failure, a return that names other
    inputs than the staged ones, a file whose hash differs from the one recorded where it
    was written, a declared output that is missing, a recorded name that leads out of the
    return or through a symbolic link (`base.inside`). Files the job never recorded
    (Kaggle adds its own log) stay in the folder and are not among the files this returns.
    Without ``same_package`` a return that names no inputs passes: one downloaded from Kaggle
    is fetched by the kernel's own name, which ties it to the job. With ``same_package`` it is
    refused: a return brought back by hand has nothing else tying it to the package that was
    sent. The hashes
    are the job's own (see the module's note): this is a check of transport and of the
    package, not of what the job computed.
    """
    staged_dir, returned_dir = Path(staged_dir), Path(returned_dir)
    try:
        manifest = json.loads((staged_dir / MANIFEST).read_text(encoding="utf-8"))
        report_path = inside(returned_dir, RETURN_FILE)
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ExecutorError(f"the return cannot be read: {error}") from error
    if not isinstance(report, dict) or not isinstance(report.get("outputs") or {}, dict):
        raise ExecutorError(f"the return cannot be read: {RETURN_FILE} is not the report the job writes")
    named = report.get("staged_sha256")
    if named != staged_sha256(manifest["files"]) and (named is not None or same_package):
        raise ExecutorError("the return belongs to another package than the one staged here")
    if report.get("exit_code") != 0:
        raise ExecutorError(f"the job reported a failure: exit code {report.get('exit_code')}"
                            f"{', it said: ' + _said(str(report['error'])) if report.get('error') else ''}")
    recorded = report.get("outputs") or {}
    collected = []
    for name, digest in sorted(recorded.items()):
        path = inside(returned_dir, name)
        if not path.is_file():
            raise ExecutorError(f"the job recorded {name} and it did not come back")
        if sha256_file(path) != digest:
            raise ExecutorError(f"{name} is not the file the job wrote: its hash changed on the way")
        collected.append(Collected(name, path, digest, path.stat().st_size))
    missing = [name for name in manifest["expected_outputs"] if name not in recorded]
    if missing:
        raise ExecutorError(f"missing outputs: {', '.join(missing)}")
    return collected


class KaggleExecutor:
    """Sends a job to Kaggle through the `kaggle` program, one step at a time, and takes its files back."""

    name = NAME
    capabilities = Capabilities(cancel=False, gpu=True, network=True, automated=True, billing="gpu")

    def __init__(self, username: str, work_root: str | Path, *, run: Run | None = None):
        if not _USERNAME.match(username):
            raise ExecutorError("the Kaggle username is lower-case letters, digits and dashes")
        self.username = username
        self.work_root = Path(work_root)
        self._run = run or self._program

    @staticmethod
    def _program(args: list[str]) -> tuple[int, str]:
        program = shutil.which("kaggle")
        if program is None:
            raise ExecutorError("the kaggle program is not installed (pip install kaggle)")
        environment = {name: os.environ[name] for name in _PASSED_ON if name in os.environ}
        try:
            done = subprocess.run([program, *args], capture_output=True, text=True,  # nosec B603
                                  timeout=_PROGRAM_TIMEOUT_S, check=False, env=environment)
        except subprocess.TimeoutExpired as error:
            raise ExecutorError(f"the kaggle program did not answer within {_PROGRAM_TIMEOUT_S} s "
                                f"({' '.join(args[:2])}): what it sent may have reached Kaggle") from error
        return done.returncode, (done.stdout + "\n" + done.stderr).strip()

    def submit(self, spec: JobSpec, idempotency_key: str) -> str:
        """Stage, upload the inputs, push the kernel (which starts it). Returns the job id.

        Each remote step is recorded before its call (`send_record`): the job, the hashes of
        its inputs, how far the send went. The key stays bound to the job and inputs of its
        first send, since they may be on Kaggle: another account or other inputs are refused
        under it, before any upload or push (`find` may already have asked Kaggle for the
        kernel's state). The job's folder is staged again before that comparison, so after
        such a refusal it holds the refused inputs until the job is submitted again with the
        first ones. A send that did not finish is taken up where it stopped:
        a kernel Kaggle already has is adopted (`find`); inputs that went up are not uploaded
        again; an upload that got no answer or a refusal is asked again, and Kaggle's answer
        that the dataset is already there means these inputs went up before. A dataset Kaggle
        has before any send under the key is recorded here is refused: what it holds is not
        known. A refusal Kaggle CLI prints with exit code 0 is a refusal.
        """
        existing = self.find(idempotency_key)
        if existing:
            return existing
        record = send_record(self.work_root, idempotency_key)
        earlier = _recorded(record)
        staged = stage(spec, idempotency_key, self.username, self.work_root)
        sent = {"job": staged["job_id"], "inputs": staged["manifest"]["inputs"]}
        if earlier and (earlier.get("job"), earlier.get("inputs")) != (sent["job"], sent["inputs"]):
            began = "with other inputs" if earlier.get("job") == sent["job"] else f"for {earlier.get('job')}"
            raise ExecutorError(f"a send under this key began {began}, which may have reached Kaggle: the key stays "
                                "bound to it. Send this job under another key (a new --attempt)")
        if not earlier or earlier.get("state") not in (PUSHING, PUSH_REFUSED):
            _record(record, sent, UPLOADING)
            code, said = self._run(["datasets", "create", "-p", str(staged["dataset_dir"]), "-r", "skip", "-t", "-q"])
            if _IN_USE in said.lower():
                if not earlier:
                    record.unlink()
                    raise ExecutorError(f"Kaggle already has the dataset {sent['job']}-in, and no send under this key is "
                                        "recorded here: what it holds is not known. Send the job under another key "
                                        "(a new --attempt), and delete that dataset if it is not wanted")
            elif code != 0 or _CREATE_ERROR in said.lower():
                _record(record, sent, UPLOAD_REFUSED)
                raise ExecutorError(f"the inputs could not be uploaded: {_said(said)}")
        _record(record, sent, PUSHING)
        push = ["kernels", "push", "-p", str(staged["kernel_dir"]), "-t", str(int(spec.timeout_s))]
        if spec.gpu:
            push += ["--accelerator", GPU]
        code, said = self._run(push)
        if code == 0 and _PUSH_ERROR in said.lower():
            _record(record, sent, PUSH_REFUSED)
        if code != 0 or _PUSH_ERROR in said.lower():
            raise ExecutorError(f"the kernel could not be pushed: {_said(said)}")
        # A good push is marked by SUBMITTED, not by the record, which keeps its state PUSHING.
        (self.work_root / slug(idempotency_key) / SUBMITTED).write_text(staged["job_id"], encoding="utf-8")
        return staged["job_id"]

    def find(self, idempotency_key: str) -> str | None:
        """The job sent under this key, or None when none was.

        From the local record once a push was answered with success. A push that got an
        error or no answer may have reached Kaggle all the same: Kaggle is then asked, and
        only then. A kernel it reports a state for is adopted and recorded, so it is never
        sent twice; one it says it does not have (a 404) was never started. Any other answer
        is an error that says what to do: nothing is sent again under the key until Kaggle
        says.
        """
        base = self.work_root / slug(idempotency_key)
        if (base / SUBMITTED).is_file():
            return (base / SUBMITTED).read_text(encoding="utf-8").strip()
        sent = _recorded(send_record(self.work_root, idempotency_key))
        if not sent or sent.get("state") != PUSHING:
            return None
        job = sent["job"]
        code, said = self._run(["kernels", "status", job])
        if code == 0 and _state(said):
            base.mkdir(parents=True, exist_ok=True)
            (base / SUBMITTED).write_text(job, encoding="utf-8")
            return job
        # The kernel's name is taken out first: an answer quotes it, and it may hold "404".
        if code != 0 and _NOT_FOUND.search(said.lower().replace(job.lower(), "")):
            return None
        raise ExecutorError(f"a push of {job} got an error or no answer, and Kaggle does not say whether it has the "
                            f"kernel ({_said(said)}). If the account has it, ask again later; if it has none, send "
                            f"the job under another key (a new --attempt), and delete the dataset {job}-in if it is "
                            "not wanted")

    def status(self, job_id: str) -> JobStatus:
        """The state of the kernel as `kernels status` says it, with the start of its answer as detail."""
        code, said = self._run(["kernels", "status", job_id])
        state = _state(said) if code == 0 else None
        if state is None:
            raise ExecutorError(f"the state of the kernel could not be read: {_said(said)}")
        return JobStatus(job_id, state, said.strip()[:200])

    def cancel(self, job_id: str) -> None:
        """Always refused: the CLI has no way to stop a running kernel."""
        raise NotSupported("the Kaggle CLI documents no way to stop a running kernel; stop it on the site")

    def collect(self, job_id: str, destination: Path) -> list[Collected]:
        """Download what the job left and check it against what its bootstrap recorded."""
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        code, said = self._run(["kernels", "output", job_id, "-p", str(destination), "-o", "-q"])
        if code != 0:
            raise ExecutorError(f"the output could not be downloaded: {_said(said)}")
        return validate_return(self.work_root / job_id.split("/", 1)[1], destination)
