"""An agent-written model, run and recorded: the side that holds the database.

    inputs = load_inputs(protocol_dir, home, data="real")
    ids = setup_project(db, "dlinear-etth1-h96-agents", inputs)
    summary = execute(db, home, ids["project_id"], approval_id, workspace, inputs, runner)

`execute` takes an execution the owner approved at gate 3 and does, in this order:

  1. checks that the working copy is still the code that was approved, and moves the
     approval to "executing" (`approvals.authorize_execution`: a changed artifact or a
     changed protocol cancels the approval instead);
  2. copies the files of `analyses/agents/` once into a folder only the owner opens, checks
     that the copy is the approved code, and builds from that copy, for each seed, the three
     folders of a job: the code (those files and the entry file), the data (the rows of
     training and validation, and the job description) and an empty output folder;
  3. hands them to a runner, which is the disposable container in real use, and talks to
     the job through it: the test inputs go to the job one window at a time, in time
     order, each after the answer to the last was read (agentjob.py). Every seed is a job
     of its own, so nothing a model kept from one seed reaches the next; the runner's time
     limit is still for the whole execution, and each seed's job gets what the ones before
     it left. What the job says
     of itself (its training, or why it stopped) comes on the same stream; the host reads
     no file the job wrote. In the container the job's output folder is in memory, of a
     fixed size, and the host's output folder holds only the host's note of a failure;
  4. records the predictions the job answered. Everything that makes them evidence happens
     here, outside the container, with the true values (the job sees a test row only in
     the input of a later window, after it answered for the windows that row is a target
     of): the table, its contract, the hashes, the metrics recomputed from the saved file,
     the leak checks, and the run, artifact and metric rows;
  4b. runs the naive baseline of the protocol (Repeat) on the same test windows, by
     code, and the protocol's statistical comparison of the agent's model against it.
     The comparison is recorded as exploratory, never confirmatory: the model was
     written by an agent and the experiment is assisted;
  5. writes a summary of the execution and moves the approval to "completed", or to
     "failed" with the reason.

`conclude` then turns a completed execution into claims tied to their metrics, has the
deterministic devil's advocate challenge them, and asks for gate 4. It writes no claim
when a leak check found something.

The agents' experiment lives in a project of its own (ADR-027) and every run of it is
marked assisted and exploratory. Each run is recorded by `localrun.execute`, the path the
pilot and a study's grid record their runs by.

Three runners: `docker_runner` (the container, for code an agent wrote), `process_runner`
(a child process started the way the container starts it, without its isolation: for tests
and trials) and `in_process` (a thread of this process: for the tests and the example model;
not a boundary, since the model's code then shares the process that holds the database and
the host's side of the stream).

A job that fails goes back to the programmer (`ModelFailed`) when its model is the cause: an
error of the model's code or of its interface, a process the model ended before its last
word (with exit code 0, or with an exit code of its own once the harness had said it was
loading the model's file: `agentjob.READY`), or the container's memory limit. A job that could
not run (no container, the time limit, a stop from outside, a process that ended before the
harness said anything) is the owner's to look at (`AgentRunError`). The host's note of a
failure says which the host saw (`cause`), read from how the process ended:

  start       `docker` cannot be started; or, with nothing said by the harness, docker's own
              error code (125: no such image, no daemon) or a command the image cannot run
              (126, 127)
  time_limit  the host's limit; exit code 124 (`timeout` in the container); 137 at the end of
              the limit's grace
  memory      137 when the container says its memory limit killed it: the model's
  killed      137 otherwise; an end by a signal that stops a process from outside (hangup,
              interrupt, quit, kill, terminate: 129, 130, 131, 137, 143 from a container, a
              child process ended by one of them); 125 once the harness had spoken (docker
              lost the container)
  exit        any other end: the process ended by itself, with a code of its own or by a
              fault of its own code (a segmentation fault, an abort). The model's when the
              harness had said it was loading the model's file; otherwise the owner's

A model that sends itself a stop signal, or ends with 124, 125 or 137, is read as stopped: what
the exit code cannot show to be the model's own doing is not counted against the model.

Tests: on synthetic data, with the job in-process and in a child process, with models that
try to reach the test targets, and with jobs that leave links and FIFOs where the host
writes. `docker_runner` is tested for the command it builds, for what it makes of the exit
codes (124, 125 to 127, 137 with and without the container's memory report, the stop signals;
`docker` is replaced, since no container ends that way in a test), for the time a seed's
container is given (what the seeds before it left; with `process_runner`, a job is stopped
when two seeds together pass the limit), and, with a stand-in for `docker` that starts the same
entry file as a local process, for the stream. tests/test_agentrun_image.py runs the example
model in the project's image. Nothing here runs on the real dataset.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import shutil
import subprocess  # nosec B404 - fixed argv, no shell
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import BinaryIO

import numpy as np

from . import (
    agentjob,
    approvals,
    audit,
    conclusions,
    contracts,
    leakage,
    localrun,
    metrics,
    results,
    store,
)
from . import protocol as protocol_mod
from .codestate import code_state, environment, working_copy_sha256
from .data import fetch
from .data.ett import ETT_COLUMNS, load_ett
from .data.synthetic import make_series
from .data.windows import Split, prepare, proportional_split
from .db import Database
from .executors.base import JobSpec
from .executors.local_docker import ask_docker, build_command, container_name
from .hashing import sha256_bytes, sha256_file, sha256_tree
from .ids import new_id
from .models.naive import repeat_last
from .provenance import Provenance
from .security.redact import READ_PAST_CUT, redact, redact_and_cut
from .security.untrusted_files import read_plain, write_new
from .stats.contract import Design, Unit
from .stats.contract import run as run_stat

ACTOR = "tool:agentrun"
MODEL_DIR = "analyses/agents"
ENTRY_FILE = "run_job.py"              # the file a job starts by, in its code folder; it holds agentjob.ENTRY
MODEL_NAME = "AgentModel"
BASELINE_NAME = "Repeat"
JOB_IMAGE = "auditpapers-cpu:1"       # built from the Dockerfile at the root of the repository
JOB_OUT_MB = 256                      # the job's output folder in the container, in memory
NOTE_FILE = agentjob.ERROR_FILE       # the host's note of a failed job, in the host's out folder
_NOTE_LIMIT = 64 * 1024
# What the host does with a running job: it is given the job's standard input and output.
# A talk may also carry ``started``, true once the harness said on the stream that it was loading
# the model's file (`agentjob.Feed` has it); `docker_runner` reads it with a default of False, to
# tell a container that never ran the harness from one that lost the job. A talk without it
# (`gridrun`'s probe) is read as one that never heard that word.
Talk = Callable[[BinaryIO, BinaryIO], None]
# A runner starts the job of one seed on its three folders (code, data, out), lets ``talk``
# speak with it while it runs, and says whether it ended well. A runner may also carry:
#   timeout_s, within(seconds)  its time limit, and a runner like it with less (`_carrying` sets
#                               them); `_sharing` splits an execution's limit among its seeds
#                               through them, and leaves a runner without them as it is
#   image_id()                  the id of the image its containers start (`docker_runner` sets it);
#                               `gridrun` reads it for the record of a run
# A plain function with none of them (`in_process`, a test's runner) is a runner too: every
# reader asks for these attributes with `getattr` and a default.
Runner = Callable[[Path, Path, Path, Talk], bool]
_STDERR_KEPT = 64 * 1024              # the end of what a job writes to standard error
# The signals a process is stopped with from outside in ordinary use: hangup, interrupt, quit,
# kill, terminate (`docker stop` sends 15, then 9; the kernel's memory killer sends 9). A process
# ended by one of them was stopped, as far as the host can tell. A fault of the process's own
# code (a segmentation fault, an abort) is not in the list: nobody stops a process with those.
_STOP_SIGNALS = (1, 2, 3, 9, 15)
_DOCKER_ERROR = 125                   # `docker run` ends with it for an error of docker's own
_NOT_RUN = (126, 127)                 # the command of the container cannot be invoked, or is not found
_FAILURE_READ = 4096                  # how much of the account of a failure is read: the harness and the host say less
# What a passed leak report vouches for, written beside it in the summary.
LEAK_SCOPE = ("the project's preparation of the data and the table of predictions; the model's "
              "code is not examined: the harness sends it each test input only after its answers "
              "to the windows before it")


class AgentRunError(RuntimeError):
    """The execution cannot start or cannot be trusted as configured."""


class ModelFailed(AgentRunError):
    """The agent's model failed inside the job: its own error, or a broken interface.

    This is a defect of the code that was written, so the flow sends it back to the
    programmer as a finding. A job that could not run at all (no container, a time
    limit) is not this. The name of the class starts the approval's reason
    (`execute`) and `flow.MODEL_FAILED` reads it there as text: the class is not renamed alone.
    """


@dataclass(frozen=True)
class Inputs:
    """The cell to run, read by code from the protocol and the stored data."""

    body: dict
    protocol_sha256: str
    protocol_signed: bool
    values: np.ndarray
    split: Split
    lookback: int
    horizon: int
    seeds: tuple
    channels: tuple
    dataset_sha256: str
    dataset_row: dict
    data_kind: str
    deviations: tuple = field(default_factory=tuple)


def _read_from_folder(protocol_dir: str | Path, read, *args):
    """What ``read(*args)`` returns from the protocol folder, or `AgentRunError` when it cannot be read.

    A body outside its contract, a syntax error, a damaged lock and a path that cannot be opened
    reach here as ValueError or OSError. A file that is not there is left as FileNotFoundError:
    the caller says which file the folder lacks.
    """
    try:
        return read(*args)
    except FileNotFoundError:
        raise
    except (OSError, ValueError) as error:
        raise AgentRunError(f"the protocol folder {protocol_dir} cannot be read: {error}") from error


def load_inputs(protocol_dir: str | Path, home: str | Path, *, data: str = "real",
                synthetic_rows: int = 2400, overrides: dict | None = None) -> Inputs:
    """Read the protocol and the series. Real data needs a signed protocol and stored data.

    `AgentRunError` for a folder that cannot be read or an input that is refused; FileNotFoundError
    for a file the folder lacks.
    """
    proto = _read_from_folder(protocol_dir, protocol_mod.load, Path(protocol_dir))
    body = proto.body
    channels = tuple(body["task"]["features"])
    overrides = dict(overrides or {})
    deviations = []
    if data == "real":
        if overrides:
            raise AgentRunError("overrides are not accepted on real data")
        if not proto.signed:
            raise AgentRunError("the protocol is not signed")
        if list(channels) != ETT_COLUMNS:
            # The names label the predictions and the loader gives the values: they must be the same list.
            raise AgentRunError(
                f"the features of the protocol are not the columns the loader of the dataset returns, in "
                f"its order: {list(channels)} is written, {ETT_COLUMNS} is read")
        manifest = _read_from_folder(protocol_dir, contracts.load_yaml, Path(protocol_dir) / body["dataset"],
                                     "dataset_manifest")
        path = fetch.locate(home, manifest)
        if path is None:
            raise AgentRunError("dataset not found in the bronze layer: run "
                                "`auditpapers data fetch` first")
        _, values = load_ett(path)
        if len(values) != manifest["shape"]["rows"]:
            raise AgentRunError("the dataset does not have the rows its manifest declares")
        split, dataset_sha = proto.split, manifest["sha256"]
        row = {"name": manifest["name"], "kind": "real", "license": manifest["license"],
               "origin": manifest["origin"]["url"], "split_json": split.to_dict()}
    elif data == "synthetic":
        values = make_series(synthetic_rows, len(channels), seed=0)
        split = proportional_split(len(values))
        dataset_sha = sha256_bytes(np.ascontiguousarray(values).tobytes())
        origin = f"auditpapers.data.synthetic.make_series(n_rows={synthetic_rows}, seed=0)"
        row = {"name": f"synthetic-{synthetic_rows}", "kind": "synthetic",
               "license": "generated", "split_json": split.to_dict(), "origin": origin}
        deviations.append("synthetic data: exercises the system and says nothing about the "
                          "paper")
    else:
        raise AgentRunError("data must be 'real' or 'synthetic'")
    if set(overrides) - {"lookback", "horizon", "seeds"}:
        raise AgentRunError("unknown overrides")
    if overrides:
        deviations.append(f"parameters changed from the protocol: "
                          f"{json.dumps(overrides, sort_keys=True)}")
    return Inputs(
        body=body, protocol_sha256=proto.sha256, protocol_signed=proto.signed,
        values=np.ascontiguousarray(values, dtype=np.float64), split=split,
        lookback=int(overrides.get("lookback", proto.lookback)),
        horizon=int(overrides.get("horizon", proto.horizon)),
        seeds=tuple(int(seed) for seed in overrides.get("seeds", body["seeds"])),
        channels=channels, dataset_sha256=dataset_sha, dataset_row=row, data_kind=data,
        deviations=tuple(deviations))


def setup_project(db: Database, name: str, inputs: Inputs) -> dict:
    """The project of the agents' experiment, with its protocol and dataset. Repeat-safe."""
    prov = Provenance(ACTOR, f"protocol:{inputs.protocol_sha256}", run_ref=new_id("pip"))
    with db.tx():
        project_id = store.ensure_project(db, name, prov)
        dataset_id = store.get_or_create(
            db, "dataset", {"project_id": project_id, "sha256": inputs.dataset_sha256},
            inputs.dataset_row, prov)
        protocol_id = store.get_or_create(
            db, "protocol", {"project_id": project_id, "sha256": inputs.protocol_sha256},
            {"name": inputs.body["id"], "version": inputs.body["version"],
             "signed": inputs.protocol_signed, "body_json": inputs.body}, prov)
    return {"project_id": project_id, "dataset_id": dataset_id, "protocol_id": protocol_id}


def _talk(talk: Talk, to_job, from_job) -> str | None:
    """Let the host speak with the job. Returns how the stream broke, or None; closes both ends."""
    try:
        talk(to_job, from_job)
    except (OSError, agentjob.StreamError) as error:
        return f"{type(error).__name__}: {error}"
    finally:
        for end in (to_job, from_job):
            with contextlib.suppress(OSError, ValueError):
                end.close()
    return None


def _ended(out_dir: Path, code: int, stderr_tail: str, broken: str | None, *,
           account: str | None = None, cause: str = "exit", error: str = "JobFailed", where: str = "container") -> bool:
    """Whether the job ended well. When it did not, the host writes its note of why.

    ``stderr_tail`` is the end of the job's standard error; ``account`` is the host's own
    account of the end (a limit, a stop, a container that could not start), when it has one,
    and ``cause`` its name in the note ("start", "time_limit", "memory", "killed"; the
    module's docstring says which end is read as which); a process that
    ended by itself is "exit", and `job_failure` tells whose end that was. The note is a new
    file of the host's: whatever the job left at its name (a link, a FIFO) is removed first,
    never written through. A job that ends with exit code 0 before the stream ended was ended
    by the model's own code (the harness ends with 0 only after the last window): that note
    names the model, and the flow sends it back to the programmer.
    """
    if code == 0 and broken is None and account is None:
        return True
    if code == 0 and account is None:
        error, where = "EndedEarly", "model"
        account = ("the job ended with exit code 0 before it answered every test window: the "
                 "model's code ended its process")
    parts = [account or f"exit code {code}"]
    if broken:
        parts.append(f"the stream broke: {broken}")
    if stderr_tail.strip():
        # Redacted before it is cut (security/redact.py): the cut may fall in a secret the job printed.
        end = redact(stderr_tail.strip()[-(300 + READ_PAST_CUT):])[0][-300:]
        parts.append(f"standard error ended with: {end}")
    # A note that cannot be written (a process the job left behind keeps a name taken) leaves
    # the failure without its reason; it is still a failure.
    with contextlib.suppress(OSError):
        write_new(out_dir, NOTE_FILE, json.dumps({
            "error": error, "message": "; ".join(parts)[:800], "where": where,
            "cause": cause, "interface": False}, sort_keys=True).encode("utf-8"))
    return False


def host_note(out_dir: Path) -> dict | None:
    """The host's note of a failed job, read as a plain file only (never through a link)."""
    try:
        found = json.loads(read_plain(out_dir, NOTE_FILE, limit=_NOTE_LIMIT).decode("utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {"error": "JobFailed", "where": "container",
                "message": "the host's note of the failure cannot be read"}
    return found if isinstance(found, dict) else None


def job_failure(out_dir: Path, feed: agentjob.Feed | None = None) -> AgentRunError:
    """Why a job failed, as the error to raise.

    What the job said on the stream comes first: it is the job's own account. Said after the
    harness's word that it was loading the model's file (``feed.started``), it is the model's
    side (`ModelFailed`); said before that word, it is the harness's own failure
    (`AgentRunError`).

    Then the host's note. It is the model's side when it says so (`where` is not "container").
    It is the model's side too when it says the process ended by itself (`cause` is "exit": no
    limit, no stop signal, no error of docker's own, a process that did start) after the
    harness had said on the stream that it was loading the model's file (``feed.started``):
    only the model's code runs between that word and the last one, so it ended the process
    (`os._exit`, a crash).

    Anything else is the owner's (`AgentRunError`): the container, a stop from outside, or a
    process that ended before the harness said anything.
    """
    said = feed.failed if feed is not None and feed.failed is not None else None
    from_job = said is not None
    if said is None:
        said = host_note(out_dir)
    if said is None:
        return AgentRunError("the job ended without predictions and without saying why")
    loaded = feed is not None and feed.started
    error, where = str(said.get("error", "JobFailed"))[:100], str(said.get("where", "?"))[:200]
    message = str(said.get("message", ""))
    if from_job:
        # A failure said before the harness's READY came from the harness itself (the split leaves
        # no training window, a job file that cannot be read): no model code had run, so it is
        # not the programmer's to repair.
        model_side = loaded
    else:
        if where == "container" and said.get("cause") == "exit" and loaded:
            error, where = "EndedEarly", "model"
            message = f"the model's code ended the job's process before its last word: {message}"
        model_side = where != "container"
    # What a model raised or printed may quote a credential. It is redacted before it is shortened,
    # so that no cut leaves the beginning of one in the reason (security/redact.py).
    text = _shortened(redact_and_cut(f"{error} at {where}: {message}", _FAILURE_READ))
    return ModelFailed(text) if model_side else AgentRunError(text)


# The reason an approval keeps (not the audit log's limit).
APPROVAL_REASON_CHARS = 400


def _shortened(text: str, size: int = APPROVAL_REASON_CHARS - 20) -> str:
    """At most ``size`` characters, its beginning and its end: the cause comes first and the
    job's last words last. The default leaves room for the class name `execute` writes before
    it ('AgentRunError: ' is 15 characters) inside the approval's reason."""
    if len(text) <= size:
        return text
    head = size // 3
    return f"{text[:head]} [...] {text[-(size - head - 7):]}"


def in_process(code_dir: Path, data_dir: Path, out_dir: Path, talk: Talk) -> bool:
    """A runner without a container or a process of its own: the job runs in a thread here.

    For the tests and for the project's own example model (`job_trial`). It is not a
    boundary: the model's code runs in the process that holds the database and the host's
    side of the stream, and a model that searches this process finds the test rows there.
    Code an agent wrote runs in the container (`docker_runner`).
    """
    job_reads, host_writes = os.pipe()
    host_reads, job_writes = os.pipe()
    ended: list[dict | None] = []

    def job():
        ended.append(agentjob.answer(code_dir, data_dir, os.fdopen(job_reads, "rb"),
                                     os.fdopen(job_writes, "wb")))

    thread = threading.Thread(target=job, name="agentjob", daemon=True)
    thread.start()
    broken = _talk(talk, os.fdopen(host_writes, "wb"), os.fdopen(host_reads, "rb"))
    thread.join()
    if ended and ended[0] is None:
        return _ended(out_dir, 0, "", broken)
    # What the job's process would write last on its standard error (`agentjob.main`).
    words = ended[0] if ended else None
    said = f"{words['error']} at {words['where']}: {words['message']}" if words else ""
    return _ended(out_dir, 1, said, broken)


def _converse(argv: list[str], talk: Talk, *, limit_s: float, stop: Callable[[], object],
              env: dict | None = None, cwd: Path | None = None) -> tuple[int, str, str | None, bool]:
    """Start a job, let the host speak with it, and wait for its end, within ``limit_s``.

    Returns the exit code, the end of what the job wrote to standard error (undecodable
    bytes replaced), how the stream broke (or None), and whether the limit ended it. Standard
    error is read as it comes and only its end is kept, so a talkative model neither blocks
    on a full pipe nor fills this process's memory. At the limit, the process started here
    is killed first and ``stop`` is called after it, with a limit of its own.
    """
    process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,  # nosec B603
                               stderr=subprocess.PIPE, env=env, cwd=cwd)
    kept = bytearray()

    def drain():
        for chunk in iter(lambda: process.stderr.read1(_STDERR_KEPT), b""):
            kept.extend(chunk)
            del kept[:-_STDERR_KEPT]

    reading = threading.Thread(target=drain, name="agentjob-stderr", daemon=True)
    reading.start()
    late = threading.Event()

    def at_the_limit():
        late.set()
        # The local process first: this limit is for a docker that no longer answers, and a
        # `docker kill` that waited on it would leave the client alive and the wait without end.
        with contextlib.suppress(OSError):
            process.kill()
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            stop()

    timer = threading.Timer(limit_s, at_the_limit)
    timer.daemon = True
    timer.start()
    try:
        broken = _talk(talk, process.stdin, process.stdout)
        code = process.wait()
    finally:
        timer.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()
        reading.join(timeout=10)       # a process the job started may still hold standard error
        if not reading.is_alive():
            process.stderr.close()
    return code, bytes(kept).decode("utf-8", "replace"), broken, late.is_set()


def process_runner(*, timeout_s: int = 600) -> Runner:
    """A runner that starts the job as a child process of this Python, as the container does.

    The same entry file, stream and time limit as `docker_runner`, without its isolation:
    for the tests of the stream and for trials. It is not a sandbox (the child has this
    user's files and network); it is given no environment but what Python needs to start,
    and it imports the project's code from where this process imports it. Its working
    folder is the job's output folder. Like `docker_runner`, it carries its limit
    (``timeout_s``) and gives a runner with less (``within``): the seeds of an execution
    share the limit (`_sharing`). A child ended by a signal that stops a process from outside
    (`_STOP_SIGNALS`) is noted as killed, not as a process that ended by itself.
    """
    source = str(Path(__file__).resolve().parents[1])

    def limited(limit: float) -> Runner:
        def run(code_dir: Path, data_dir: Path, out_dir: Path, talk: Talk) -> bool:
            env = {name: os.environ[name] for name in ("PATH", "SYSTEMROOT") if name in os.environ}
            env.update(PYTHONPATH=source, PYTHONDONTWRITEBYTECODE="1")
            argv = [sys.executable, str(Path(code_dir) / ENTRY_FILE), str(code_dir),
                    str(data_dir), str(out_dir)]
            try:
                code, said, broken, late = _converse(argv, talk, limit_s=limit, stop=lambda: None,
                                                     env=env, cwd=out_dir)
            except OSError as error:
                return _ended(out_dir, 1, "", None, account=f"the job could not be started: {error}",
                              cause="start")
            if late:
                return _ended(out_dir, code, said, broken, cause="time_limit",
                              account=f"stopped after {_limit_said(limit, timeout_s)}")
            if -code in _STOP_SIGNALS:                # a child a signal ended has minus its number
                return _ended(out_dir, code, said, broken, cause="killed",
                              account=f"{_stopped_by(-code)} (exit code {code})")
            return _ended(out_dir, code, said, broken)

        return _carrying(run, limit, limited)

    return limited(timeout_s)


def _stopped_by(number: int) -> str:
    """The host's account of a process ended by a signal that stops one from outside."""
    return (f"stopped by signal {number}, which the job's own code is not known to have sent: "
            "from outside, as far as the host can tell")


def _limit_said(limit: float, whole: float) -> str:
    """The limit a job was given, in words: the runner's, or what the seeds before it left."""
    if limit >= whole:
        return f"the {whole:g} s limit"
    return f"the {int(limit)} s left of the execution's {whole:g} s limit"


def _carrying(run, limit: float, limited) -> Runner:
    """``run``, which knows its time limit (``timeout_s``) and how to give a runner with less
    (``within(seconds)``)."""
    run.timeout_s = limit
    run.within = lambda seconds: limited(min(limit, seconds))
    return run


def _sharing(runner: Runner) -> Runner:
    """The runner of the seeds of one execution, which share its time limit.

    Each seed is a job of its own; the limit is still for the execution, as when one job held
    every seed: each job is given what the jobs before it left. A runner that does not carry a
    limit (``timeout_s`` and ``within``: a test's, `in_process`) is returned as it is.
    """
    within, whole = getattr(runner, "within", None), getattr(runner, "timeout_s", None)
    if within is None or whole is None:
        return runner
    spent = 0.0

    def run(code_dir: Path, data_dir: Path, out_dir: Path, talk: Talk) -> bool:
        nonlocal spent
        left = whole - spent
        if left < 1:
            return _ended(out_dir, 1, "", None, cause="time_limit",
                          account=f"not started: the seeds before it used the execution's "
                                f"{whole:g} s limit")
        started = time.monotonic()
        try:
            return within(left)(code_dir, data_dir, out_dir, talk)
        finally:
            spent += time.monotonic() - started

    return run


def docker_runner(image: str = JOB_IMAGE, *, timeout_s: int = 3600, cpus: float = 2.0,
                  memory_mb: int = 4096) -> Runner:
    """A runner that starts the job in a disposable container with no network.

    The isolation is the executor's (`local_docker.build_command`): no network, read-only
    root, no capabilities, an unprivileged user, the code and the data mounted read-only,
    and the job's output folder in memory (`JOB_OUT_MB`): the host's output folder is not
    given to the container, and what the job writes cannot fill the host's disk.
    The container's standard input stays open: the stream goes through it and through its
    standard output. The time limit is kept twice: inside the container, by `timeout`, and
    here, a minute later, for a container that would not even start its clock.

    ``timeout_s`` is the limit of one execution: its seeds, one container each, share it
    (`_sharing` gives each container what the ones before it left, through ``within``). The
    study grid calls the runner once per job, and there it is the limit of each job.

    How the container ended is read from its exit code by `_container_end`.
    """

    def limited(limit: float) -> Runner:
        deadline = max(1, int(limit))

        def run(code_dir: Path, data_dir: Path, out_dir: Path, talk: Talk) -> bool:
            key = new_id("job")
            spec = JobSpec(run_id=key, code_dir=str(code_dir), entrypoint=ENTRY_FILE,
                           code_sha256=sha256_tree(code_dir, patterns=("*.py",)),
                           data_dir=str(data_dir), cpus=cpus, memory_mb=memory_mb,
                           timeout_s=deadline)
            the_limit = _limit_said(deadline, timeout_s)
            try:
                started = time.monotonic()
                code, said, broken, late = _converse(
                    build_command(spec, out_dir, key, image=image, python_entrypoint=True,
                                  deadline_s=deadline, interactive=True, out_tmpfs_mb=JOB_OUT_MB),
                    talk, limit_s=deadline + 60,
                    stop=lambda: ask_docker(["docker", "kill", container_name(key)]))
                # Read while the container still exists: its memory report is asked of docker.
                cause, account, error, where = _container_end(
                    code, took=time.monotonic() - started, deadline=deadline, late=late,
                    loading=bool(getattr(talk, "started", False)),
                    killed_for_memory=lambda: _killed_for_memory(key), memory_mb=memory_mb,
                    the_limit=the_limit)
            except OSError as failure:
                said, code, broken = "", 1, None
                cause, account = "start", f"docker could not be started: {failure}"
                error, where = "JobFailed", "container"
            finally:
                with contextlib.suppress(OSError):
                    ask_docker(["docker", "rm", "--force", container_name(key)])
            return _ended(out_dir, code, said, broken, account=account, cause=cause, error=error,
                          where=where)

        run = _carrying(run, limit, limited)
        run.image_id = lambda: image_id(image)      # what the tag names now, for the record of a run
        return run

    return limited(timeout_s)


def _container_end(code: int, *, took: float, deadline: int, late: bool, loading: bool,
                   killed_for_memory: Callable[[], bool], memory_mb: int,
                   the_limit: str) -> tuple[str, str | None, str, str]:
    """How a container ended, read from its exit code: the ``cause``, ``account``, ``error`` and
    ``where`` of the host's note (`_ended`).

    ``took`` is how long the container ran, ``deadline`` its limit in seconds and ``late``
    whether the host's own limit ended it; ``loading`` is whether the harness had said on the
    stream that it was loading the model's file; ``killed_for_memory`` asks docker whether the
    container's memory limit killed it, and is asked only for a 137 that is not the time limit.

    The tests are made in this order, and the order is the rule. The host's limit comes first.
    Exit code 124 is the time limit (`timeout`). 137 is a kill: by the memory limit when the
    container says so (`docker inspect`), which goes back to the programmer; by `timeout` after
    its grace when the limit was reached; otherwise the owner is told it was killed and when.
    The other signals that stop a container from outside (`docker stop` sends 15: exit code 143)
    are a kill too. 125 is docker's own error: the container did not start when the harness had
    said nothing (no such image, no daemon), and was lost when it had. 126 and 127 with nothing
    said are a command the image cannot run. Every other code is the process's own (`exit`,
    with no account of the host's).
    """
    if late:
        return "time_limit", f"stopped after {the_limit}", "JobFailed", "container"
    inside = f"stopped inside the container after {the_limit}"
    if code == 124:                                     # ended by `timeout` in the container
        return "time_limit", inside, "JobFailed", "container"
    if code == 137 and killed_for_memory():
        account = f"killed by the container's memory limit of {memory_mb} MB"
        return "memory", account, "MemoryLimit", "model"
    if code == 137 and took >= deadline:                # `timeout` killed it after its grace
        return "time_limit", inside, "JobFailed", "container"
    if code == 137:
        account = (f"killed (exit code 137) after {took:.0f} s, before {the_limit}; the container "
                 f"does not say it reached its memory limit of {memory_mb} MB")
        return "killed", account, "JobFailed", "container"
    if code - 128 in _STOP_SIGNALS:                     # a signal ends a container with 128 + n
        account = (f"{_stopped_by(code - 128)} (exit code {code}), after {took:.0f} s, "
                 f"before {the_limit}")
        return "killed", account, "JobFailed", "container"
    if code == _DOCKER_ERROR and not loading:
        account = (f"docker could not start the container (its own exit code {code}: no such image, "
                 f"or no daemon)")
        return "start", account, "JobFailed", "container"
    if code == _DOCKER_ERROR:
        account = (f"docker lost the container after {took:.0f} s (its own exit code {code}), "
                 f"before {the_limit}")
        return "killed", account, "JobFailed", "container"
    if code in _NOT_RUN and not loading:
        account = (f"the job's command could not be run in the container (exit code {code}: the "
                 f"image cannot run it)")
        return "start", account, "JobFailed", "container"
    return "exit", None, "JobFailed", "container"


def _answer(done) -> str:
    """What docker printed in answer to a question, as text without the spaces around it."""
    said = done.stdout
    if isinstance(said, bytes):
        return said.decode("utf-8", "replace").strip()
    return str(said or "").strip()


def image_id(image: str) -> str | None:
    """The id Docker gives the image a tag names now (`sha256:...`), or None when it cannot be
    asked. A tag moves at every build; the id says which build ran. Nothing is pulled."""
    try:
        done = ask_docker(["docker", "image", "inspect", "--format", "{{.Id}}", image])
    except OSError:
        return None
    if done is None:
        return None
    said = _answer(done)
    return said[:80] if done.returncode == 0 and said.startswith("sha256:") else None


def _killed_for_memory(key: str) -> bool:
    """Whether Docker says the container of ``key`` was killed by its memory limit."""
    try:
        done = ask_docker(["docker", "inspect", "--type", "container", "--format",
                           "{{.State.OOMKilled}}", container_name(key)])
    except OSError:
        return False
    return done is not None and done.returncode == 0 and _answer(done) == "true"


def job_files(workspace: str | Path) -> list[Path]:
    """The files of a working copy that a job runs: the regular Python files directly in the
    model folder, in name order. A link is not one of them, nor a file in a folder below. The
    one statement of the rule: the job is built from this list, and a review that must cover
    every file the job runs reads it too."""
    source = Path(workspace) / MODEL_DIR
    if not source.is_dir():
        return []
    return [path for path in sorted(source.glob("*.py")) if path.is_file() and not path.is_symlink()]


def job_folders(job_dir: Path) -> tuple[Path, Path, Path]:
    """A job's folder made new, the owner's alone (0700), with its three empty folders: code, data, out.

    Whatever a job of the same name left there is removed first.
    """
    if job_dir.exists():
        shutil.rmtree(job_dir)
    job_dir.parent.mkdir(parents=True, exist_ok=True)
    job_dir.mkdir(mode=0o700)
    code, data, out = job_dir / "code", job_dir / "data", job_dir / "out"
    for folder in (code, data, out):
        folder.mkdir()
    return code, data, out


def _build_job(job_dir: Path, workspace: Path, inputs: Inputs, seed: int) -> tuple[Path, Path, Path]:
    """The folders of the job of one seed: the model's files, the rows before the test, out.

    The job's folder is the owner's alone (0700): the rows and the model's code are read by
    no other user of the machine. The container reaches the code and the data through its
    read-only mounts, not through this folder.
    """
    code, data, out = job_folders(job_dir)
    for path in job_files(workspace):
        shutil.copyfile(path, code / path.name)
    (code / ENTRY_FILE).write_text(agentjob.ENTRY, encoding="utf-8")
    agentjob.write_data(data, inputs.values, inputs.split, inputs.lookback, inputs.horizon, seed)
    return code, data, out


def _approved_copy(workspace: Path, kept: Path, approved_sha256: str) -> Path:
    """The model's files, copied once for every seed of an execution, as a working copy of their own.

    The seeds run one after another, each up to the whole time limit after the one before: copied
    from the working copy each time, a file changed in between (an edit, another flow run on the
    same copy) would run for the later seeds under the approved hash. Here they are copied once,
    and the working copy is hashed again AFTER the copy: if it is still the approved code, what
    was copied is the approved code.
    """
    if kept.exists():
        shutil.rmtree(kept)
    kept.parent.mkdir(parents=True, exist_ok=True)
    (kept / MODEL_DIR).mkdir(parents=True, mode=0o700)
    for path in job_files(workspace):
        shutil.copyfile(path, kept / MODEL_DIR / path.name)
    if working_copy_sha256(workspace) != approved_sha256:
        raise AgentRunError("the working copy changed after the execution was authorized: "
                            "the files copied for the job are not known to be the approved code")
    return kept


def _run_seed(runner: Runner, job_dir: Path, workspace: Path, inputs: Inputs, seed: int,
              x_test: np.ndarray) -> tuple[np.ndarray, object]:
    """The job of one seed, run and read back: its predictions and what its training said."""
    code_dir, data_dir, out_dir = _build_job(job_dir, workspace, inputs, seed)
    if not (code_dir / agentjob.MODEL_FILE).is_file():
        raise AgentRunError(f"the working copy has no {MODEL_DIR}/{agentjob.MODEL_FILE}")
    feed = agentjob.Feed(x_test, inputs.horizon)
    if not runner(code_dir, data_dir, out_dir, feed) or feed.failed is not None:
        raise job_failure(out_dir, feed)
    if not feed.complete:
        raise AgentRunError("the job said it ended well and did not answer every test window")
    training = feed.info.get("training")
    if training is not None and not isinstance(training, dict):
        # The harness sends None or a dict: anything else was written by the model's code.
        raise ModelFailed("the job's last word says its training was neither nothing nor a dict")
    return feed.predicted, training


def execute(db: Database, home: str | Path, project_id: str, approval_id: str,
            workspace: str | Path, inputs: Inputs, runner: Runner, *,
            executor_name: str = "in-process") -> dict:
    """Run the approved code and record what it predicted. Returns the summary."""
    home, workspace = Path(home), Path(workspace)
    approval = approvals.get(db, approval_id)
    if approval["project_id"] != project_id or approval["gate"] != 3:
        raise AgentRunError("that is not an execution request of this project")
    scale = inputs.body.get("metric_scale", localrun.SCALE)
    if scale != localrun.SCALE:
        # As `localrun` refuses it, and before anything is written: the approval stays as it is.
        raise AgentRunError(f"the metrics are computed on the {localrun.SCALE} series: labelled '{scale}', "
                            "they would claim a scale the numbers are not on")
    prov = Provenance(ACTOR, f"execution:{approval_id}", run_ref=new_id("pip"))
    bundle = {**approval["bundle"], "code": working_copy_sha256(workspace),
              "data": inputs.dataset_sha256}
    # A working copy, a dataset or a protocol that changed since the approval cancels it.
    approvals.authorize_execution(db, approval_id, bundle=bundle, cost_usd=0.0,
                                  protocol_sha256=inputs.protocol_sha256, prov=prov)
    job_dir = home / "agent-jobs" / approval_id
    try:
        summary = _run_and_record(db, home, project_id, approval, workspace, inputs, runner,
                                  executor_name, job_dir, prov)
    except BaseException as error:
        # Also an interruption (Ctrl+C, a closed window): an approval left in "executing"
        # would look like a run that is still going, for ever.
        # The reason quotes what the model's code raised: it is redacted before it is cut, so that a
        # secret a cut falls in leaves no beginning behind (security/redact.py).
        whole = localrun.failure_text(error)
        # The error raised stays this one: a failure to write it down (a busy database) is not
        # raised in its place, as `localrun.end_failed` does for a run. An approval the owner
        # already closed meanwhile (`retry_execution` with nothing running) is left as it is.
        with contextlib.suppress(Exception), db.tx():
            if approvals.get(db, approval_id)["state"] == "executing":
                approvals.transition(db, approval_id, "failed", prov, redact_and_cut(whole, APPROVAL_REASON_CHARS))
            # The audit log keeps a string of up to `audit.MAX_STRING` characters as words and a
            # longer one as its hash only: the reason is cut to that there (the approval keeps the
            # longer one).
            audit.append(db, actor=ACTOR, action="agentrun:failed", subject_type="approval",
                         subject_id=approval_id, project_id=project_id,
                         details={"reason": localrun.as_words(whole)})
        raise
    approvals.transition(db, approval_id, "completed", prov)
    return summary


def _run_and_record(db, home, project_id, approval, workspace, inputs, runner, executor_name,
                    job_dir, prov) -> dict:
    """Run the approved code and record it, in this order: the test windows; one job per seed,
    each from the one copy of the approved code; the leak checks of the pipeline; the rows of
    the experiment and its two models; one run per seed; the baseline's run; the comparison of
    the two; and the summary, written in ``job_dir`` and recorded as an artifact. The rows are
    written only after every job has answered, so a job that fails leaves no experiment and no
    run of this execution. Returns the summary."""

    def prepare_fn(array: np.ndarray):
        return prepare(array, inputs.split, inputs.lookback, inputs.horizon)

    prepared = prepare_fn(inputs.values)
    origins = prepared.origins("test")
    if not len(origins):
        raise AgentRunError("the split leaves no test window")
    x_test = prepared.inputs(origins)
    # One job per seed, each a process of its own in real use: what a model kept from the
    # test windows of one seed cannot reach the next.
    # The seeds share the runner's time limit.
    shared = _sharing(runner)
    approved = _approved_copy(workspace, job_dir / "approved-code", approval["bundle"]["code"])
    # The copy of the approved code is a working copy of its own: each seed's job is built from it.
    answers = {seed: _run_seed(shared, job_dir / f"seed-{seed}", approved, inputs, seed, x_test)
               for seed in inputs.seeds}
    channels = list(inputs.channels)
    leak_report = leakage.run_all(inputs.values, prepare_fn, inputs.split, channels)
    y_test = prepared.targets(origins)
    ids, experiment_id, model_ids = _experiment_rows(db, project_id, approval, inputs, prov)
    # Every run is recorded as the pilot and a study's grid record theirs (`localrun.execute`): the
    # run row first, then the predictions checked, saved and scored from the file, and the rows of
    # the table, its metrics, its manifest and the end of the run written together or not at all.
    setting = localrun.Setting(
        home=home, actor=ACTOR, source=f"execution:{approval['id']}", project_id=project_id,
        experiment_id=experiment_id, dataset_id=ids["dataset_id"],
        dataset_sha256=inputs.dataset_sha256, protocol_sha256=inputs.protocol_sha256,
        code={**code_state(workspace), "tree_sha256": approval["bundle"]["code"]},
        env=environment(), values=inputs.values, split=inputs.split, prepared=prepared,
        test_origins=origins, y_test=y_test, channels=channels, lookback=inputs.lookback,
        horizon=inputs.horizon, metric_names=tuple(inputs.body["metrics"]),
        metric_scale=inputs.body.get("metric_scale", localrun.SCALE), leak_variant=None,
        error=AgentRunError)
    frames = {}

    def one_run(model_name: str, seed: int, predicted: Callable[[], np.ndarray], training,
                where: str) -> dict:
        """Record one run of ``model_name``, whose predictions ``predicted`` gives, made at ``where``."""
        config = {"model": model_name, "seed": seed, "lookback": inputs.lookback,
                  "horizon": inputs.horizon, "data_kind": inputs.data_kind,
                  "assisted": model_name == MODEL_NAME, "exploratory": True,
                  "execution_approval": approval["id"]}

        def checked() -> tuple[np.ndarray, dict | None]:
            # Called once the run row exists: predictions that do not fit end the run as failed.
            y_pred = np.asarray(predicted(), dtype=np.float64)
            if y_pred.shape != y_test.shape or not np.isfinite(y_pred).all():
                raise AgentRunError(f"the predictions of {model_name}, seed {seed}, do not fit the "
                                    f"test windows")
            return y_pred, training

        # Every seed's job has ended before this runs, so the run's started_at and finished_at are
        # the time it was recorded, not the time its job ran; how long a job ran is kept nowhere.
        recorded = localrun.execute(
            db, replace(setting, env={**setting.env, "executor": where}), model_name=model_name,
            model_id=model_ids[model_name], seed=seed, config=config, predict=checked,
            executor=where)
        frames[recorded["run_id"]] = recorded["frame"]
        leak_report.add("predictions", recorded["leak_findings"])
        # What summary.json keeps of a run: `conclude` and `_compare` read it.
        return {key: recorded[key]
                for key in ("run_id", "seed", "predictions_sha256", "metrics", "training")}

    runs = [one_run(MODEL_NAME, seed, lambda seed=seed: answers[seed][0], answers[seed][1],
                    executor_name)
            for seed in inputs.seeds]
    # The naive baseline of the protocol, on the same test windows, by the project's code.
    baseline = one_run(BASELINE_NAME, 0, lambda: repeat_last(x_test, inputs.horizon), None,
                       "host")
    analysis = _compare(db, project_id, experiment_id, inputs, runs, baseline, frames,
                        leak_report, prov)
    summary = {"execution_approval": approval["id"], "experiment_id": experiment_id,
               "code_sha256": approval["bundle"]["code"], "data_kind": inputs.data_kind,
               "protocol_sha256": inputs.protocol_sha256, "runs": runs, "baseline": baseline,
               "analysis": analysis, "leak": {**leak_report.to_dict(), "scope": LEAK_SCOPE},
               "deviations": list(inputs.deviations), "assisted": True, "exploratory": True}
    summary["artifact_id"] = _write_summary(db, home, job_dir, project_id, summary, prov)
    return summary


def _experiment_rows(db, project_id, approval, inputs, prov) -> tuple[dict, str, dict]:
    """The rows an execution's runs hang from: the project's dataset and protocol (found or
    made), a new experiment, and the two models (found or made). Returns the ids of the first
    two (`setup_project`), the experiment's id and the models' ids by name."""
    ids = setup_project(db, db.one("SELECT name FROM project WHERE id = ?",
                                   (project_id,))["name"], inputs)
    with db.tx():
        experiment_id = store.insert(db, "experiment", {
            "project_id": project_id, "name": f"agents-{inputs.data_kind}-exploratory",
            "protocol_id": ids["protocol_id"], "protocol_signed": inputs.protocol_signed,
            "branch": approval["subject_id"]}, prov)
        model_ids = {
            MODEL_NAME: store.get_or_create(
                db, "model", {"project_id": project_id, "name": MODEL_NAME},
                # No hash of the code here: this row is found again by its name for every later
                # execution of the project, and each run says in its own row which code it ran.
                {"role": "paper", "config_json": {"written_by": "agent:programmer"}},
                prov),
            BASELINE_NAME: store.get_or_create(
                db, "model", {"project_id": project_id, "name": BASELINE_NAME},
                {"role": "baseline", "config_json": {"name": BASELINE_NAME,
                                                     "written_by": "the project's code"}},
                prov)}
    return ids, experiment_id, model_ids


def _write_summary(db, home: Path, job_dir: Path, project_id: str, summary: dict,
                   prov: Provenance) -> str:
    """Write the summary of an execution in its job folder and record it as a report artifact,
    whose uri is relative to ``home``. Returns the artifact's id."""
    path = job_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return store.insert(db, "artifact", {
        "project_id": project_id, "run_id": None, "kind": "report",
        "uri": path.relative_to(home).as_posix(), "sha256": sha256_file(path), "format": "json",
        "bytes": path.stat().st_size}, prov)


def _compare(db, project_id, experiment_id, inputs, runs, baseline, frames, leak_report,
             prov) -> dict:
    """The protocol's comparison of the agent's model with the baseline. Always exploratory."""
    plan = inputs.body["confirmatory_analysis"]
    reference_seed = plan.get("seed", inputs.seeds[0])
    chosen = next((run for run in runs if run["seed"] == reference_seed), runs[0])
    loss_a = metrics.origin_losses(frames[chosen["run_id"]], plan["loss"])
    loss_b = metrics.origin_losses(frames[baseline["run_id"]], plan["loss"])
    design = Design(
        models=(MODEL_NAME, BASELINE_NAME),
        units=tuple(Unit(str(origin), inputs.dataset_row["name"], "forecast_origin")
                    for origin in loss_a.index),
        paired=True, horizon=inputs.horizon)
    try:
        if not loss_a.index.equals(loss_b.index):
            raise ValueError("forecast origins of the two models differ")
        result = run_stat(design, {MODEL_NAME: loss_a.to_numpy(),
                                   BASELINE_NAME: loss_b.to_numpy()}, alpha=plan["alpha"])
        result["seed"] = chosen["seed"]
    except (ValueError, ArithmeticError) as error:
        result = {"test": plan["test"], "error": str(error), "design": design.to_dict()}
    reasons = ["the model was written by an agent: the experiment is assisted and exploratory",
               *inputs.deviations]
    if chosen["seed"] != reference_seed:
        reasons.append(f"reference seed {reference_seed} not among the seeds run")
    if not leak_report.passed:
        reasons.append("leakage detected in the pipeline")
    store.insert(db, "analysis", {
        "project_id": project_id, "experiment_id": experiment_id, "kind": "exploratory",
        "test": plan["test"], "design_json": design.to_dict(), "result_json": result,
        "protocol_sha256": inputs.protocol_sha256, "deviation": "; ".join(reasons)}, prov)
    return {**{key: value for key, value in result.items() if key != "design"},
            "kind": "exploratory"}


def retry_execution(db: Database, project_id: str, *, by: Provenance, reason: str,
                    not_running: bool = False) -> str:
    """Ask for gate 3 again after an execution that did not complete. Returns the new id.

    For the owner's command only. An execution still marked "executing" is first closed as
    failed, and only when the owner states that nothing is running (`not_running`): code
    cannot tell a job that died from one that is slow.
    """
    last = db.one("SELECT * FROM approval WHERE project_id = ? AND gate = 3 "
                  "ORDER BY created_at DESC, id DESC LIMIT 1", (project_id,))
    if last is None:
        raise AgentRunError("this project has no execution to retry")
    if last["state"] == "executing":
        if not not_running:
            raise AgentRunError("the execution is marked as running; say that it is not, if "
                                "you know it is not")
        approvals.transition(db, last["id"], "failed", by, f"closed by the owner: {reason}"[:APPROVAL_REASON_CHARS])
    elif last["state"] not in ("failed", "cancelled"):
        raise AgentRunError(f"the last execution is {last['state']}: there is nothing to retry")
    tries = db.one("SELECT COUNT(*) AS n FROM approval WHERE project_id = ? AND gate = 3 "
                   "AND source = ?", (project_id, last["source"]))["n"]
    return approvals.request(
        db, project_id=project_id, gate=3, action=last["action"],
        subject_type=last["subject_type"], subject_id=last["subject_id"],
        bundle=json.loads(last["bundle_json"]), max_budget_usd=last["max_budget_usd"],
        protocol_sha256=last["protocol_sha256"],
        prov=Provenance("tool:flow", last["source"], run_ref=new_id("run")),
        idempotency_key=f"retry:{last['id']}:{tries}")


def _summary(db: Database, home: Path, project_id: str, approval_id: str) -> dict:
    row = db.one("SELECT uri, sha256 FROM artifact WHERE project_id = ? AND kind = 'report' "
                 "AND source = ? ORDER BY created_at DESC, id DESC LIMIT 1",
                 (project_id, f"execution:{approval_id}"))
    path = Path(home) / row["uri"] if row else None
    if path is None or not path.is_file() or sha256_file(path) != row["sha256"]:
        raise AgentRunError("the summary of the execution is missing or was changed")
    return json.loads(path.read_text(encoding="utf-8"))


def reference_value(db: Database, project: str, model: str, metric: str) -> dict | None:
    """What another project obtained for a model on real data: the mean of the current metric of
    its completed final runs, read as every reader of results reads them (`results.final_metrics`,
    `results.summary`). A value that was corrected is not averaged with the one that replaced it,
    a tuning run is not a result, and a run is counted once. ``metric_ids`` are the rows read."""
    found = db.one("SELECT id FROM project WHERE name = ?", (project,))
    if found is None:
        return None
    rows = [row for row in results.final_metrics(db, found["id"], metric=metric, real_only=True)
            if row["model"] == model]
    if not rows:
        return None
    (told,) = results.summary(rows)
    return {"mean": told["mean"], "runs": told["runs"], "metric_ids": [row["metric_id"] for row in rows]}


def _current_metric(db: Database, run_id: str, name: str) -> dict:
    """The id and value of the metric ``name`` of a run that is current now."""
    row = db.one("SELECT id, value FROM metric WHERE run_id = ? AND name = ? AND status = 'current'",
                 (run_id, name))
    if row is None:
        raise AgentRunError(f"run {run_id} has no current metric {name}: no claim can quote it")
    return row


def conclude(db: Database, home: str | Path, project_id: str, approval_id: str, inputs: Inputs,
             *, reference_project: str | None = None, model: str | None = None) -> str:
    """Claims for a completed execution, challenged, and sent to gate 4. Returns its id.

    ``model`` is the name the protocol's targets give the model the agent wrote: the protocol's
    own (``model.name``) unless another is given. A protocol with no target of that model is not
    concluded: gate 4 would be asked on the baseline's claims alone.

    ``reference_project`` is the pilot's project of the same protocol (`store.project_name(
    inputs.body)`, what `flow run` passes): a claim that compares with the published value says
    "The pilot's in-tree <model> obtained ..." of what `reference_value` finds there, so no
    other project is to be given.
    """
    model = model or inputs.body["model"]["name"]
    if not any(target["model"] == model for target in inputs.body["targets"]):
        raise AgentRunError(f"the protocol has no target of the model {model}: no conclusion about the "
                            "model that was run could be proposed")
    approval = approvals.get(db, approval_id)
    if approval["project_id"] != project_id or approval["gate"] != 3 \
            or approval["state"] != "completed":
        raise AgentRunError("conclusions follow an execution of this project that completed")
    summary = _summary(db, Path(home), project_id, approval_id)
    if not summary["leak"]["passed"]:
        raise AgentRunError("a leak check found something: no conclusion is proposed from "
                            "these runs")
    experiment_id = summary["experiment_id"]
    prov = Provenance(ACTOR, f"execution:{approval_id}", run_ref=new_id("pip"))
    existing = db.query("SELECT id FROM claim WHERE project_id = ? AND experiment_id = ?",
                        (project_id, experiment_id))
    if not existing:
        real = inputs.data_kind == "real"
        groups = {model: summary["runs"], BASELINE_NAME: [summary["baseline"]]}
        # The numbers of a claim and its evidence are the same rows: the metric of each run that is
        # current now, which a correction after the execution may have replaced. The summary says
        # which runs there were, not what they obtained.
        evidence, obtained = {}, {}
        for target in inputs.body["targets"]:
            rows = [_current_metric(db, run["run_id"], target["metric"])
                    for run in groups.get(target["model"], [])]
            if rows:
                evidence[target["cell_id"]] = [row["id"] for row in rows]
                obtained[target["cell_id"]] = [row["value"] for row in rows]
        # The baseline is the check of the pipeline: when it misses its own registered
        # tolerance, the model's numbers cannot be read against the published ones.
        baseline_missed = real and any(
            not metrics.within_tolerance(float(np.mean(obtained[t["cell_id"]])), t["published"],
                                         t["tolerance"])
            for t in inputs.body["targets"]
            if t["model"] == BASELINE_NAME and t["cell_id"] in obtained)

        def pilot(target: dict) -> dict | None:
            """What the reference project obtained for the target's model and metric, if one is named."""
            if reference_project is None:
                return None
            return reference_value(db, reference_project, target["model"], target["metric"])

        with db.tx():
            for target in inputs.body["targets"]:
                if target["cell_id"] not in obtained:
                    continue
                written = _claim_texts(
                    target, obtained[target["cell_id"]], model=model, inputs=inputs, real=real,
                    baseline_missed=baseline_missed, reference=functools.partial(pilot, target))
                for kind, text in written:
                    _write_claim(db, project_id, experiment_id, kind, target["cell_id"], text,
                                 evidence[target["cell_id"]], prov)
    challenges = conclusions.challenge(db, project_id, experiment_id, prov.run_ref)
    return conclusions.request_gate(db, project_id, experiment_id, challenges,
                                    inputs.protocol_sha256, prov.run_ref,
                                    source=f"execution:{approval_id}")


# The endings a claim shares with the other claim of its cell.
_SYNTHETIC = "Synthetic data: the number is not comparable to the published value."
_BASELINE_MISSED = f"{BASELINE_NAME} missed its registered tolerance; this target cannot be interpreted."


def _claim_texts(target: dict, found: list, *, model: str, inputs: Inputs, real: bool,
                 baseline_missed: bool, reference: Callable[[], dict | None]) -> list[tuple[str, str]]:
    """The claims of one target, as (kind, text), from the values ``found`` of its runs.

    ADR-038: two claims per cell, each naming the cell: a reproduction claim for every target,
    and a mechanism claim for a target of the agent's model. No ablation is run in an agents'
    experiment, and the mechanism claim says so.

    On real data the reproduction claim compares the result with the published value and
    quotes what the reference project obtained when ``reference`` gives a value. It does
    neither for the agent's model when the baseline missed its own tolerance
    (``baseline_missed``): it says the target cannot be interpreted. ``reference`` is asked only
    by a claim that compares.
    """
    name = target["metric"]
    mean = float(np.mean(found))
    agent = target["model"] == model
    who = (f"{MODEL_NAME} (a model written by an agent for the {model} "
           f"specification; assisted, exploratory)") if agent \
        else f"{BASELINE_NAME} (the naive baseline, run by the project's code)"
    text = (f"{who}: {name.upper()} = {mean:.4f} (mean of {len(found)} run(s), std "
            f"{float(np.std(found)):.4f}) on {inputs.dataset_row['name']}, horizon "
            f"{inputs.horizon}, lookback {inputs.lookback}. ")
    if not real:
        text += _SYNTHETIC
    elif agent and baseline_missed:
        text += _BASELINE_MISSED
    else:
        within = metrics.within_tolerance(mean, target["published"], target["tolerance"])
        tolerance = metrics.describe_tolerance(target["published"], target["tolerance"])
        text += (f"Published: {target['published']}. Tolerance: {tolerance}. Result "
                 f"{'within' if within else 'outside'} the tolerance.")
        pilot = reference()
        if pilot:
            text += (f" The pilot's in-tree {target['model']} obtained "
                     f"{pilot['mean']:.4f} (mean of {pilot['runs']} run(s)).")
    written = [("reproduction", text)]
    if agent:
        mechanism = (f"{who}: the component that names the {model} specification "
                     f"explains the {name.upper()} of {mean:.4f} (mean of "
                     f"{len(found)} run(s)) on {inputs.dataset_row['name']}, horizon "
                     f"{inputs.horizon}, lookback {inputs.lookback}. No ablation was run.")
        if not real:
            mechanism += f" {_SYNTHETIC}"
        elif baseline_missed:
            mechanism += f" {_BASELINE_MISSED}"
        written.append(("mechanism", mechanism))
    return written


def _write_claim(db: Database, project_id: str, experiment_id: str, kind: str, cell_id: str,
                 text: str, metric_ids: list, prov: Provenance) -> str:
    """Write a claim with the metrics it rests on: each one its evidence and its dependency.
    Returns the claim's id."""
    claim_id = store.insert(db, "claim", {
        "project_id": project_id, "experiment_id": experiment_id, "kind": kind,
        "cell_id": cell_id, "text": text}, prov)
    for metric_id in metric_ids:
        store.insert(db, "claim_evidence", {
            "project_id": project_id, "claim_id": claim_id,
            "metric_id": metric_id, "relation": "supports"}, prov)
        store.insert(db, "dependency", {
            "project_id": project_id, "dependent_type": "claim",
            "dependent_id": claim_id, "depends_on_type": "metric",
            "depends_on_id": metric_id}, prov)
    return claim_id


def job_trial(inputs: Inputs, runner: Runner, scratch: str | Path) -> dict:
    """Run the example model through a runner and through the harness in-process.

    No agent, no approval and no database: this shows that the runner (the container, in
    real use) gives the predictions the harness gives here, seed by seed. Returns what was
    compared.
    """
    scratch = Path(scratch)
    workspace = scratch / "copy"
    (workspace / MODEL_DIR).mkdir(parents=True, exist_ok=True)
    (workspace / MODEL_DIR / agentjob.MODEL_FILE).write_text(agentjob.EXAMPLE_MODEL,
                                                             encoding="utf-8")
    found = {"seeds": list(inputs.seeds), "ran": False, "same": False, "error": None,
             "largest_difference": None}
    prepared = prepare(inputs.values, inputs.split, inputs.lookback, inputs.horizon)
    x_test = prepared.inputs(prepared.origins("test"))
    if not len(x_test):
        found["error"] = "the split leaves no test window"
        return found
    largest, shared = 0.0, _sharing(runner)
    for seed in inputs.seeds:
        try:
            theirs, _ = _run_seed(shared, scratch / "job-runner" / f"seed-{seed}", workspace,
                                  inputs, seed, x_test)
        except AgentRunError as error:
            found["error"] = str(error)
            return found
        found["ran"] = True
        try:
            ours, _ = _run_seed(in_process, scratch / "job-here" / f"seed-{seed}", workspace,
                                inputs, seed, x_test)
        except AgentRunError as error:
            found["error"] = f"in-process: {error}"
            return found
        largest = max(largest, float(np.abs(theirs - ours).max()))
    found["largest_difference"] = largest
    found["same"] = largest <= 1e-9
    return found
