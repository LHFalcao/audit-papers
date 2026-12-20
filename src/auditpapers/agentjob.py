"""The part of an agent-written experiment that runs inside the disposable container, and the
stream through which the host asks it for predictions.

    python run_job.py            (a short file that calls main() here)

The job is given three folders: the code (the agent's model file), the data (the rows of
training and validation, and the job's description) and a working folder, which in the
container is a folder in memory of a fixed size. It prepares those rows with the project's
tested code and hands the model its training and validation windows. Then it answers the host:
the host writes the test inputs to the job's standard input, one window at a time and in time
order, and reads each prediction from the job's standard output before it writes the next
window. When the host says there is nothing more, the job says what the training said, on the
same stream, and ends; a job that cannot go on says why, on the stream too. The job writes no
file for the host: nothing it leaves in a folder is read (security-M1, G2, G7). One job is one
seed: each seed of an experiment is a process of its own.

Before it loads the model's file the harness says so on the stream (READY). A process that ends
after that word and without a last one was ended by the model's code (`os._exit`, a crash of a
library it called): the host can tell it from a container that never ran the harness, which
says nothing at all (`agentrun.job_failure`). An exit the model asks for in the usual way
(`sys.exit`) is caught here like any error of its code, and said on the stream with its place.

What the agent's code is given, and what it is not. This is the interface an experiment's
model has to satisfy (ADR-028), the usual one for a benchmark harness: the harness owns
the data and the evaluation, the contribution is a model.

    def make_model(lookback, horizon, channels, seed):
        return <an object with fit and predict>

    model.fit(x_train, y_train, x_val, y_val)     # arrays [n, lookback|horizon, channels]
        -> None, or a small dict about the training (epochs, best validation loss)
    model.predict(x)                              # [n, lookback, channels]; here n is 1
        -> array [n, horizon, channels]

The model has no test target before it has answered for that window. The job's process
holds the rows of training and validation, and the test window it is asked about; the next
window, whose input reaches one row further, is written only after the answer to this one
was read. A model can remember the windows it was shown, which are the past of the window it
is asked about, and learn from them as it goes; whether that is allowed is not decided (the
reference models are frozen after fit; see the proposal online-adaptation-within-a-seed of the
review of 2026-12-14). It cannot keep them for the next seed,
which is another process (in the container; `agentrun.in_process`, for tests, is a thread of
the host). Through its arguments the model gets scaled windows only, never the unscaled rows,
the split or a path;
its code can read the job's data folder, which holds the rows of training and validation and
nothing after them. The predictions are checked for shape and for finite values here; they
are turned into a table, hashed and scored by the host, which holds the true values.

The project's own code is not for the model: its reference models are hidden from agents, and
its generator would rebuild a synthetic series. The static checks refuse a model file that
imports it, or that reaches sys, os or the import system through another module (gate 2,
`security.static_checks`). In the job's process a finder refuses a plain import of a module of
`auditpapers` that the harness has not loaded itself, but it is a speed bump, not a boundary:
a model that takes the finder away (through `typing.sys.meta_path`, for one) imports the
project's code (tests/test_harness_stream.py keeps that on record). The image holds the whole
package; a job without the project's models in it would be the boundary (a proposal). On synthetic data the
series is still a public function of a seed, which a model could compute by itself: a run on
synthetic data says nothing about a model.

This module imports nothing that reads the network or the database.

STATUS: tested with the job in a thread of the test process (`agentrun.in_process`) and in a
child process started the way the container starts it (`agentrun.process_runner`), with
models that try to reach the test targets through the batch, the harness's frames, the data
folder, the seeds of one job, the stream itself and any array of the process, and with a
series changed after a window (the answers before it do not change). Tried by hand on
2026-12-15 in a real container of `docker_runner`'s command, with the python:3.12-slim image
and this source mounted read-only: the stream, the last words, the folder in memory full,
the time limit and the memory limit. Not run in the project's image: it must be rebuilt to
carry this harness (`docker build -t auditpapers-cpu:1 .`), and nothing records which
harness an image holds.
"""

from __future__ import annotations

import contextlib
import importlib.abc
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

from .data.windows import Split, prepare

MODEL_FILE = "model.py"
JOB_FILE, VALUES_FILE = "job.json", "values.npy"
# The host's note of a job that failed, in the host's output folder (`agentrun`): the job
# itself writes no file for the host.
ERROR_FILE = "error.json"
# The container calls it with no argument (the folders are /work/...); a local process names them.
ENTRY = "import sys\n\nfrom auditpapers.agentjob import main\n\nraise SystemExit(main(*sys.argv[1:4]))\n"

# The frames of the stream. A test input or a prediction: a tag, then float64 values,
# little-endian, in C order. The job's last word: a tag, the length of a JSON object in four
# bytes (little-endian), then the object: what the job says of itself when it has answered every
# window (INFO), or why it stopped (FAILED, sent in place of any other frame). READY is a tag
# alone, sent once by the harness, before its first answer: the job and its data were read, and
# the model's file is loaded next.
WINDOW, END, PREDICTION = b"W", b"E", b"P"
INFO, FAILED = b"I", b"X"
READY = b"R"
WORDS_LIMIT = 64 * 1024               # the most a last word may hold, in bytes
TRAINING_LIMIT = 32 * 1024            # the most what fit() returns may hold, as JSON
_FLOAT = np.dtype("<f8")

# The smallest model that satisfies the interface: it repeats the last value it saw.
# Used to try the job's path end to end without an agent, and as an example of the shape.
EXAMPLE_MODEL = '''"""Repeat the last observed value over the whole horizon."""

import numpy as np


class Repeat:
    def __init__(self, horizon):
        self.horizon = horizon

    def fit(self, x_train, y_train, x_val, y_val):
        return {"epochs": 0}

    def predict(self, x):
        return np.repeat(x[:, -1:, :], self.horizon, axis=1)


def make_model(lookback, horizon, channels, seed):
    return Repeat(horizon)
'''


class JobError(RuntimeError):
    """The model did not satisfy the interface. The text is for the programmer."""


class StreamError(RuntimeError):
    """The other side of the stream ended, or wrote what it should not."""


# --- the stream, both sides -------------------------------------------------------------

def write_frame(stream, tag: bytes, array=None) -> None:
    """One frame: its tag, then the array's values (none for END)."""
    stream.write(tag)
    if array is not None:
        stream.write(np.ascontiguousarray(array, dtype=_FLOAT).tobytes())
    stream.flush()


def write_words(stream, tag: bytes, words: dict) -> None:
    """A last word (INFO or FAILED): its tag, its length, then the JSON object."""
    data = json.dumps(words, sort_keys=True).encode("utf-8")
    if len(data) > WORDS_LIMIT:
        raise JobError(f"a last word of {len(data)} bytes, more than the {WORDS_LIMIT} allowed")
    stream.write(tag + len(data).to_bytes(4, "little") + data)
    stream.flush()


def read_frame(stream, tags: tuple[bytes, ...], shape: tuple[int, ...] = ()) -> tuple[bytes, object]:
    """The next frame, refused unless its tag is one of ``tags``. WINDOW and PREDICTION carry
    an array of ``shape``; INFO and FAILED a dict; END and READY nothing."""
    tag = _read(stream, 1)
    if tag not in tags:
        raise StreamError(f"expected a frame {b' or '.join(tags).decode()}, got {tag!r}")
    if tag in (END, READY):
        return tag, None
    if tag in (INFO, FAILED):
        return tag, _read_words(stream)
    size = int(np.prod(shape)) * _FLOAT.itemsize
    return tag, np.frombuffer(_read(stream, size), dtype=_FLOAT).reshape(shape).astype(np.float64)


def _read_words(stream) -> dict:
    size = int.from_bytes(_read(stream, 4), "little")
    if size > WORDS_LIMIT:
        raise StreamError(f"a last word of {size} bytes, more than the {WORDS_LIMIT} allowed")
    try:
        words = json.loads(_read(stream, size).decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise StreamError(f"a last word that is not JSON: {type(error).__name__}") from None
    if not isinstance(words, dict):
        raise StreamError("a last word that is not a JSON object")
    return words


def _read(stream, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            raise StreamError("the stream ended" + (" inside a frame" if data else ""))
        data += chunk
    return bytes(data)


# --- the host's side -------------------------------------------------------------------

def rows_for_job(split: Split) -> int:
    """How many rows of the series a job holds: those up to the end of validation.

    Refused when the test range begins before them: the split is then not in time order,
    and the job would hold test targets.
    """
    rows = max(split.train[1], split.val[1])
    if rows > split.test[0]:
        raise ValueError("the rows of training and validation reach into the test range: the "
                         "split is not in time order")
    return rows


def write_data(data_dir: str | Path, values: np.ndarray, split: Split, lookback: int, horizon: int,
               seed: int) -> None:
    """The job's data folder: the rows of training and validation, and what the job is.

    Nothing after the end of validation is written, and the description names no test range.
    """
    rows = rows_for_job(split)
    data_dir = Path(data_dir)
    np.save(data_dir / VALUES_FILE, np.ascontiguousarray(values[:rows], dtype=np.float64),
            allow_pickle=False)
    (data_dir / JOB_FILE).write_text(json.dumps({
        "split": {"train": list(split.train), "val": list(split.val)},
        "lookback": int(lookback), "horizon": int(horizon), "seed": int(seed)}), encoding="utf-8")


class Feed:
    """The host's side of the stream: the test inputs, one window at a time, in time order.

    A window is written only after the answer to the one before it was read, so the job
    never holds an input that reaches past a window it has not answered. Call it with the
    job's standard input and output; ``predicted`` fills as the answers come. After the last
    window the job says what its training said (``info``); a job that stops says why
    (``failed``), in place of an answer. ``complete`` says whether every window was answered
    and the job said its last word. ``started`` says whether the harness said it was about to
    load the model's file (READY): what ends the job after that, without a last word, is the
    model's code. A job that never says it (a stand-in, an older harness) is only never known
    to have started. Nothing the job leaves in a folder is read.
    """

    def __init__(self, x_test: np.ndarray, horizon: int):
        self._windows = np.ascontiguousarray(x_test, dtype=np.float64)
        count, _, channels = self._windows.shape
        self.predicted = np.full((count, int(horizon), channels), np.nan)
        self.answered = 0
        self.info: dict | None = None
        self.failed: dict | None = None
        self.started = False

    @property
    def complete(self) -> bool:
        return self.answered == len(self._windows) and self.info is not None

    def __call__(self, to_job, from_job) -> None:
        shape = self.predicted.shape[1:]
        for index, window in enumerate(self._windows):
            if not self._send(to_job, from_job, WINDOW, window):
                return
            tag, said = self._read(from_job, (PREDICTION, FAILED), shape)
            if tag == FAILED:
                self.failed = said
                return
            self.predicted[index] = said
            self.answered = index + 1
        if self._send(to_job, from_job, END):
            tag, said = self._read(from_job, (INFO, FAILED))
            if tag == FAILED:
                self.failed = said
            else:
                self.info = said

    def _read(self, from_job, tags: tuple[bytes, ...], shape: tuple[int, ...] = ()) -> tuple[bytes, object]:
        """The job's next frame. Its first may be the harness's READY, which is noted (``started``)
        before the frame after it is read."""
        if self.started:
            return read_frame(from_job, tags, shape)
        tag, said = read_frame(from_job, (READY, *tags), shape)
        if tag != READY:
            return tag, said
        self.started = True
        return read_frame(from_job, tags, shape)

    def _send(self, to_job, from_job, tag: bytes, array=None) -> bool:
        """Write a frame. A job that is gone may have said why before it went: then that is
        kept and False returned; a job gone without a word breaks the stream."""
        try:
            write_frame(to_job, tag, array)
            return True
        except OSError as error:
            try:
                _, self.failed = self._read(from_job, (FAILED,))
            except StreamError:
                raise error from None
            return False


# --- the job's side --------------------------------------------------------------------

def _load_model_module(code_dir: Path):
    path = code_dir / MODEL_FILE
    if not path.is_file():
        raise JobError(f"the experiment has no {MODEL_FILE}")
    spec = importlib.util.spec_from_file_location("agent_model", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(code_dir))          # so that the model may import its own helpers
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(code_dir))
    if not callable(getattr(module, "make_model", None)):
        raise JobError(f"{MODEL_FILE} does not define make_model(lookback, horizon, channels, "
                       f"seed)")
    return module


def _plain(value):
    """Training information as plain JSON, or a refusal to carry it."""
    if value is not None and not isinstance(value, dict):
        raise JobError("fit() may return None or a dict of plain numbers and texts, not "
                       f"{type(value).__name__}")
    try:
        text = json.dumps(value)
    except (TypeError, ValueError, RecursionError) as error:
        raise JobError("fit() may return None or a dict of plain numbers and texts") from error
    if len(text.encode("utf-8")) > TRAINING_LIMIT:
        raise JobError(f"fit() returned more than {TRAINING_LIMIT} bytes of information about "
                       f"the training; return a small dict (epochs, best validation loss)")
    return json.loads(text)


def serve(code_dir: Path, data_dir: Path, out_dir: Path, reader, writer) -> dict:
    """Fit the model, then answer the host's windows until it says there is nothing more.

    Returns what it said last on the stream: the windows it saw and what the training said.
    ``out_dir`` is the job's working folder; nothing is written there for the host.
    """
    code_dir, data_dir, out_dir = Path(code_dir), Path(data_dir), Path(out_dir)
    job = json.loads((data_dir / JOB_FILE).read_text(encoding="utf-8"))
    values = np.load(data_dir / VALUES_FILE, allow_pickle=False)
    lookback, horizon, seed = int(job["lookback"]), int(job["horizon"]), int(job["seed"])
    # The job has no test range: nothing after validation was written to it.
    split = Split(tuple(job["split"]["train"]), tuple(job["split"]["val"]), (len(values), len(values)))
    prepared = prepare(values, split, lookback, horizon)
    train, val = prepared.origins("train"), prepared.origins("val")
    if not len(train):
        raise JobError("the split leaves no training window")
    channels = values.shape[1]
    # From here on the model's code runs in this process: the host is told first. A host that is
    # gone already is found when the first frame is read.
    with contextlib.suppress(OSError):
        write_frame(writer, READY)
    module = _load_model_module(code_dir)
    model = module.make_model(lookback=lookback, horizon=horizon, channels=channels, seed=seed)
    training = _plain(model.fit(prepared.inputs(train), prepared.targets(train),
                                prepared.inputs(val), prepared.targets(val)))
    expected, answered = (1, horizon, channels), 0
    while True:
        tag, window = read_frame(reader, (WINDOW, END), (lookback, channels))
        if tag == END:
            break
        predicted = np.asarray(model.predict(window[None]), dtype=np.float64)
        if predicted.shape != expected:
            raise JobError(f"predict() returned shape {predicted.shape}; a test window needs "
                           f"{expected}")
        if not np.isfinite(predicted).all():
            raise JobError("predict() returned values that are not finite numbers")
        write_frame(writer, PREDICTION, predicted[0])
        answered += 1
    info = {"windows": {"train": len(train), "val": len(val), "test": answered},
            "seed": seed, "training": training}
    write_words(writer, INFO, info)
    return info


def _where(error: BaseException, code_dir: str | Path) -> str:
    """The place of the error, in the model's own files when it went through them."""
    frames = traceback.extract_tb(error.__traceback__)
    if not frames:
        return "unknown"
    folder = Path(code_dir).resolve()
    own = [frame for frame in frames if Path(frame.filename).resolve().parent == folder]
    last = (own or frames)[-1]
    return f"{Path(last.filename).name}:{last.lineno}"


def _words(error: BaseException, code_dir: str | Path) -> dict:
    """Why the job stopped, in a few hundred characters, whatever the error is made of."""
    try:
        return {"error": str(type(error).__name__)[:100], "message": str(error)[:500],
                "where": _where(error, code_dir)[:200], "interface": isinstance(error, JobError)}
    except Exception:  # noqa: BLE001 - an error of the model's may not even say itself
        return {"error": "JobFailed", "message": "the model's error could not be read",
                "where": "unknown", "interface": False}


def answer(code_dir: str | Path, data_dir: str | Path, out_dir: str | Path, reader,
           writer) -> dict | None:
    """Serve one job on a stream. Returns None when it answered every window and said its last
    word; otherwise why it stopped, which it also sent on the stream when it still could. Both
    ends of the stream are closed when it returns."""
    try:
        serve(Path(code_dir), Path(data_dir), Path(out_dir), reader, writer)
    except BaseException as error:  # noqa: BLE001 - whatever the model raises, the job says why
        words = _words(error, code_dir)
        with contextlib.suppress(Exception):
            write_words(writer, FAILED, words)
        return words
    finally:
        for end in (writer, reader):
            with contextlib.suppress(OSError, ValueError):
                end.close()
    return None


class _ProjectCodeRefused(importlib.abc.MetaPathFinder):
    """Refuses to the model a plain import of a module of the project that the harness has not
    loaded. A speed bump: code in the same process can take it off `sys.meta_path`."""

    def find_spec(self, name, path=None, target=None):
        """Refuses a module of the project; for any other, says nothing and the next finder looks."""
        if name == "auditpapers" or name.startswith("auditpapers."):
            raise ImportError(f"{name}: a model may not import the project's own code",
                              name=name)


def main(code_dir: str = "/work/code", data_dir: str = "/work/data",
         out_dir: str = "/work/out") -> int:
    """The job's process: 0 when every window the host sent was answered, 1 otherwise.

    The stream keeps the standard input and output the process was started with. Those two
    are then moved away from the model: what it prints goes to standard error, and what it
    reads from standard input is empty. A job that stops says why on the stream and, last,
    on standard error, whose end the host keeps.
    """
    sys.stdout.flush()
    reader = os.fdopen(os.dup(0), "rb")
    writer = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    with open(os.devnull, "rb") as nothing:
        os.dup2(nothing.fileno(), 0)
    sys.meta_path.insert(0, _ProjectCodeRefused())
    said = answer(code_dir, data_dir, out_dir, reader, writer)
    if said is None:
        return 0
    with contextlib.suppress(Exception):
        line = f"\n{said['error']} at {said['where']}: {said['message']}\n"
        os.write(2, line.encode("utf-8", "replace"))
    return 1
