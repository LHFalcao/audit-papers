"""Reading a PDF: from the stored file to the passages a quote is checked against.

Chosen by a test on eight papers (2026-12-07): Poppler's ``pdftotext``. No single mode of
it is enough, so three are read and put together by code:

- the **default** mode gives the prose, in reading order, with paragraphs apart. It breaks
  a table into cells and it removes a hyphen at the end of a line even when the hyphen
  belongs to the word ("Transformer-based" comes out as "Transformerbased");
- the **layout** mode keeps a table row on one line. Lines with several decimal numbers are
  taken from it as passages of their own, on the page they are on;
- the **raw** mode keeps the lines as printed, hyphens included. It is the evidence for
  putting hyphens back: a word split at a line end keeps its hyphen when the hyphenated
  form occurs inside a line somewhere in the same document and the joined form never
  does; it loses it when the joined form occurs and the hyphenated form never does;
  otherwise (both forms occur, or neither) it stays as extracted and is counted as
  undecided. Nothing outside the document decides.

The reader runs in a disposable container with no network (``docker/extract``): a PDF from
outside is an untrusted file. What comes back is text, which is data: every passage is
scanned for instruction-like text and the hits go into the report of the reading. A hit
blocks nothing here; the same scan runs again when a passage enters a prompt. The folder the
container wrote is read as data too: only the four files it was asked for, each a plain file
(not a link, a FIFO or a folder) of bounded size; anything else in it refuses the reading.
The container cannot write a file larger than that size (`--ulimit fsize`, tried by hand in a
container on 2026-12-15), so a PDF whose text never ends stops at that size. The number of
files is not limited: /out is a folder of the host's disk, and a reader that was taken over can
write many files of that size there before the host, which reads the folder only after the
container ended, refuses them. What the reader prints on standard error is held whole in memory
until the container ends (only its last 400 characters are kept as the reason).

Not handled: a scanned PDF (no text layer: refused), formulas, which column of a table a
number belongs to, and the reading order of unusual layouts.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import re
import shutil
import subprocess  # nosec B404 - fixed argv, no shell on the host
import tempfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from . import documents, store
from .data.fetch import HashMismatch, store_bronze
from .db import Database
from .executors.local_docker import DOCKER_ASK_S
from .hashing import canonical_json, sha256_file
from .ids import new_id
from .literature import MIN_QUOTE_CHARS, LiteratureError, add_document, matching_form
from .provenance import Provenance
from .security.prompts import scan_injection
from .security.untrusted_files import read_plain

IMAGE = "auditpapers-extract:1"
DEADLINE_S = 120      # the container is stopped after this many seconds
MEMORY_MB = 1024      # and may use this much memory
HOST_GRACE_S = 60     # the host waits this much longer than the container, for the order to stop it
MODES = {"default": (), "layout": ("-layout",), "raw": ("-raw",)}
VERSION_FILE = "version.txt"
READINGS = (*(f"{mode}.txt" for mode in MODES), VERSION_FILE)   # all the reader may leave
READING_LIMIT = 64 * 1024 * 1024      # one reading of one PDF; a long book is a few megabytes
VERSION_LIMIT = 64 * 1024
ROW_NUMBERS = 4
_SCRIPT = ("pdftotext -v 2> /out/version.txt; "
           "pdftotext /in/paper.pdf /out/default.txt && "
           "pdftotext -layout /in/paper.pdf /out/layout.txt && "
           "pdftotext -raw /in/paper.pdf /out/raw.txt")
_WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
_SPLIT_LEFT = re.compile(r"([^\W\d_][^\W_]*(?:-[^\W_]+)*)-$")
_SPLIT_RIGHT = re.compile(r"\s*([^\W\d_][^\W_]*(?:-[^\W_]+)*)")
_DECIMAL = re.compile(r"(?<![\w.])\d*\.\d{2,}(?![\w.])")
# Control characters a PDF can carry in its text (a NUL among them, which also ends a string
# early for some database functions). Line feed, tab and form feed are structure and stay.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]")
_VERSION = re.compile(r"pdftotext version (\S+)")

Reader = Callable[[Path, Path], str | None]
"""Reads ``paper.pdf`` of the first directory and writes ``default.txt``, ``layout.txt``,
``raw.txt`` and ``version.txt`` into the second. Returns ``None``, or what went wrong."""


# --- the reader ------------------------------------------------------------

def command(pdf_dir: str | Path, out_dir: str | Path, name: str, *, image: str = IMAGE,
            deadline_s: int = DEADLINE_S, memory_mb: int = MEMORY_MB) -> list[str]:
    """The exact `docker run` argv. Pure, so the isolation flags can be tested."""
    return [
        "docker", "run", "--rm", "--name", name,
        "--network", "none",
        "--read-only",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--user", "65534:65534",
        "--pids-limit", "64",
        "--memory", f"{memory_mb}m", "--memory-swap", f"{memory_mb}m",
        "--cpus", "1",
        # No file it writes grows past what a reading may hold: /out is the host's disk. The
        # number of files is not limited here.
        "--ulimit", f"fsize={READING_LIMIT}",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",  # nosec B108 (container-only mount)
        "--volume", f"{Path(pdf_dir).resolve().as_posix()}:/in:ro",
        "--volume", f"{Path(out_dir).resolve().as_posix()}:/out:rw",
        "--workdir", "/out",
        "--entrypoint", "timeout", image, "--kill-after=10", str(int(deadline_s)),
        "sh", "-c", _SCRIPT,
    ]


def docker_reader(image: str = IMAGE, *, deadline_s: int = DEADLINE_S, memory_mb: int = MEMORY_MB) -> Reader:
    """The reader in a disposable container: no network, read-only, unprivileged, timed."""

    def read(pdf_dir: Path, out_dir: Path) -> str | None:
        name = "ap-read-" + new_id("job")
        if os.name == "posix":
            out_dir.chmod(0o777)  # nosec B103 - the one folder the container's user writes
            # The container's user is not the host's: under a umask of 077 it could neither enter the
            # folder of the PDF nor open the file. Readable by all, written by no one else (mounted read-only).
            pdf_dir.chmod(0o755)  # nosec B103
            for held in pdf_dir.iterdir():
                held.chmod(0o644)  # nosec B103
        try:
            # The readings go to files; what the reader prints is read only for its last words,
            # and bytes that are not UTF-8 (a hostile PDF chooses them) are replaced.
            done = subprocess.run(  # nosec B603 - argv built by command()
                command(pdf_dir, out_dir, name, image=image, deadline_s=deadline_s,
                        memory_mb=memory_mb),
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=deadline_s + HOST_GRACE_S, check=False)
        except subprocess.TimeoutExpired:
            # The order to stop is timed too: a daemon that hangs must not hang the reading with it.
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run(["docker", "kill", name], capture_output=True, check=False,  # nosec B603 B607
                               timeout=DOCKER_ASK_S)
            return f"stopped after the {deadline_s} s limit"
        except OSError as error:
            return f"docker could not be started: {error}"
        if done.returncode == 124:
            return f"stopped inside the container after the {deadline_s} s limit"
        if done.returncode == 137:
            # A kill: by `timeout` after its grace, or by the memory ceiling. The container is
            # removed (--rm), so which of the two it was cannot be asked afterwards.
            return f"killed inside the container: the {deadline_s} s limit, or the {memory_mb} MB of memory it may use"
        if done.returncode != 0:
            said = (done.stderr or b"").decode("utf-8", "replace")
            return said.strip()[-400:] or f"exit code {done.returncode}"
        return None

    return read


# --- putting the three readings together -----------------------------------

def split_words(raw: str) -> Counter:
    """``(left, right)`` of every word the printed page splits at the end of a line."""
    lines = [line.strip() for line in raw.replace("\f", "\n").split("\n")]
    lines = [line for line in lines if line]
    pairs: Counter = Counter()
    for line, following in itertools.pairwise(lines):
        left, right = _SPLIT_LEFT.search(line), _SPLIT_RIGHT.match(following)
        if left and right:
            pairs[(left.group(1), right.group(1))] += 1
    return pairs


def repair_hyphens(default: str, raw: str) -> tuple[str, dict]:
    """Put back the line-end hyphens that belong to their word. Returns the text and a count.

    Evidence is the document's own text, compared without regard to case: the words that
    occur inside the printed lines (``raw``).
    """
    seen = Counter(word.casefold() for word in _WORD.findall(raw))
    kept, dropped, undecided = [], [], []
    for (left, right), _ in sorted(split_words(raw).items()):
        hyphenated, joined = f"{left}-{right}", f"{left}{right}"
        with_hyphen, without = seen[hyphenated.casefold()], seen[joined.casefold()]
        if with_hyphen and not without:
            kept.append((joined, hyphenated))
        elif without and not with_hyphen:
            dropped.append(hyphenated)
        else:
            undecided.append(hyphenated)
    text, restored = default, 0
    for joined, hyphenated in kept:
        text, count = re.subn(r"(?<![\w-])" + re.escape(joined) + r"(?![\w-])", hyphenated, text)
        restored += count
    return text, {"kept": [hyphenated for _, hyphenated in kept], "restored": restored,
                  "dropped": len(dropped), "undecided": undecided}


def table_rows(layout_page: str) -> list[str]:
    """Lines of one page, in layout mode, that hold a row of numbers: each in matching form."""
    rows = []
    for line in layout_page.split("\n"):
        if len(_DECIMAL.findall(line)) >= ROW_NUMBERS:
            row = matching_form(line)
            if len(row) >= MIN_QUOTE_CHARS and row not in rows:
                rows.append(row)
    return rows


def assemble(default: str, layout: str, raw: str) -> tuple[str, dict]:
    """One text per document: per page, the prose paragraphs and then the table rows.

    Paragraphs too short to hold a quote (a lone cell of a broken table, a page number, a
    fragment of a formula) are left out and counted. Pages stay separated by a form feed,
    so every passage knows its page. Control characters are removed from the readings.
    """
    default, layout, raw = (_CONTROL.sub("", reading) for reading in (default, layout, raw))
    repaired, hyphens = repair_hyphens(default, raw)
    prose_pages, layout_pages = repaired.split("\f"), layout.split("\f")
    pages, n_prose, n_rows, n_short = [], 0, 0, 0
    for number, page in enumerate(prose_pages):
        paragraphs = []
        for block in re.split(r"\n[ \t\r]*\n", page):
            if not block.strip():
                continue
            if len(matching_form(block)) < MIN_QUOTE_CHARS:
                n_short += 1
                continue
            paragraphs.append(block.strip("\n"))
        rows = table_rows(layout_pages[number]) if number < len(layout_pages) else []
        n_prose += len(paragraphs)
        n_rows += len(rows)
        pages.append("\n\n".join(paragraphs + rows))
    while pages and not pages[-1]:
        pages.pop()
    return "\f".join(pages), {"pages": len(pages), "prose_passages": n_prose, "table_rows": n_rows,
                              "left_out_short": n_short, "hyphens": hyphens}


# --- from a stored PDF to a document ---------------------------------------

# The source of the report that notes a file read to the text of a document already there:
# ``same-text:<artifact id of the file>=<document id>``.
SAME_TEXT = "same-text:"


def _readings(out_dir: Path) -> dict[str, str]:
    """What the reader left, by file name: the four files it was asked for, as text.

    The folder was written by the reader, which a hostile PDF may have taken over: a link is
    not followed, a FIFO does not hold the host, a file over its limit is not read, and
    anything else in the folder refuses the reading (security-P13, literature-P7).
    """
    try:
        left = sorted(os.listdir(out_dir))
    except OSError as error:
        raise LiteratureError(f"the reader left no text: {error}") from error
    unasked = [name for name in left if name not in READINGS]
    if unasked:
        raise LiteratureError("the reader left what it was not asked for: "
                              + ", ".join(repr(name[:60]) for name in unasked[:5]))
    readings = {}
    for name in READINGS:
        try:
            data = read_plain(out_dir, name, limit=VERSION_LIMIT if name == VERSION_FILE else READING_LIMIT)
        except OSError as error:
            raise LiteratureError(f"the reader left no text: {error}") from error
        # As text mode reads it: undecodable bytes replaced, every line end made "\n".
        readings[name] = data.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")
    return readings


def _already_read(db: Database, project_id: str, paper_id: str, artifact_id: str) -> dict | None:
    """The document (``id``, ``n_passages``) a stored file was read to, or ``None``.

    Either the document read from that file, or the one its text turned out to equal: a
    second file of the paper whose text is that of a document already there gives no new
    document, only the note ``same-text:<artifact>=<document>`` written by ``read_pdf``.
    """
    found = db.one("SELECT id, n_passages FROM document WHERE project_id = ? AND paper_id = ? "
                   "AND artifact_id = ?", (project_id, paper_id, artifact_id))
    if found is not None:
        return found
    same = db.one("SELECT source FROM artifact WHERE project_id = ? AND kind = 'report' AND source LIKE ? "
                  "ORDER BY id LIMIT 1", (project_id, f"{SAME_TEXT}{artifact_id}=%"))
    if same is None:
        return None
    return db.one("SELECT id, n_passages FROM document WHERE project_id = ? AND id = ?",
                  (project_id, same["source"].rsplit("=", 1)[1]))


def _extractor(version_text: str, image: str | None) -> str:
    found = _VERSION.search(version_text)
    where = f" in {image}" if image else " on the host"
    return (f"pdftotext {found.group(1) if found else 'unknown'}{where}; default+layout+raw; "
            "hyphens by document evidence")


def read_pdf(
    db: Database, project_id: str, paper_id: str, *, home: str | Path, prov: Provenance,
    reader: Reader, image: str | None = IMAGE,
) -> dict:
    """Read the stored PDF of a paper into a document with passages. Returns ids and counts.

    The newest stored file of the paper is read. Reading the same file again returns the
    document already there. ``image`` is only recorded (``None`` when the reader is not a container).
    """
    if prov.kind == "agent":
        raise LiteratureError("a PDF is read by a tool, never by an agent")
    kept = documents.stored(db, project_id, paper_id)
    if not kept:
        raise LiteratureError("no PDF is stored for this paper: fetch it or add it by hand first")
    pdf = kept[-1]
    existing = _already_read(db, project_id, paper_id, pdf["artifact_id"])
    if existing:
        return {"document_id": existing["id"], "passages": existing["n_passages"], "new": False}
    source = Path(home) / pdf["uri"]
    if not source.exists() or sha256_file(source) != pdf["sha256"]:
        raise HashMismatch(f"the stored PDF {pdf['uri']} is missing or no longer matches its hash")
    with tempfile.TemporaryDirectory() as tmp:
        pdf_dir, out_dir = Path(tmp) / "in", Path(tmp) / "out"
        pdf_dir.mkdir()
        out_dir.mkdir()
        shutil.copyfile(source, pdf_dir / "paper.pdf")
        wrong = reader(pdf_dir, out_dir)
        if wrong:
            raise LiteratureError(f"the PDF could not be read: {wrong}")
        left = _readings(out_dir)
        readings = {mode: left[f"{mode}.txt"] for mode in MODES}
        version_text = left[VERSION_FILE]
        text, counts = assemble(readings["default"], readings["layout"], readings["raw"])
        if not text.strip():
            raise LiteratureError("the PDF has no text layer (a scan?): reading it needs OCR, "
                                  "which is not built")
        staged = Path(tmp) / f"{paper_id}.txt"
        # Bytes, not text mode: the stored file must be the hashed text on every system
        # (text mode writes other line ends on Windows, and the hash no longer matches).
        staged.write_bytes(text.encode("utf-8"))
        stored_text, _ = store_bronze(home, staged)
        extractor = _extractor(version_text, image)
        # The document, its passages and the report of the reading are written together or not at
        # all: a document left without its report would be "read" for ever, and the instruction-like
        # passages found in it would be shown nowhere.
        with db.tx():
            out = add_document(
                db, project_id=project_id, paper_id=paper_id, text=text, version=pdf["version"],
                extractor=extractor, access="open" if pdf["version"].startswith("arxiv:") else "manual",
                prov=prov, artifact_id=pdf["artifact_id"],
                text_uri=stored_text.relative_to(Path(home)).as_posix())
            passages = db.query("SELECT ordinal, page, text FROM passage WHERE document_id = ? ORDER BY ordinal",
                                (out["document_id"],))
            if out["new"]:
                hits = [{"passage": row["ordinal"], "page": row["page"], "pattern": hit["pattern"],
                         "excerpt": hit["excerpt"]}
                        for row in passages for hit in scan_injection(row["text"])]
                report = {"paper_id": paper_id, "document_id": out["document_id"], "pdf_sha256": pdf["sha256"],
                          "version": pdf["version"], "extractor": extractor, "passages": len(passages),
                          **counts, "instruction_like": hits}
                source_of_report = f"document:{out['document_id']}"
            else:
                # This file reads to the text of a document already there: no second document and
                # no second reading report. What is kept is that this file was read, so that the
                # paper is not read again at every `literature read`.
                report = {"paper_id": paper_id, "same_text_as_document": out["document_id"],
                          "pdf_sha256": pdf["sha256"], "version": pdf["version"], "extractor": extractor}
                source_of_report = f"{SAME_TEXT}{pdf['artifact_id']}={out['document_id']}"
            staged_report = Path(tmp) / f"{paper_id}.reading.json"
            staged_report.write_bytes(canonical_json(report).encode("utf-8"))
            stored_report, digest = store_bronze(home, staged_report)
            store.insert(db, "artifact", {
                "project_id": project_id, "run_id": None, "kind": "report",
                "uri": stored_report.relative_to(Path(home)).as_posix(), "sha256": digest,
                "format": "json", "bytes": stored_report.stat().st_size,
            }, Provenance(prov.actor, source_of_report, run_ref=prov.run_ref))
        if not out["new"]:
            return {"document_id": out["document_id"], "passages": len(passages), "new": False}
    return {"document_id": out["document_id"], "passages": len(passages), "new": True,
            "report_uri": stored_report.relative_to(Path(home)).as_posix(), **counts,
            "instruction_like": hits, "extractor": extractor}


def reading_report(db: Database, project_id: str, document_id: str, home: str | Path) -> dict | None:
    """The report written when a document was read, or ``None``."""
    row = db.one("SELECT uri, sha256 FROM artifact WHERE project_id = ? AND kind = 'report' AND source = ? "
                 "ORDER BY created_at DESC, id DESC", (project_id, f"document:{document_id}"))
    if not row:
        return None
    path = Path(home) / row["uri"]
    if not path.exists() or sha256_file(path) != row["sha256"]:
        raise HashMismatch(f"the reading report {row['uri']} is missing or no longer matches its hash")
    return json.loads(path.read_text(encoding="utf-8"))


def waiting(db: Database, project_id: str) -> list[str]:
    """Papers with a stored PDF that no document was read from yet."""
    out = []
    for paper in db.query("SELECT id FROM paper WHERE project_id = ? ORDER BY created_at, id", (project_id,)):
        kept = documents.stored(db, project_id, paper["id"])
        if kept and _already_read(db, project_id, paper["id"], kept[-1]["artifact_id"]) is None:
            out.append(paper["id"])
    return out
