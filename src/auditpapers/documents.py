"""The file of a paper: fetched when it is open, registered by hand when it is not.

- A PDF is fetched automatically only from a host on a short list of open archives, one
  file at a time, with a pause between files. Today the list is arXiv. Anything else
  (a publisher's site, a paywalled journal, a link someone gave) is downloaded by the
  owner and registered from the local file. Nothing here logs in anywhere.
- The address is built from the paper's registry record, never taken from a channel.
- What arrives must be a PDF and under a size limit; it is stored in the bronze layer
  under its hash, and an ``artifact`` row ties the file to the paper and to the version
  that was fetched (``arxiv:<id>v<N>``) or to the file itself (``file:<sha256>``). The tie
  is the row's provenance source, ``paper:<paper id>@<version>``: no column holds either.
- Fetching twice stores nothing twice. A stored file whose hash no longer matches is an
  error, never a silent re-download.

This module works from a paper row of the literature (``literature fetch-pdf`` and
``literature add-pdf``). The paper of a reproduction protocol, listed in a manifest, takes
the other path, in ``data.fetch``. Reading the PDF (turning it into text and passages) is
another step: see ``extraction``.
"""

from __future__ import annotations

import http.client
import tempfile
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

from . import USER_AGENT, store
from .data.fetch import HashMismatch, store_bronze
from .db import Database
from .hashing import sha256_file
from .ids import utcnow
from .literature import LiteratureError, normalize_arxiv_id, require_row
from .provenance import Provenance
from .registries.base import RegistryError

# The actor a download is recorded under: the document rows `fetch_pdf` writes (a PDF the owner
# hands over is signed by the owner).
FETCHER = "tool:fetch"
OPEN_HOSTS = ("arxiv.org",)
PDF_MAGIC = b"%PDF-"
MAX_PDF_BYTES = 80_000_000
PAUSE_S = 3.0

Download = Callable[[str, Path], None]
Versions = Callable[[str], int | None]
"""Asks the archive which version of an identifier is current. ``None``: it has none."""


class NotOpen(LiteratureError):
    """No open copy can be fetched automatically: the owner downloads the file by hand."""


def _open_host(url: str) -> bool:
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and any(host == h or host.endswith("." + h) for h in OPEN_HOSTS)


def _http_download(url: str, target: Path, timeout: int = 120) -> None:
    """One https GET to a file, refused past the size limit or if it lands on another host.

    A failure on the wire (not reached, a stall, a connection dropped, an answer cut short, a
    broken TLS record: any ``OSError`` or ``http.client.HTTPException`` of the request or the
    answer) is a ``LiteratureError`` of this paper: fetching every waiting paper goes on to the
    next. Writing the local file is outside that: a disk error is not read as a download error.
    """
    def failed(error: Exception) -> LiteratureError:
        return LiteratureError(f"{url} could not be downloaded: {type(error).__name__}: {error}"[:500])

    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        response = urllib.request.urlopen(request, timeout=timeout)  # nosec B310
    except (OSError, http.client.HTTPException) as error:            # URLError and TimeoutError are OSErrors
        raise failed(error) from error
    with response, open(target, "wb") as out:
        if not _open_host(response.geturl()):
            raise NotOpen(f"the download was redirected off the open archive: {response.geturl()}")
        taken = 0
        while True:
            try:
                chunk = response.read(1 << 16)
            except (OSError, http.client.HTTPException) as error:
                raise failed(error) from error
            if not chunk:
                break
            taken += len(chunk)
            if taken > MAX_PDF_BYTES:
                raise LiteratureError(f"the file is over {MAX_PDF_BYTES} bytes: not stored")
            out.write(chunk)
        announced = response.headers.get("Content-Length") if getattr(response, "headers", None) is not None else None
        if announced is not None and str(announced).strip().isdigit() and taken < int(announced):
            # A connection closed early reads as an ordinary end: the cut file must not be stored.
            raise LiteratureError(f"{url} ended at {taken} of the {int(announced)} bytes announced: not stored")


def current_version(client) -> Versions:
    """The question `open_pdf` asks, put to a registry client of arXiv (``registries.arxiv.Arxiv``,
    built by the caller: nothing here builds one).

    Each question waits ``PAUSE_S`` first, as a fetch does, since it is one more request to
    the archive. An archive that cannot be reached, or that has no such work, gives ``None``.
    """
    def ask(base: str) -> int | None:
        time.sleep(PAUSE_S)
        try:
            found = client.lookup(base, retrieved_at=utcnow()).record
        except RegistryError:
            return None
        return normalize_arxiv_id(found["arxiv_id"])[1] if found else None
    return ask


def open_pdf(paper: dict, versions: Versions | None = None) -> tuple[str, str]:
    """``(address, version)`` of the open PDF of a paper, from its registry record.

    A record that names an arXiv identifier without a version (a registry other than arXiv
    usually does) is completed by asking arXiv which version is current: the file fetched
    is then that version, by number, and no "latest" is ever stored.
    """
    if not paper.get("arxiv_id"):
        raise NotOpen("no open archive holds this paper under an identifier the record has: "
                      "download the PDF by hand and register it with `literature add-pdf`")
    base, version = normalize_arxiv_id(paper["arxiv_id"])
    if version is None and versions is not None:
        version = versions(base)
    if version is None:
        raise NotOpen("the record names no arXiv version and the archive was not asked, or knows none")
    return f"https://arxiv.org/pdf/{base}v{version}", f"arxiv:{base}v{version}"


def _source(paper_id: str, version: str) -> str:
    """The provenance source of a kept PDF: the tie of the file to its paper and version."""
    return f"paper:{paper_id}@{version}"


def _version_of(source: str) -> str:
    """The version in a source made by ``_source``."""
    return source.split("@", 1)[1]


def stored(db: Database, project_id: str, paper_id: str) -> list[dict]:
    """The PDFs kept for a paper, oldest first: artifact id, version, hash, location."""
    rows = db.query(
        "SELECT id, uri, sha256, bytes, source, created_at FROM artifact "
        "WHERE project_id = ? AND kind = 'paper' AND source LIKE ? ORDER BY created_at, id",
        (project_id, f"paper:{paper_id}@%"))
    return [{"artifact_id": row["id"], "version": _version_of(row["source"]), "uri": row["uri"],
             "sha256": row["sha256"], "bytes": row["bytes"]} for row in rows]


def _kept_arxiv(db: Database, project_id: str, paper: dict) -> dict | None:
    """The kept PDF that is the arXiv version the paper's record wants, or None.

    A record that names a version (``2101.00001v2``) wants that version; a record without one
    is satisfied by any kept version, and the oldest is returned. A paper with no arXiv id has
    none. An arXiv id that does not parse raises ``LiteratureError``: the caller decides whether
    that stops it (fetching one paper) or passes the paper over (listing what waits).
    """
    if not paper["arxiv_id"]:
        return None
    base, version = normalize_arxiv_id(paper["arxiv_id"])
    prefix = f"arxiv:{base}v"
    for kept in stored(db, project_id, paper["id"]):
        if kept["version"].startswith(prefix) and version in (None, int(kept["version"][len(prefix):])):
            return kept
    return None


def _check_pdf(path: Path) -> None:
    with open(path, "rb") as handle:
        head = handle.read(1024)
    if PDF_MAGIC not in head:
        raise LiteratureError("what arrived is not a PDF (a login or an error page, perhaps): not stored")
    if path.stat().st_size > MAX_PDF_BYTES:
        raise LiteratureError(f"the file is over {MAX_PDF_BYTES} bytes: not stored")


def _keep(db: Database, project_id: str, paper_id: str, version: str, staged: Path,
          home: str | Path, actor_prov: Provenance) -> dict:
    final, digest = store_bronze(home, staged, f"{paper_id}.pdf")
    prov = Provenance(actor_prov.actor, _source(paper_id, version), run_ref=actor_prov.run_ref)
    uri = final.relative_to(Path(home)).as_posix()
    size = final.stat().st_size
    artifact_id = store.insert(db, "artifact", {
        "project_id": project_id, "run_id": None, "kind": "paper",
        "uri": uri, "sha256": digest, "format": "pdf", "bytes": size}, prov)
    return {"artifact_id": artifact_id, "version": version, "sha256": digest,
            "uri": uri, "bytes": size, "new": True}


def _intact(home: str | Path, kept: dict) -> dict:
    path = Path(home) / kept["uri"]
    if not path.exists() or sha256_file(path) != kept["sha256"]:
        raise HashMismatch(f"the stored PDF {kept['uri']} is missing or no longer matches its hash")
    return dict(kept, new=False)


def fetch_pdf(
    db: Database, project_id: str, paper_id: str, *, home: str | Path, prov: Provenance,
    download: Download | None = None, versions: Versions | None = None,
) -> dict:
    """Fetch the open PDF of a paper once and tie it to the paper. Returns where it is."""
    if prov.kind == "agent":
        raise LiteratureError("a file is fetched by a tool or registered by a human, never by an agent")
    paper = require_row(db, "paper", paper_id, project_id)
    kept = _kept_arxiv(db, project_id, paper)
    if kept:
        return _intact(home, kept)                 # already fetched: the archive is not asked again
    url, version = open_pdf(paper, versions)
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / "download.pdf"
        (download or _http_download)(url, staged)
        _check_pdf(staged)
        return dict(_keep(db, project_id, paper_id, version, staged, home, prov), url=url)


def register_pdf(
    db: Database, project_id: str, paper_id: str, path: str | Path, *, home: str | Path,
    prov: Provenance,
) -> dict:
    """Tie a PDF the owner downloaded by hand to a paper. The file is copied, never moved."""
    if prov.kind != "human":
        raise LiteratureError("a file downloaded by hand is registered by a human")
    require_row(db, "paper", paper_id, project_id)
    path = Path(path)
    if not path.is_file():
        raise LiteratureError(f"no such file: {path.name}")
    _check_pdf(path)
    version = f"file:{sha256_file(path)}"
    for kept in stored(db, project_id, paper_id):
        if kept["version"] == version:
            return _intact(home, kept)
    return _keep(db, project_id, paper_id, version, path, home, prov)


def waiting(db: Database, project_id: str) -> list[str]:
    """Papers with an open copy to fetch whose wanted version is not kept yet (none at all, or not
    the version the record names), in the order they were added."""
    out = []
    for paper in db.query("SELECT id, arxiv_id FROM paper WHERE project_id = ? ORDER BY created_at, id",
                          (project_id,)):
        if not paper["arxiv_id"]:
            continue
        try:
            kept = _kept_arxiv(db, project_id, paper)
        except LiteratureError:
            continue
        if kept is None:
            out.append(paper["id"])
    return out
