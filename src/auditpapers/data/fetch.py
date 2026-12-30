"""Fetch open files from their official source and pin them by hash.

The first successful download records the SHA-256 in the manifest (trust on
first use). From then on a different hash is an error, never a silent update.
Files are stored in the bronze layer under their hash and are immutable.

Paywalled papers are never downloaded here. The owner downloads them by hand
and registers the local file (see ``register_manual_paper``).

This path serves the papers and data of a manifest (a reproduction protocol). The PDF of a
paper row of the literature is fetched by ``documents``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path

import yaml

from .. import USER_AGENT
from ..contracts import load_yaml
from ..hashing import sha256_file
from ..ids import utcnow


class HashMismatch(RuntimeError):
    """The file does not match the pinned hash."""


class NotOpenAccess(PermissionError):
    """Automatic download is allowed for open-access content only."""


def bronze_path(home: str | Path, sha256: str, filename: str) -> Path:
    return Path(home) / "bronze" / "sha256" / sha256[:2] / sha256 / filename


def store_bronze(home: str | Path, source: str | Path, filename: str | None = None) -> tuple[Path, str]:
    """Copy a file into the bronze layer under its hash. Never overwrites an object that is whole.

    The copy is made under another name and moved into place, so a copy cut short (an
    interruption, a full disk) leaves no object. An object that does not have the hash it is
    filed under is still refused: what damaged it is not known, and it is the owner's to look at.
    """
    source = Path(source)
    digest = sha256_file(source)
    final = bronze_path(home, digest, filename or source.name)
    final.parent.mkdir(parents=True, exist_ok=True)
    if not final.exists():
        partial = final.with_name(f".{final.name}.{os.getpid()}.part")
        try:
            shutil.copyfile(source, partial)
            os.replace(partial, final)
        finally:
            partial.unlink(missing_ok=True)
    elif sha256_file(final) != digest:
        raise HashMismatch(f"bronze object {final} is corrupted")
    return final, digest


MAX_BYTES = 1 << 30      # the most a fetched file may hold; what a manifest names is far smaller


def received(response, out, limit: int = MAX_BYTES) -> int:
    """Copy what a response sends to ``out``, in pieces. Returns the bytes written.

    Refuses a body over ``limit`` (an endless or mistaken answer would fill the disk before any
    hash was compared) and a body shorter than the length the server announced (a connection
    closed early reads as an ordinary end, and the cut file would be hashed and pinned).
    """
    taken = 0
    while chunk := response.read(1 << 16):
        taken += len(chunk)
        if taken > limit:
            raise ValueError(f"the file is over {limit} bytes: nothing was stored")
        out.write(chunk)
    announced = response.headers.get("Content-Length") if getattr(response, "headers", None) is not None else None
    if announced is not None and str(announced).strip().isdigit() and taken < int(announced):
        raise ValueError(f"the download ended at {taken} of the {int(announced)} bytes announced: "
                         "nothing was stored")
    return taken


def _bronze_name(url: str) -> str:
    """Name a downloaded file is stored under: the last segment of its URL, or ``download``."""
    return url.rsplit("/", 1)[-1] or "download"


def _download(url: str, home: str | Path, pinned: str | None, timeout: int) -> tuple[Path, str, int]:
    if not url.startswith("https://"):
        raise ValueError("files are fetched over https only")
    filename = _bronze_name(url)
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / filename
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=timeout) as response, open(target, "wb") as out:  # nosec B310
            arrived_from = str(response.geturl() or url)
            if not arrived_from.startswith("https://"):
                raise ValueError("the download was redirected off https: nothing was stored")
            received(response, out)
        digest = sha256_file(target)
        if pinned and pinned != digest:
            raise HashMismatch(
                f"{filename}: downloaded sha256 {digest} differs from the pinned {pinned}. "
                "Nothing was stored. If the source really changed, that is a new version: "
                "record it as a decision before updating the manifest."
            )
        final, _ = store_bronze(home, target, filename)
    return final, digest, final.stat().st_size


def _dump(path: Path, manifest: dict) -> None:
    path.write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _pin(path: Path, manifest: dict, values: dict) -> None:
    """Fill fields that were ``null`` in a manifest, keeping its comments and layout.

    Each key in ``values`` must appear exactly once in the file as ``key: null``. If the
    edited text does not parse back to ``manifest``, the file is rewritten from scratch.
    """
    text = path.read_text(encoding="utf-8")
    for key, value in values.items():
        pattern = re.compile(rf"^(\s*{re.escape(key)}:\s*)null\b", re.MULTILINE)
        if len(pattern.findall(text)) != 1:
            return _dump(path, manifest)
        rendered = json.dumps(value) if isinstance(value, str) else str(value)
        text = pattern.sub(lambda match, replacement=rendered: match.group(1) + replacement, text, count=1)
    if yaml.safe_load(text) != manifest:
        return _dump(path, manifest)
    path.write_text(text, encoding="utf-8")


# --- datasets --------------------------------------------------------------

def locate(home: str | Path, manifest: dict) -> Path | None:
    """Path of the pinned dataset in the bronze layer, if present and intact."""
    if not manifest.get("sha256"):
        return None
    path = bronze_path(home, manifest["sha256"], _bronze_name(manifest["origin"]["url"]))
    if path.exists() and sha256_file(path) == manifest["sha256"]:
        return path
    return None


def fetch(manifest_path: str | Path, home: str | Path, *, timeout: int = 120) -> Path:
    manifest_path = Path(manifest_path)
    manifest = load_yaml(manifest_path, "dataset_manifest")
    final, digest, size = _download(manifest["origin"]["url"], home, manifest.get("sha256"), timeout)
    if not manifest.get("sha256"):
        values = {"sha256": digest, "bytes": size, "fetched_at": utcnow()}
        manifest.update(values)
        _pin(manifest_path, manifest, values)
    return final


# --- papers ----------------------------------------------------------------

def fetch_paper(manifest_path: str | Path, home: str | Path, *, timeout: int = 120) -> Path:
    manifest_path = Path(manifest_path)
    manifest = load_yaml(manifest_path, "paper_manifest")
    if not manifest["pdf"]["open_access"]:
        raise NotOpenAccess(
            "this paper is not open access. Download it by hand and run "
            "`auditpapers paper register <file>`; automatic download is not allowed."
        )
    final, digest, _ = _download(manifest["pdf"]["url"], home, manifest["pdf"].get("sha256"), timeout)
    if not manifest["pdf"].get("sha256"):
        manifest["pdf"]["sha256"] = digest
        _pin(manifest_path, manifest, {"sha256": digest})
    return final


def register_manual_paper(manifest_path: str | Path, pdf_path: str | Path, home: str | Path) -> Path:
    """Pin a PDF the owner downloaded by hand. The file stays local and is never committed.

    The PDF is compared with the hash on record before it is stored, so a refused file leaves
    nothing in the bronze layer.
    """
    manifest_path = Path(manifest_path)
    manifest = load_yaml(manifest_path, "paper_manifest")
    digest = sha256_file(pdf_path)
    pinned = manifest["pdf"].get("sha256")
    if pinned and pinned != digest:
        raise HashMismatch(f"this PDF ({digest}) is not the pinned version ({pinned})")
    final, _ = store_bronze(home, pdf_path)
    if not pinned:
        manifest["pdf"]["sha256"] = digest
        _pin(manifest_path, manifest, {"sha256": digest})
    return final
