"""Code of someone else, used by a job: fetched at a pinned commit, never copied in.

A manifest (``third_party/<name>/manifest.yaml``) says where the code comes from, at which
commit, under which licence, and which files are used. Only licences on a short permissive
list are accepted by the manifest's schema, and the licence file is one of the files used.

``fetch`` downloads the archive of that commit from GitHub into the bronze layer. The
first time, the hash of every file used is written to ``manifest.lock.json`` beside the
manifest (trust on first use); from then on a file whose content differs is refused. The
archive's own hash is recorded too, but not required to match: GitHub builds these
archives on request and does not promise the same bytes forever, while the files inside,
at a commit, cannot change. The lock's archive hash is therefore that of the first
download; an archive built differently later is kept under its own hash and found again
by its files.

``unpack`` copies the files used, and nothing else, into a job's code folder.
"""

from __future__ import annotations

import json
import tempfile
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from . import USER_AGENT
from .contracts import load_yaml
from .data.fetch import HashMismatch, received, store_bronze
from .hashing import sha256_bytes, sha256_file
from .ids import utcnow

LOCK = "manifest.lock.json"
HOSTS = ("github.com", "codeload.github.com")
MAX_ARCHIVE_BYTES = 200_000_000

Download = Callable[[str, Path], None]


class ThirdPartyError(ValueError):
    """The code cannot be used as the manifest describes it."""


def load(manifest_path: str | Path) -> dict:
    """The manifest, checked against its schema and against the rule the schema cannot say:
    the licence file is one of the files used (else ``ThirdPartyError``, before any download)."""
    manifest = load_yaml(Path(manifest_path), "third_party_manifest")
    if manifest["license"]["file"] not in manifest["used_files"]:
        raise ThirdPartyError("the licence file must be one of the files used")
    return manifest


def archive_url(manifest: dict) -> str:
    return f"{manifest['origin']['repository']}/archive/{manifest['origin']['commit']}.zip"


def _from_github(url: str) -> bool:
    parts = urllib.parse.urlsplit(url)
    return parts.scheme == "https" and (parts.hostname or "").lower() in HOSTS


def _http_download(url: str, target: Path, timeout: int = 300) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response, open(target, "wb") as out:  # nosec B310
        if not _from_github(response.geturl()):
            raise ThirdPartyError(f"the download was redirected off GitHub: {response.geturl()}")
        # The loop of every download: a ceiling, and a body shorter than announced is refused.
        try:
            received(response, out, MAX_ARCHIVE_BYTES)
        except ValueError as error:
            raise ThirdPartyError(f"the archive could not be taken whole: {error}") from error


def _members(archive: Path, manifest: dict) -> dict[str, bytes]:
    """The content of every file used, read from the archive (one top folder is stripped)."""
    try:
        with zipfile.ZipFile(archive) as packed:
            names = packed.namelist()
            tops = {name.split("/", 1)[0] for name in names}
            if len(tops) != 1:
                raise ThirdPartyError("the archive does not hold exactly one top folder")
            top = tops.pop()
            found = {}
            for wanted in manifest["used_files"]:
                try:
                    found[wanted] = packed.read(f"{top}/{wanted}")
                except KeyError as error:
                    raise ThirdPartyError(f"{wanted} is not in the archive of this commit") from error
    except zipfile.BadZipFile as error:
        raise ThirdPartyError("what was downloaded is not a zip archive") from error
    return found


def _file_hashes(archive: Path, manifest: dict) -> dict[str, str]:
    return {path: sha256_bytes(content) for path, content in _members(archive, manifest).items()}


def _stored_archive(home: str | Path, name: str, manifest: dict, lock: dict) -> tuple[Path, dict] | None:
    """An archive of this name already in bronze whose files used are the pinned ones, or None.

    Returns the archive, filed under its own hash, and the hash of every file used. Every
    stored object of the name is a candidate, not only the one under the lock's hash. One
    whose bytes do not match the hash it is filed under, that is not a usable archive, or
    whose files differ from the lock is passed over: what is downloaded instead is checked
    against the lock as usual, so a changed file is still refused there.
    """
    for candidate in sorted((Path(home) / "bronze" / "sha256").glob(f"*/*/{name}")):
        if sha256_file(candidate) != candidate.parent.name:
            continue
        try:
            files = _file_hashes(candidate, manifest)
        except ThirdPartyError:
            continue
        if files == lock["files"]:
            return candidate, files
    return None


def _read_lock(path: Path) -> dict | None:
    """The lock beside a manifest as `fetch` wrote it, or None when the code was never pinned.

    A lock that is not an object holding the commit, the archive hash and the hash of every file
    used is refused, and never read as "no lock": pinning again is a decision, made by removing
    the file on purpose.
    """
    if not path.is_file():
        return None
    try:
        lock = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        lock = None
    whole = (isinstance(lock, dict) and isinstance(lock.get("commit"), str)
             and isinstance(lock.get("archive_sha256"), str) and isinstance(lock.get("files"), dict))
    if not whole:
        raise ThirdPartyError(f"{path.name} is not a lock file this code wrote (a JSON object with `commit`, "
                              "`archive_sha256` and `files`): restore it, or remove it on purpose to pin the "
                              "code again")
    return lock


def fetch(manifest_path: str | Path, home: str | Path, *, download: Download | None = None) -> dict:
    """Fetch the pinned commit once, check the files used against the lock, or write the lock.

    Returns ``{"archive", "archive_sha256", "files", "pinned_now"}``.
    """
    manifest_path = Path(manifest_path)
    manifest = load(manifest_path)
    lock_path = manifest_path.with_name(LOCK)
    lock = _read_lock(lock_path)
    if lock and lock.get("commit") != manifest["origin"]["commit"]:
        raise ThirdPartyError("the lock was written for another commit: a new commit is a new decision; "
                              "remove the lock on purpose to pin it again")
    name = f"{manifest['name']}-{manifest['origin']['commit'][:12]}.zip"
    found = _stored_archive(home, name, manifest, lock) if lock else None
    if found:
        stored, files = found
        return {"archive": stored, "archive_sha256": stored.parent.name, "files": files, "pinned_now": False}
    url = archive_url(manifest)
    if not _from_github(url):
        raise ThirdPartyError("third-party code is fetched from GitHub over https only")
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / name
        (download or _http_download)(url, staged)
        stored, digest = store_bronze(home, staged, name)
    files = _file_hashes(stored, manifest)
    if lock:
        changed = sorted(path for path in files if lock["files"].get(path) != files[path])
        if changed or set(lock["files"]) != set(files):
            raise HashMismatch(f"files of {manifest['name']} differ from the pinned ones: "
                               f"{', '.join(changed) or 'the list of files changed'}")
    else:
        lock_path.write_text(json.dumps({
            "name": manifest["name"], "commit": manifest["origin"]["commit"],
            "archive_sha256": digest, "files": files, "pinned_at": utcnow(),
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return {"archive": stored, "archive_sha256": digest, "files": files, "pinned_now": lock is None}


def unpack(manifest_path: str | Path, home: str | Path, destination: str | Path, *,
           download: Download | None = None) -> dict:
    """Copy the files used into ``destination/<name>/``, as pinned. Returns ``{path: sha256}``.

    Paths keep their place under the manifest's ``import_root`` when it has one, so the
    code's own imports work with that folder on the path; every file outside it (the
    licence file, or every file when there is no import root) goes at the top by its name.
    Two files used that would land on one place are refused before anything is fetched.
    """
    manifest = load(manifest_path)
    root = (manifest.get("import_root") or "").strip("/")
    places = {path: path[len(root) + 1:] if root and path.startswith(root + "/") else Path(path).name
              for path in manifest["used_files"]}
    clashes = sorted(relative for relative, count in Counter(places.values()).items() if count > 1)
    if clashes:
        raise ThirdPartyError(f"files used of {manifest['name']} would land on one place: {', '.join(clashes)}")
    fetched = fetch(manifest_path, home, download=download)
    target = Path(destination) / manifest["name"]
    written = {}
    for path, content in _members(fetched["archive"], manifest).items():
        relative = places[path]
        place = target / relative
        place.parent.mkdir(parents=True, exist_ok=True)
        place.write_bytes(content)
        written[relative] = fetched["files"][path]
    (target / "ORIGIN.json").write_text(json.dumps({
        "name": manifest["name"], "repository": manifest["origin"]["repository"],
        "commit": manifest["origin"]["commit"], "license": manifest["license"]["spdx"],
        "files": written}, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    return written
