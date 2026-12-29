"""Files in a folder that code we do not trust could write: read and written without being fooled.

A container's output folder is written by whatever runs inside it: a PDF reader that a hostile
file may have taken over, or a model an agent wrote. What it leaves there is data, and its kind
is data too. A link named like an expected file would make the host read, or write, wherever the
link points, with the owner's rights; a FIFO would hold the host for ever; a huge file would use
up its memory. So:

    data = read_plain(folder, "default.txt", limit=64 * 1024 * 1024)
    write_new(folder, "error.json", payload)

`read_plain` gives the bytes of a regular file directly in the folder, never through a link and
never more than ``limit`` bytes; anything else is refused with `UnsafeFile`. `write_new` puts a
new file there, never through a link and never into something the folder already held.

STATUS: tested on Linux with links (relative, absolute, dangling), a FIFO, a folder, a file over
the limit and a file swapped between the look and the open. Not run on Windows, where there is
no O_NOFOLLOW: there the look before the open and the comparison of the two stand in for it.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_BINARY = getattr(os, "O_BINARY", 0)


class UnsafeFile(OSError):
    """What a folder holds under an expected name is not a plain file that may be read."""


def _plain_name(name: str) -> str:
    if not name or name in (".", "..") or "/" in name or "\\" in name or "\0" in name:
        raise ValueError(f"{name!r} is not the name of a file directly in a folder")
    return name


def read_plain(folder: str | Path, name: str, *, limit: int) -> bytes:
    """The bytes of the regular file ``name`` directly in ``folder``, at most ``limit`` of them.

    Raises FileNotFoundError when there is nothing of that name at the look, ValueError when
    ``name`` is not the name of a file directly in the folder, and UnsafeFile when there is a
    link, a FIFO, a device or a folder, or a file of more than ``limit`` bytes, or the open is
    refused. The file is opened without following a link and without waiting for a writer.
    """
    path = Path(folder) / _plain_name(name)
    seen = os.lstat(path)
    if not stat.S_ISREG(seen.st_mode):
        raise UnsafeFile(f"{name} is not a plain file (a link, a FIFO, a device or a folder)")
    try:
        handle = os.open(path, os.O_RDONLY | _NOFOLLOW | _NONBLOCK | _BINARY)
    except OSError as error:
        # Whatever the open refuses is not a plain file to read: ELOOP (it became a link after
        # the look), or a file gone or unreadable by then.
        raise UnsafeFile(f"{name} could not be opened as a plain file: {error.strerror}") from error
    try:
        opened = os.fstat(handle)
        if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (seen.st_dev, seen.st_ino):
            raise UnsafeFile(f"{name} changed while it was opened")
        if opened.st_size > limit:
            raise UnsafeFile(f"{name} holds {opened.st_size} bytes, more than the {limit} allowed")
        chunks, size = [], 0
        while size <= limit:
            chunk = os.read(handle, min(1 << 20, limit + 1 - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
        if size > limit:
            raise UnsafeFile(f"{name} grew past the {limit} bytes allowed while it was read")
        return b"".join(chunks)
    finally:
        os.close(handle)


def write_new(folder: str | Path, name: str, data: bytes) -> None:
    """Write ``data`` to a new file ``name`` directly in ``folder``.

    Whatever the folder held under that name (a file, a link, a FIFO) is removed first, never
    followed: removing a link removes the link, not what it points to. The file is then created
    exclusively, so that nothing put in its place since is written through. A folder of that
    name is not removed, and the write fails.
    """
    path = Path(folder) / _plain_name(name)
    try:
        if not stat.S_ISDIR(os.lstat(path).st_mode):
            os.unlink(path)
    except FileNotFoundError:
        pass
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW | _BINARY, 0o644)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(handle, view):]
    finally:
        os.close(handle)
