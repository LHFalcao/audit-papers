"""What every registry client shares: the error, the result of a search, the https GET."""

from __future__ import annotations

import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field

Transport = Callable[[str, dict], bytes]
USER_AGENT = "auditpapers/0.0.1"


class RegistryError(RuntimeError):
    """The registry refused the request or answered something unusable.

    ``status`` is the HTTP status when there was one: a client reads 404 as "no such work",
    which is an answer and not a failure.
    """

    def __init__(self, message: str, *, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass
class SearchResult:
    registry: str
    query: str
    urls: list[str] = field(default_factory=list)
    pages: list = field(default_factory=list)
    records: list[dict] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    n_returned: int = 0
    n_matched: int | None = None
    cost_usd: float = 0.0
    note: str | None = None

    @property
    def complete(self) -> bool:
        """Did the search retrieve every work the registry said matches?"""
        return self.n_matched is not None and self.n_returned >= self.n_matched


@dataclass
class Lookup:
    """The answer to "which work is this identifier?": the record, or ``None`` if there is none.

    ``raw`` is what the registry sent, kept so the answer can be stored under its hash.
    """

    registry: str
    url: str
    raw: bytes
    record: dict | None
    # Requests made before the one above when a question took more than one: (url, raw).
    earlier: list[tuple[str, bytes]] = field(default_factory=list)


def http_get(url: str, headers: dict, *, name: str, timeout: int = 60) -> bytes:
    """One https GET. Anything but a 2xx answer raises ``RegistryError`` with the status."""
    if not url.startswith("https://"):
        raise RegistryError("registries are queried over https only")
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
            return response.read()
    except urllib.error.HTTPError as error:
        detail = error.read(500).decode("utf-8", "replace")
        raise RegistryError(f"{name} answered {error.code}: {detail}", status=error.code) from error
    except urllib.error.URLError as error:
        raise RegistryError(f"{name} could not be reached: {error.reason}") from error
