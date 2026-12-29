"""What every registry client shares: the error, the result of a search, the https GET."""

from __future__ import annotations

import http.client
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
    """What one search through a client returned.

    ``registry`` and ``query`` are as asked. ``urls`` are the requests, one per request, never
    with a key. ``pages`` is one entry per page as the client read it (a parsed JSON object for
    OpenAlex, the decoded text of the Atom feed for arXiv), kept so ``run_search`` can store
    what came back. ``records`` are the works that became a bibliographic record; ``skipped``
    holds the ids of those that did not. ``n_returned`` is how many works the registry sent
    (cut at the limit); ``n_matched`` is how many it said match, None when it did not say.
    ``note`` says why fewer were returned than matched.
    """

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
    # For a question by title: how many returned works carry exactly that title. Two or more
    # is an answer too (real works, too many to choose from), not "no such work".
    matches: int | None = None


def short_note(returned: int, matched: int, limit: int) -> str:
    """Why a search returned fewer works than the registry matched: the protocol's limit, or a
    registry that stopped sending before it (a short or empty page). The two call for different
    acts: raise the limit, or run the search again."""
    if returned >= limit:
        return "cut at the protocol limit"
    return f"the registry stopped sending before the limit: {returned} of {matched} retrieved; run the search again"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A registry is asked at the address written here and nowhere else: a redirect would carry
    the request's headers, a key among them, to another host, or to the same one in clear."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None                      # urllib then raises the HTTPError of the redirect's status


_OPENER = urllib.request.build_opener(_NoRedirect)


def _open(request, timeout):
    return _OPENER.open(request, timeout=timeout)


def http_get(url: str, headers: dict, *, name: str, timeout: int = 60) -> bytes:
    """One https GET. Anything but a 2xx answer raises ``RegistryError`` with the status.

    A failure on the wire is a ``RegistryError`` too, without a status: a stall while the
    answer is read (``TimeoutError``), an answer cut short (``IncompleteRead``), a connection
    dropped or reset. ``urlopen`` turns only the failures of the request into ``URLError``,
    not those of reading the answer. Callers then record the registry as not reachable and
    ask again later, instead of stopping with a traceback.
    """
    if not url.startswith("https://"):
        raise RegistryError("registries are queried over https only")
    request = urllib.request.Request(url, headers=headers)
    try:
        with _open(request, timeout=timeout) as response:      # https only (checked above), no redirect
            return response.read()
    except urllib.error.HTTPError as error:
        detail = error.read(500).decode("utf-8", "replace")
        raise RegistryError(f"{name} answered {error.code}: {detail}", status=error.code) from error
    except urllib.error.URLError as error:
        raise RegistryError(f"{name} could not be reached: {error.reason}") from error
    except (OSError, http.client.HTTPException) as error:   # TimeoutError and ConnectionError are OSError
        raise RegistryError(f"{name} could not be read: {type(error).__name__}: {error}"[:500]) from error
