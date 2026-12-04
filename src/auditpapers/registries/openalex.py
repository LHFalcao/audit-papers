"""OpenAlex works search.

Written against the API documentation as of 2026-11-29 (help.openalex.org/api) and the
shape of a live response read on 2026-12-03:

- ``search`` looks in title, abstract, full text and keywords; ``search.title_and_abstract``
  and ``search.title_abstract_keywords`` narrow it. Results come sorted by relevance.
- ``filter`` takes ``attribute:value`` pairs joined by commas; ``from_publication_date``
  and ``to_publication_date`` bound the publication date.
- ``per_page`` goes up to 100. ``cursor=*`` starts cursor paging; following ``next_cursor``
  needs an API key (401 without one), so without a key a search returns one page.
- The key travels in the ``Authorization`` header, never in the URL, so no stored URL,
  log line or error message can carry it.
- A search request is metered ($0.001 on 2026-12-03, reported in ``meta.cost_usd``) against
  a free daily allowance. The reported cost is kept with the raw response.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field

from ..literature import LiteratureError, normalize_arxiv_id, normalize_doi

NAME = "openalex"
API = "https://api.openalex.org/works"
KEY_ENV = "OPENALEX_API_KEY"
PAGE_SIZE = 100
MAX_URL_BYTES = 4000
_SCOPES = {
    "all": "search",
    "title_abstract": "search.title_and_abstract",
    "title_abstract_keywords": "search.title_abstract_keywords",
}
_FILTER_KEY = re.compile(r"^[a-z][a-z0-9_.]*$")
_ARXIV_DOI = "10.48550/arxiv."

Transport = Callable[[str, dict], bytes]


class RegistryError(RuntimeError):
    """The registry refused the request or answered something unusable."""


@dataclass
class SearchResult:
    registry: str
    query: str
    urls: list[str] = field(default_factory=list)
    pages: list[dict] = field(default_factory=list)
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


def _http_get(url: str, headers: dict, timeout: int = 60) -> bytes:
    if not url.startswith("https://"):
        raise RegistryError("registries are queried over https only")
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
            return response.read()
    except urllib.error.HTTPError as error:
        detail = error.read(500).decode("utf-8", "replace")
        raise RegistryError(f"OpenAlex answered {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise RegistryError(f"OpenAlex could not be reached: {error.reason}") from error


def filter_text(filters: dict | None, window: dict | None) -> str:
    """``attribute:value`` pairs, sorted, with the protocol's publication window."""
    pairs = {}
    if window:
        pairs["from_publication_date"] = f"{window['from_year']}-01-01"
        pairs["to_publication_date"] = f"{window['to_year']}-12-31"
    for key, value in (filters or {}).items():
        if not _FILTER_KEY.match(key):
            raise RegistryError(f"invalid filter name: {key!r}")
        text = str(value).lower() if isinstance(value, bool) else str(value)
        if not text or "," in text or "\n" in text:
            raise RegistryError(f"invalid value for filter {key!r}")
        pairs[key] = text
    return ",".join(f"{key}:{pairs[key]}" for key in sorted(pairs))


def abstract_text(inverted_index: dict | None) -> str | None:
    """Rebuild the abstract from the word -> positions map OpenAlex returns."""
    if not inverted_index:
        return None
    words = sorted((position, word) for word, positions in inverted_index.items() for position in positions)
    return " ".join(word for _, word in words) or None


def _arxiv_id(work: dict, doi: str | None) -> str | None:
    candidates = [(work.get("ids") or {}).get("arxiv")]
    candidates += [(location or {}).get("landing_page_url") for location in work.get("locations") or []]
    for candidate in candidates:
        if candidate and "arxiv.org/" in candidate:
            try:
                return normalize_arxiv_id(candidate.replace("http://", "https://"))[0]
            except LiteratureError:
                continue
    if doi and doi.startswith(_ARXIV_DOI):
        try:
            return normalize_arxiv_id(doi[len(_ARXIV_DOI):])[0]
        except LiteratureError:
            return None
    return None


def to_record(work: dict, retrieved_at: str) -> dict | None:
    """One returned work as a ``bibliographic_record``. ``None`` if it has no title or id."""
    title = (work.get("title") or work.get("display_name") or "").strip()
    openalex_id = (work.get("id") or "").rsplit("/", 1)[-1]
    if not title or not re.match(r"^W[0-9]+$", openalex_id):
        return None
    try:
        doi = normalize_doi(work["doi"]) if work.get("doi") else None
    except LiteratureError:
        doi = None
    primary = work.get("primary_location") or {}
    best = work.get("best_oa_location") or {}
    authors = [(a.get("author") or {}).get("display_name") for a in work.get("authorships") or []]
    return {
        "registry": NAME,
        "title": title,
        "authors": [name.strip() for name in authors if name and name.strip()],
        "year": work.get("publication_year"),
        "venue": (primary.get("source") or {}).get("display_name"),
        "doi": doi,
        "arxiv_id": _arxiv_id(work, doi),
        "openalex_id": openalex_id,
        "abstract": abstract_text(work.get("abstract_inverted_index")),
        "license": best.get("license") or primary.get("license"),
        "open_access": (work.get("open_access") or {}).get("is_oa"),
        "url": primary.get("landing_page_url"),
        "pdf_url": best.get("pdf_url"),
        "retracted": work.get("is_retracted"),
        "language": work.get("language"),
        "work_type": work.get("type"),
        "retrieved_at": retrieved_at,
    }


class OpenAlex:
    """Search client. ``transport`` is replaced in tests; the default one uses the network."""

    name = NAME

    def __init__(self, *, credential: str | None = None, transport: Transport | None = None):
        self._credential = credential or None
        self._transport = transport or _http_get

    def _headers(self) -> dict:
        headers = {"User-Agent": "auditpapers/0.0.1", "Accept": "application/json"}
        if self._credential:
            headers["Authorization"] = f"Bearer {self._credential}"
        return headers

    def search(
        self, query: str, *, limit: int, retrieved_at: str, filters: dict | None = None,
        window: dict | None = None, scope: str = "all",
    ) -> SearchResult:
        """Run one planned query and return at most ``limit`` works, in the registry's order."""
        if scope not in _SCOPES:
            raise RegistryError(f"unknown search scope: {scope!r}")
        if limit < 1:
            raise RegistryError("limit must be at least 1")
        params = {_SCOPES[scope]: query, "per_page": str(min(PAGE_SIZE, limit)), "cursor": "*"}
        filtered = filter_text(filters, window)
        if filtered:
            params["filter"] = filtered
        result = SearchResult(registry=NAME, query=query)
        works: list[dict] = []
        while True:
            url = f"{API}?{urllib.parse.urlencode(params)}"
            if len(url.encode("utf-8")) > MAX_URL_BYTES:
                raise RegistryError("the request is over OpenAlex's 4 KB limit: split the query in the protocol")
            try:
                page = json.loads(self._transport(url, self._headers()))
                found, meta = page["results"], page.get("meta") or {}
            except (ValueError, KeyError, TypeError) as error:
                raise RegistryError("OpenAlex answered something that is not a result page") from error
            result.urls.append(url)
            result.pages.append(page)
            result.cost_usd += float(meta.get("cost_usd") or 0.0)
            if result.n_matched is None and isinstance(meta.get("count"), int):
                result.n_matched = meta["count"]
            works.extend(found)
            cursor = meta.get("next_cursor")
            if len(works) >= limit or not found or not cursor:
                break
            if not self._credential:
                result.note = (f"no API key: only the first page was read. Set {KEY_ENV} "
                               "to follow the cursor")
                break
            params["cursor"] = cursor
        works = works[:limit]
        result.n_returned = len(works)
        if result.note is None and result.n_matched is not None and result.n_returned < result.n_matched:
            result.note = "cut at the protocol limit"
        for work in works:
            record = to_record(work, retrieved_at)
            if record is None:
                result.skipped.append(str(work.get("id")))
            else:
                result.records.append(record)
        return result
