"""arXiv: who a preprint is, by its identifier, and a search over the listing.

arXiv issues the identifier, so arXiv is the party asked what an arXiv id names. Written
from the API user manual (info.arxiv.org/help/api/user-manual) as known on 2026-12-06.
Lookup by identifier and by title ran against the live API on 2026-12-06; ``search`` has
not. The fixture in the tests is hand-built from the manual's description of the feed.

- One endpoint, ``/api/query``. ``id_list`` asks for identifiers; ``search_query`` searches
  with field prefixes (``ti``, ``abs``, ``au``, ``cat``, ``all``) joined by ``AND``, ``OR``,
  ``ANDNOT``; ``submittedDate:[YYYYMMDDHHMM TO YYYYMMDDHHMM]`` bounds the first submission.
- The answer is an Atom feed. ``opensearch:totalResults`` is how many works match; each
  ``entry`` has ``id`` (``http://arxiv.org/abs/<id>v<N>``, the latest version unless one
  was asked for), ``published`` (first version), ``title``, ``summary``, ``author/name``,
  and optionally ``arxiv:doi`` and ``arxiv:journal_ref`` (the published version, as the
  authors reported it).
- An identifier that names nothing comes back as an empty feed, or as one entry whose id
  is under ``/api/errors``. Both are read as "no such work".
- The manual asks for a pause of three seconds between requests. Pages are read one after
  the other with that pause.
- No key. The feed carries no licence: the field stays empty rather than guessed.
"""

from __future__ import annotations

import re
import time
import urllib.parse
import xml.etree.ElementTree as ET  # nosec B405 - a DTD or an entity is refused before parsing
from collections.abc import Callable

from .. import USER_AGENT
from ..literature_text import (
    LiteratureError,
    join_arxiv_id,
    normalize_arxiv_id,
    normalize_doi,
    title_key,
)
from .base import Lookup, RegistryError, SearchResult, Transport, http_get, short_note

NAME = "arxiv"
API = "https://export.arxiv.org/api/query"
PAGE_SIZE = 100
PAUSE_S = 3.0
TITLE_CANDIDATES = 20
TITLE_WORD_CHARS = 4
_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV = "{http://arxiv.org/schemas/atom}"
_SEARCH = "{http://a9.com/-/spec/opensearch/1.1/}"
# arXiv has no keywords field: title_abstract_keywords searches the same fields as title_abstract
_SCOPES = {"all": ("all",), "title_abstract": ("ti", "abs"), "title_abstract_keywords": ("ti", "abs")}
_OWN_SYNTAX = re.compile(r"\b(?:ti|abs|au|cat|all|co|jr|rn|id|submittedDate):")
_CATEGORY = re.compile(r"^[a-z-]+(?:\.[A-Za-z-]+)?$")
_WORD = re.compile(r"[^\W_]+")


def _http_get(url: str, headers: dict, timeout: int = 60) -> bytes:
    return http_get(url, headers, name="arXiv", timeout=timeout)


def parse_feed(raw: bytes) -> tuple[int | None, list[ET.Element]]:
    """``(total results, entries)`` of an Atom feed. Error entries are dropped."""
    head = raw[:2000].lower()
    if b"<!doctype" in head or b"<!entity" in raw.lower():
        raise RegistryError("arXiv answered a feed with a document type declaration: refused")
    try:
        root = ET.fromstring(raw)  # nosec B314 - declarations refused above
    except ET.ParseError as error:
        raise RegistryError("arXiv answered something that is not an Atom feed") from error
    if root.tag != f"{_ATOM}feed":
        raise RegistryError("arXiv answered something that is not an Atom feed")
    total = root.findtext(f"{_SEARCH}totalResults")
    entries = [entry for entry in root.findall(f"{_ATOM}entry")
               if "/api/errors" not in (entry.findtext(f"{_ATOM}id") or "")]
    return (int(total) if total and total.strip().isdigit() else None), entries


def _text(entry: ET.Element, tag: str) -> str | None:
    value = " ".join((entry.findtext(tag) or "").split())
    return value or None


def to_record(entry: ET.Element, retrieved_at: str) -> dict | None:
    """One feed entry as a ``bibliographic_record``. ``None`` without a title or a usable id."""
    title = _text(entry, f"{_ATOM}title")
    try:
        base, version = normalize_arxiv_id((entry.findtext(f"{_ATOM}id") or "").strip()
                                           .replace("http://", "https://"))
    except LiteratureError:
        return None
    if not title:
        return None
    try:
        doi = normalize_doi(entry.findtext(f"{_ARXIV}doi")) if entry.findtext(f"{_ARXIV}doi") else None
    except LiteratureError:
        doi = None
    published = (entry.findtext(f"{_ATOM}published") or "")[:4]
    pdf = next((link.get("href") for link in entry.findall(f"{_ATOM}link")
                if link.get("title") == "pdf" or link.get("type") == "application/pdf"), None)
    names = [" ".join((author.findtext(f"{_ATOM}name") or "").split())
             for author in entry.findall(f"{_ATOM}author")]
    return {
        "registry": NAME,
        "title": title,
        "authors": [name for name in names if name],
        "year": int(published) if published.isdigit() else None,
        "venue": _text(entry, f"{_ARXIV}journal_ref"),
        "doi": doi,
        "arxiv_id": join_arxiv_id(base, version),
        "openalex_id": None,
        "abstract": _text(entry, f"{_ATOM}summary"),
        "license": None,
        "open_access": True,
        "url": f"https://arxiv.org/abs/{base}",
        "pdf_url": pdf.replace("http://", "https://") if pdf else None,
        "retracted": None,
        "language": None,
        "work_type": "preprint",
        "retrieved_at": retrieved_at,
    }


def search_text(query: str, scope: str, filters: dict | None, window: dict | None) -> str:
    """The ``search_query`` for one planned query.

    A query that already uses arXiv's field prefixes is sent as written: it carries its own
    fields, and the scope is checked but not added. Plain words are
    each required in the scope's fields. The only filter is ``cat`` (a category such as
    ``cs.LG``); the protocol's window bounds the first submission date.
    """
    if scope not in _SCOPES:
        raise RegistryError(f"unknown search scope: {scope!r}")
    if _OWN_SYNTAX.search(query):
        text = f"({query.strip()})"
    else:
        words = _WORD.findall(query)
        if not words:
            raise RegistryError("the query has no searchable word")
        fields = _SCOPES[scope]
        text = " AND ".join(
            "(" + " OR ".join(f"{name}:{word}" for name in fields) + ")" if len(fields) > 1
            else f"{fields[0]}:{word}" for word in words)
    for key, value in sorted((filters or {}).items()):
        if key != "cat" or not _CATEGORY.match(str(value)):
            raise RegistryError(f"arXiv takes one filter, cat:<category>; got {key!r}: {value!r}")
        text += f" AND cat:{value}"
    if window:
        text += f" AND submittedDate:[{window['from_year']}01010000 TO {window['to_year']}12312359]"
    return text


class Arxiv:
    """Lookup and search client. ``transport`` and ``sleep`` are replaced in tests."""

    name = NAME

    def __init__(self, *, transport: Transport | None = None,
                 sleep: Callable[[float], None] | None = None):
        self._transport = transport or _http_get
        self._sleep = sleep or time.sleep

    def _get(self, params: dict) -> tuple[str, bytes]:
        url = f"{API}?{urllib.parse.urlencode(params)}"
        return url, self._transport(url, {"User-Agent": USER_AGENT, "Accept": "application/atom+xml"})

    def lookup(self, arxiv_id: str, *, retrieved_at: str) -> Lookup:
        """The work an arXiv identifier names, with or without a version."""
        base, version = normalize_arxiv_id(arxiv_id)
        asked = join_arxiv_id(base, version)
        url, raw = self._get({"id_list": asked, "max_results": "1"})
        _, entries = parse_feed(raw)
        record = to_record(entries[0], retrieved_at) if entries else None
        if record and normalize_arxiv_id(record["arxiv_id"])[0] != base:
            record = None                      # an answer about another work is no answer
        return Lookup(registry=NAME, url=url, raw=raw, record=record)

    def find_title(self, title: str, *, retrieved_at: str) -> Lookup:
        """The work with exactly this title, if the listing has one. No near matches.

        Asked twice at most: the title as a phrase, then its longer words all required (short
        words may not be indexed, and one of them required would then match nothing). Either
        way the answer counts only if exactly one returned title equals the one asked for. An
        answer in which several works carry the title ends the search with no record: a later
        answer that shows only one of them does not make the title name one work.
        """
        words = _WORD.findall(title)
        if not words:
            return Lookup(registry=NAME, url="", raw=b"", record=None)
        longer = [word for word in words if len(word) >= TITLE_WORD_CHARS] or words
        queries = ['ti:"' + " ".join(words) + '"', " AND ".join(f"ti:{word}" for word in longer)]
        wanted = title_key(title)
        earlier: list[tuple[str, bytes]] = []
        for number, query in enumerate(queries):
            if number:
                self._sleep(PAUSE_S)
            url, raw = self._get({"search_query": query, "max_results": str(TITLE_CANDIDATES)})
            _, entries = parse_feed(raw)
            records = [to_record(entry, retrieved_at) for entry in entries]
            exact = [record for record in records if record and title_key(record["title"]) == wanted]
            if exact or number == len(queries) - 1:
                return Lookup(registry=NAME, url=url, raw=raw, earlier=earlier,
                              record=exact[0] if len(exact) == 1 else None, matches=len(exact))
            earlier.append((url, raw))
        raise AssertionError("unreachable")

    def search(
        self, query: str, *, limit: int, retrieved_at: str, filters: dict | None = None,
        window: dict | None = None, scope: str = "all",
    ) -> SearchResult:
        """Run one planned query and return at most ``limit`` works, most relevant first."""
        if limit < 1:
            raise RegistryError("limit must be at least 1")
        text = search_text(query, scope, filters, window)
        result = SearchResult(registry=NAME, query=query)
        entries: list[ET.Element] = []
        while True:
            size = min(PAGE_SIZE, limit - len(entries))
            url, raw = self._get({"search_query": text, "start": str(len(entries)),
                                  "max_results": str(size), "sortBy": "relevance"})
            total, found = parse_feed(raw)
            result.urls.append(url)
            result.pages.append(raw.decode("utf-8", "replace"))
            if result.n_matched is None:
                result.n_matched = total
            entries.extend(found)
            if len(entries) >= limit or len(found) < size:
                break
            self._sleep(PAUSE_S)
        entries = entries[:limit]
        result.n_returned = len(entries)
        if result.n_matched is not None and result.n_returned < result.n_matched:
            result.note = short_note(result.n_returned, result.n_matched, limit)
        for entry in entries:
            record = to_record(entry, retrieved_at)
            if record is None:
                result.skipped.append(str(entry.findtext(f"{_ATOM}id")))
            else:
                result.records.append(record)
        return result
