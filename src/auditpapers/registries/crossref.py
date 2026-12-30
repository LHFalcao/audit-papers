"""Crossref: who a published work is, by its DOI.

Crossref registers most DOIs of journals and proceedings, so it is the party asked what
such a DOI names. Written against a live answer read on 2026-12-06
(``api.crossref.org/works/<doi>``), of which the test fixture is a trimmed copy.

- ``/works/<doi>`` answers ``{"status": "ok", "message": {...}}``; an unknown DOI is a 404.
- ``title`` and ``container-title`` are lists; ``author`` items carry ``given`` and
  ``family`` (or ``name`` for a group); ``issued.date-parts[0][0]`` is the year;
  ``abstract``, when present, is JATS markup; ``license`` items carry a ``URL``.
- ``/works?query.bibliographic=<text>`` searches by citation text. It is used for one thing:
  finding the work with exactly a given title.
- No key is needed. No contact address is sent.
- A DOI issued by another agency (DataCite issues arXiv's) is not here: 404.
"""

from __future__ import annotations

import html
import json
import re
import urllib.parse

from .. import USER_AGENT
from ..literature_text import LiteratureError, normalize_doi, title_key
from .base import Lookup, RegistryError, Transport, http_get

NAME = "crossref"
API = "https://api.crossref.org/works"
TITLE_CANDIDATES = 20
_TAG = re.compile(r"<[^>]+>")


def _http_get(url: str, headers: dict, timeout: int = 60) -> bytes:
    return http_get(url, headers, name="Crossref", timeout=timeout)


def _first(value) -> str | None:
    if isinstance(value, list):
        value = value[0] if value else None
    text = " ".join(str(value).split()) if value else ""
    return text or None


def _year(work: dict) -> int | None:
    for key in ("issued", "published", "published-online", "published-print"):
        parts = (work.get(key) or {}).get("date-parts") or [[]]
        if parts[0] and isinstance(parts[0][0], int):
            return parts[0][0]
    return None


def to_record(work: dict, retrieved_at: str) -> dict | None:
    """One Crossref work as a ``bibliographic_record``. ``None`` without a title or a DOI."""
    title = _first(work.get("title"))
    try:
        doi = normalize_doi(work.get("DOI") or "")
    except LiteratureError:
        return None
    if not title:
        return None
    authors = []
    for author in work.get("author") or []:
        name = " ".join(part for part in (author.get("given"), author.get("family")) if part)
        authors.append(" ".join((name or author.get("name") or "").split()))
    abstract = work.get("abstract")
    if abstract:
        abstract = " ".join(html.unescape(_TAG.sub(" ", abstract)).split()) or None
    licenses = [item.get("URL") for item in work.get("license") or [] if item.get("URL")]
    pdf = next((link.get("URL") for link in work.get("link") or []
                if link.get("content-type") == "application/pdf"), None)
    return {
        "registry": NAME,
        "title": html.unescape(_TAG.sub("", title)),
        "authors": [name for name in authors if name],
        "year": _year(work),
        "venue": _first(work.get("container-title")),
        "doi": doi,
        "arxiv_id": None,
        "openalex_id": None,
        "abstract": abstract,
        "license": licenses[0] if licenses else None,
        "open_access": None,
        "url": ((work.get("resource") or {}).get("primary") or {}).get("URL") or f"https://doi.org/{doi}",
        "pdf_url": pdf,
        "retracted": None,
        "language": work.get("language"),
        "work_type": work.get("type"),
        "retrieved_at": retrieved_at,
    }


class Crossref:
    """Lookup client. ``transport`` is replaced in tests; the default one uses the network."""

    name = NAME

    def __init__(self, *, transport: Transport | None = None):
        self._transport = transport or _http_get

    def _message(self, url: str) -> tuple[bytes, dict | None]:
        try:
            raw = self._transport(url, {"User-Agent": USER_AGENT, "Accept": "application/json"})
        except RegistryError as error:
            if error.status == 404:
                return b"", None
            raise
        try:
            message = json.loads(raw)["message"]
        except (ValueError, KeyError, TypeError) as error:
            raise RegistryError("Crossref answered something that is not a work") from error
        if not isinstance(message, dict):
            raise RegistryError("Crossref answered something that is not a work")
        return raw, message

    def lookup(self, doi: str, *, retrieved_at: str) -> Lookup:
        """The work a DOI names. An unknown DOI gives a lookup without a record."""
        wanted = normalize_doi(doi)
        # the DOI is one path segment (its slash is escaped), the form the tests pin
        url = f"{API}/{urllib.parse.quote(wanted, safe='')}"
        raw, message = self._message(url)
        record = to_record(message, retrieved_at) if message else None
        if record and record["doi"] != wanted:
            record = None                      # an answer about another work is no answer
        return Lookup(registry=NAME, url=url, raw=raw, record=record)

    def find_title(self, title: str, *, retrieved_at: str) -> Lookup:
        """The work with exactly this title, if Crossref has exactly one. No near matches."""
        params = {"query.bibliographic": title, "rows": str(TITLE_CANDIDATES)}
        url = f"{API}?{urllib.parse.urlencode(params)}"
        raw, message = self._message(url)
        wanted = title_key(title)
        records = [to_record(item, retrieved_at) for item in (message or {}).get("items") or []]
        exact = [record for record in records if record and title_key(record["title"]) == wanted]
        return Lookup(registry=NAME, url=url, raw=raw, record=exact[0] if len(exact) == 1 else None,
                      matches=len(exact))
