"""doi.org: does this DOI exist at all, whoever registered it?

Crossref holds the DOIs of one registration agency. A DOI it does not know may still be
real (DataCite issues those of arXiv and of data repositories), so "Crossref has no such
DOI" is not "the DOI names nothing". The handle service behind doi.org answers for every
agency. Read live on 2026-12-06: ``/api/handles/<doi>`` answers
``{"responseCode": 1, ...}`` for a DOI that exists and a 404 for one that does not.
"""

from __future__ import annotations

import json
import urllib.parse

from .. import USER_AGENT
from ..literature_text import normalize_doi
from .base import RegistryError, Transport, http_get

NAME = "doi"
API = "https://doi.org/api/handles"


def _http_get(url: str, headers: dict, timeout: int = 60) -> bytes:
    return http_get(url, headers, name="doi.org", timeout=timeout)


class DoiResolver:
    """Existence check. ``transport`` is replaced in tests."""

    name = NAME

    def __init__(self, *, transport: Transport | None = None):
        self._transport = transport or _http_get

    def exists(self, doi: str) -> bool:
        # the slash of the DOI is kept: the handle address is /api/handles/<prefix>/<suffix>
        url = f"{API}/{urllib.parse.quote(normalize_doi(doi), safe='/')}"
        try:
            raw = self._transport(url, {"User-Agent": USER_AGENT, "Accept": "application/json"})
        except RegistryError as error:
            if error.status == 404:
                return False
            raise
        try:
            return json.loads(raw).get("responseCode") == 1
        except (ValueError, AttributeError) as error:
            raise RegistryError("doi.org answered something that is not a handle record") from error
