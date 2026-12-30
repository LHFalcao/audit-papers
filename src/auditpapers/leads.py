"""Leads: a suggestion that a paper exists, and the issuer's answer to "does it?".

Three things are kept apart (``literature.py`` holds the third):

1. A *discovery channel* suggests that a paper exists: the owner, a professor's list, the
   references of another paper, an AI search assistant, a model's own memory. Any number
   of channels, none trusted. What a channel says is a **lead**.
2. *Identity* is established by code, by asking the party that issued the identifier:
   arXiv for an arXiv id, Crossref for a DOI. The channel's own description of the work
   (authors, year, venue) is never stored as the work's record.
3. *Truth* is the text of the paper, checked passage by passage.

Today only ``literature add`` writes leads, in the owner's channel; the other channels are
written by the library and have no command.

A lead that resolves becomes a paper, written by the resolving tool from the registry's
answer. A lead that does not resolve stays a lead, with the reason. From a model, a lead
that names nothing is a detected fabrication, and the count of them per channel is a
measurement of that channel.

A title is resolved only by an exact match (letters and digits, case folded) to exactly
one work. A near match is not a match: the nearest real paper to an invented title is
exactly the wrong thing to register. A title that several works carry exactly (a paper and
its extended version) is not resolved either, and it is not counted as naming nothing.
"""

from __future__ import annotations

import re
import tempfile
import urllib.parse
from pathlib import Path

from . import store
from .data.fetch import store_bronze
from .db import Database
from .hashing import canonical_json
from .ids import utcnow
from .literature import (
    ARXIV_DOI_PREFIX,
    LiteratureError,
    dedup_key,
    join_arxiv_id,
    normalize_arxiv_id,
    normalize_doi,
    register_paper,
    require_row,
    title_key,
)
from .provenance import Provenance, check_write
from .registries.base import RegistryError

OWNER_CHANNEL = "owner"
# The actor a resolution is recorded under: the paper and identifier rows `resolve` writes for a
# lead (the lead itself is signed by whoever gave it).
RESOLVER = "tool:resolver"
MIN_TITLE_CHARS = 12
_CHANNEL = re.compile(r"^[a-z][a-z0-9_.:-]{0,79}$")
_DOI_IN_URL = re.compile(r"^https?://(?:dx\.)?doi\.org/(.+)$", re.IGNORECASE)
_ARXIV_IN_URL = re.compile(r"^https?://(?:www\.|export\.)?arxiv\.org/(?:abs|pdf|html)/(.+?)(?:\.pdf)?/?$",
                           re.IGNORECASE)

# Reasons a lead stays a lead. Each is written "<kind>: <details>"; the kind is what a report
# counts and what decides whether a lead is asked about again (``reason_kind``).
NOT_FOUND = "not-found"                   # the issuer has no such identifier
NO_TITLE_MATCH = "no-exact-title-match"   # no work with exactly this title
SEVERAL_TITLE_MATCHES = "several-exact-title-matches"  # real works, more than one with this title
UNSUPPORTED = "unsupported"               # a link nobody can resolve to an identifier
OTHER_AGENCY = "other-agency"             # a real DOI whose record no client here can read
NO_CLIENT = "no-client"                   # no registry client for this kind of identifier
REGISTRY_ERROR = "registry-error"         # the registry could not be asked; try again later


def reason_kind(reason: str) -> str:
    """The kind of an unresolved lead's reason: the text before its first colon."""
    return reason.split(":", 1)[0]


def parse(given: str) -> tuple[str, str]:
    """``(kind, identifier)`` of what a channel gave: a DOI, an arXiv id, a link or a title.

    Links to doi.org and arxiv.org are read as the identifier they carry. Any other link
    stays a link. Text that is none of these is a title. A DOI taken from a link loses its
    percent escapes (``%28`` is ``(``): a browser writes an old DOI with parentheses that way.
    """
    text = " ".join(given.split())
    if not text:
        raise LiteratureError("a lead needs an identifier, a link or a title")
    url = _ARXIV_IN_URL.match(text)
    if url or text.lower().startswith("arxiv:"):
        return "arxiv", join_arxiv_id(*normalize_arxiv_id(url.group(1) if url else text))
    url = _DOI_IN_URL.match(text)
    if url or text.lower().startswith(("doi:", "10.")):
        doi = normalize_doi(urllib.parse.unquote(url.group(1)) if url else text)
        if doi.startswith(ARXIV_DOI_PREFIX):
            return "arxiv", join_arxiv_id(*normalize_arxiv_id(doi[len(ARXIV_DOI_PREFIX):]))
        return "doi", doi
    if re.match(r"^https?://", text, re.IGNORECASE):
        return "url", text
    try:
        return "arxiv", join_arxiv_id(*normalize_arxiv_id(text))
    except LiteratureError:
        pass
    if len(title_key(text)) < MIN_TITLE_CHARS:
        raise LiteratureError(f"not an identifier, and too short to be a title: {given!r}")
    return "title", title_key(text)


def add(
    db: Database, project_id: str, *, channel: str, given: str, prov: Provenance,
    tool: str | None = None, prompt: str | None = None,
) -> str:
    """Record what a channel suggested. The same suggestion from the same channel is one lead."""
    if not _CHANNEL.match(channel):
        raise LiteratureError("a channel is a short lower-case name, as in owner or assistant:perplexity")
    if channel == OWNER_CHANNEL and prov.kind != "human":
        raise LiteratureError("only the owner speaks in the owner's channel")
    check_write(prov.actor, "lead")
    kind, identifier = parse(given)
    existing = db.one(
        "SELECT id FROM lead WHERE project_id = ? AND channel = ? AND kind = ? AND identifier = ?",
        (project_id, channel, kind, identifier))
    if existing:
        return existing["id"]
    return store.insert(db, "lead", {
        "project_id": project_id, "channel": channel, "tool": tool, "prompt": prompt,
        "kind": kind, "given": " ".join(given.split()), "identifier": identifier,
    }, prov)


def _ask(lead: dict, clients: dict, retrieved_at: str, answers: list):
    """``(lookup or None, reason or None)``: ask the issuer of this kind of identifier.

    Every lookup made is appended to ``answers``, so all of them are kept even when a later
    request fails.
    """
    if lead["kind"] == "url":
        return None, f"{UNSUPPORTED}: a link that carries no DOI or arXiv identifier"
    if lead["kind"] == "title":
        asked = [clients[name] for name in ("arxiv", "crossref") if name in clients]
        if not asked:
            return None, f"{NO_CLIENT}: no registry client to search a title in"
        # The first registry that holds several works with this exact title ends the search:
        # one work found in the next registry would not make the title name one work.
        for client in asked:
            found = client.find_title(lead["given"], retrieved_at=retrieved_at)
            answers.append(found)
            if found.record is not None:
                return found, None
            if (found.matches or 0) > 1:
                names = ", ".join(answer.registry for answer in answers)
                return found, (f"{SEVERAL_TITLE_MATCHES}: {found.registry} carries this exact title "
                               f"more than once (asked {names}); give the DOI or the arXiv identifier")
        names = ", ".join(client.name for client in asked)
        return answers[-1], f"{NO_TITLE_MATCH}: asked {names}"
    issuer = "arxiv" if lead["kind"] == "arxiv" else "crossref"
    if issuer not in clients:
        return None, f"{NO_CLIENT}: no client for {issuer}"
    found = clients[issuer].lookup(lead["identifier"], retrieved_at=retrieved_at)
    answers.append(found)
    if found.record is not None:
        return found, None
    if lead["kind"] == "doi" and "doi" in clients and clients["doi"].exists(lead["identifier"]):
        return found, f"{OTHER_AGENCY}: the DOI exists, but Crossref does not hold its record"
    return found, f"{NOT_FOUND}: {issuer} has no such identifier"


def _keep(home: str | Path | None, answers: list) -> tuple[str | None, str | None]:
    """Store what the registries sent under its hash: ``(sha256, uri relative to the home)``.

    One answer is stored as it came. Several (a title asked of more than one registry, or
    more than once) are stored together, in the order asked, each with its request.

    An empty answer is not stored: Crossref's 404 and the yes or no of doi.org leave no
    file, so a lead resolved from them has no response hash and its reason is the record.
    """
    parts = []
    for found in answers:
        parts += [(found.registry, url, raw) for url, raw in [*found.earlier, (found.url, found.raw)] if raw]
    if home is None or not parts:
        return None, None
    with tempfile.TemporaryDirectory() as tmp:
        if len(parts) == 1:
            staged = Path(tmp) / f"{parts[0][0]}-lookup.bin"
            staged.write_bytes(parts[0][2])
        else:
            staged = Path(tmp) / "lookups.json"
            staged.write_text(canonical_json([
                {"registry": registry, "url": url, "answer": raw.decode("utf-8", "replace")}
                for registry, url, raw in parts]), encoding="utf-8")
        stored, digest = store_bronze(home, staged)
    return digest, stored.relative_to(Path(home)).as_posix()


def same_title(db: Database, project_id: str, paper_id: str) -> list[str]:
    """Other papers of the project with the same title, letter for letter.

    A preprint and its published version carry different identifiers and are two rows on
    purpose: they can differ, and a citation names the one that was read. This only points
    the pair out; it merges nothing.
    """
    paper = db.one("SELECT title FROM paper WHERE id = ? AND project_id = ?", (paper_id, project_id))
    if not paper:
        return []
    wanted = title_key(paper["title"])
    return [row["id"] for row in db.query(
        "SELECT id, title FROM paper WHERE project_id = ? AND id <> ? ORDER BY id", (project_id, paper_id))
        if title_key(row["title"]) == wanted]


def resolve(
    db: Database, project_id: str, lead_id: str, *, clients: dict, prov: Provenance,
    home: str | Path | None = None,
) -> dict:
    """Ask the issuer what a lead names and record the answer. Returns the outcome.

    ``clients`` maps a registry name to its client. A resolved lead registers the paper from
    the registry's record (or finds the row already there); nothing the channel said about
    the work is used. Resolving again writes a new row: the earlier answer stays. A lead
    that no registry answered with bytes has no stored response, only its reason.
    """
    if prov.kind == "agent":
        raise LiteratureError("a lead is resolved by a tool that asked a registry, never by an agent")
    lead = require_row(db, "lead", lead_id, project_id)
    answers: list = []
    try:
        found, reason = _ask(lead, clients, utcnow(), answers)
    except RegistryError as error:
        found, reason = None, f"{REGISTRY_ERROR}: {error}"[:500]
    digest, uri = _keep(home, answers)
    row = {"project_id": project_id, "lead_id": lead_id, "response_sha256": digest, "response_uri": uri}
    with db.tx():
        if reason is not None:
            row.update(outcome="unresolved", reason=reason, resolver=found.registry if found else None)
            resolution_id = store.insert(db, "lead_resolution", row, prov)
            return {"lead_id": lead_id, "resolution_id": resolution_id, "outcome": "unresolved",
                    "reason": reason, "paper_id": None, "is_new": None}
        known = db.one("SELECT id FROM paper WHERE project_id = ? AND dedup_key = ?",
                       (project_id, dedup_key(found.record)))
        paper_id = register_paper(db, project_id, found.record, prov)
        row.update(outcome="resolved", paper_id=paper_id, is_new=known is None, resolver=found.registry)
        resolution_id = store.insert(db, "lead_resolution", row, prov)
    return {"lead_id": lead_id, "resolution_id": resolution_id, "outcome": "resolved", "reason": None,
            "paper_id": paper_id, "is_new": known is None, "title": found.record["title"],
            "resolver": found.registry, "same_title": same_title(db, project_id, paper_id)}


def latest(db: Database, project_id: str) -> list[dict]:
    """Every lead with its most recent resolution (``outcome`` is ``None`` if never asked)."""
    return db.query(
        "SELECT l.id, l.channel, l.tool, l.kind, l.given, l.identifier, l.actor, l.created_at, "
        "r.outcome, r.reason, r.paper_id, r.is_new, r.resolver "
        "FROM lead l LEFT JOIN lead_resolution r ON r.id = ("
        "  SELECT id FROM lead_resolution WHERE lead_id = l.id ORDER BY created_at DESC, id DESC LIMIT 1) "
        "WHERE l.project_id = ? ORDER BY l.created_at, l.id", (project_id,))


def pending(db: Database, project_id: str) -> list[str]:
    """Leads worth asking about now: never asked, or the registry could not be reached."""
    return [row["id"] for row in latest(db, project_id)
            if row["outcome"] is None
            or (row["outcome"] == "unresolved" and reason_kind(row["reason"]) in (REGISTRY_ERROR, NO_CLIENT))]


def channel_report(db: Database, project_id: str) -> list[dict]:
    """Per channel: leads, how they ended, and the papers no other channel or search gave.

    ``named_nothing`` counts leads whose identifier or exact title no registry has: from a
    model, fabrications. A title that several works carry exactly is counted with the other
    unresolved leads: it names real works. ``new_papers`` counts the resolved leads that
    brought a paper the project did not have, whenever that was: asking about a lead again
    finds the paper already there and does not take the count back. ``only_here`` counts
    papers that reached the project through this channel alone, with no other channel and no
    recorded search returning them.
    """
    rows = latest(db, project_id)
    searched = {row["paper_id"] for row in db.query(
        "SELECT DISTINCT paper_id FROM search_hit WHERE project_id = ?", (project_id,))}
    brought = {row["lead_id"] for row in db.query(
        "SELECT DISTINCT lead_id FROM lead_resolution WHERE project_id = ? AND outcome = 'resolved' "
        "AND is_new = 1", (project_id,))}
    channels_of: dict[str, set] = {}
    for row in rows:
        if row["outcome"] == "resolved":
            channels_of.setdefault(row["paper_id"], set()).add(row["channel"])
    report = []
    for channel in sorted({row["channel"] for row in rows}):
        own = [row for row in rows if row["channel"] == channel]
        papers = {row["paper_id"] for row in own if row["outcome"] == "resolved"}
        unresolved = [reason_kind(row["reason"]) for row in own if row["outcome"] == "unresolved"]
        report.append({
            "channel": channel,
            "leads": len(own),
            "resolved": sum(row["outcome"] == "resolved" for row in own),
            "new_papers": sum(row["id"] in brought for row in own if row["outcome"] == "resolved"),
            "named_nothing": sum(reason in (NOT_FOUND, NO_TITLE_MATCH) for reason in unresolved),
            "other_unresolved": sum(reason not in (NOT_FOUND, NO_TITLE_MATCH) for reason in unresolved),
            "not_asked": sum(row["outcome"] is None for row in own),
            "only_here": sum(1 for paper in papers
                             if channels_of[paper] == {channel} and paper not in searched),
        })
    return report
