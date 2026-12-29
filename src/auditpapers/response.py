"""The answer to reviewers (phase 11): the review received, the response items, the diff, the resubmission.

    reviews(db, project_id), letters(db, project_id)                      the reviews registered; the manuscripts that are letters
    receive(db, project_id, path, home, prov)          register a review of a recorded submission
    text(db, project_id, review_id, home)               the stored review, checked against its hash
    flagged(words)                                      the passages of a review that read like an instruction
    require_open_round(db, project_id, review_id)       refuse a review whose submission was already answered
    protocols(db, project_id)                           the signed protocols an experiment may name
    add_item(db, project_id, review_id, home, prov, ..) an item the owner writes
    record_proposals(db, project_id, review_id, home, answer, run_ref=)   items an agent proposed
    items(db, project_id)                               the items, each with its state and decision
    decide(db, project_id, item_id, verdict, reason, prov)                the owner's decision
    compare(db, project_id, from_build, to_build)       what changed between two builds, writing nothing
    diff(db, project_id, from_build, to_build, home, prov)                what changed, as an artifact
    not_made(accepted, listed)                          accepted text changes the revised build does not hold
    resubmit(db, project_id, bundle_id, submitted_on, home, prov)         the owner's record
    state(db, project_id), sentence(found)              where the answer stands, for article.position

**A review received is text of someone else.** The owner registers the file; it is copied under
`private/reviews-received/` of the home, its hash is recorded, and it is scanned for
instruction-like text (security/prompts.py). The record of a review holds no word of it; the
points the items quote, and what a responder answered, are in the database. Nothing in it is
followed: a model is shown it as untrusted text, and what an agent proposes from a sentence
that reads like an instruction, whole or in part, is left out.

**Each point answered is a response item.** It quotes the review word for word (runs of spaces
and line breaks aside), names an action (a change of the text, a new analysis, a new experiment,
a rebuttal with evidence) and the records of the submitted build it changes or rests on. A new
experiment names the amendment of the study protocol it needs; that an amendment is signed
before it runs is the rule of the study, not checked here. The owner writes items, or the
responder (an agent) proposes them; the owner decides each one, and may decide again. An item
the owner wrote stands as accepted until he rejects it.

**The letter is a manuscript** of the same project, opened when the first review of a submission
is registered: an outline at gate 1, statements, a build at gate 4, by the same code as the
article. The internal review (phase 9) is not asked of it.

**The diff** lists, statement by statement, what changed between two builds of one manuscript:
reworded (the new wording supersedes the old), added, removed, or printed with other values (the same
statement bound to other records; it counts as a change of its statement). It is stored as an artifact that
depends on both builds.

**The resubmission** is the owner's record, in one act: the submission of the revised build
(`submission.record`) and a row that ties it to the submission it answers, the build of the
letter and the diff. Refused while an item waits for a decision, while the letter has no
approved build, when nothing was revised, and when an item accepted as a change of the text
names a statement or a section that the revised build holds as it was.

What closes the phase: every reviewed submission has a recorded resubmission. The record closes
its round as a signature does: what goes stale afterwards is said (`since`) and reopens nothing
here, and the database takes no new review, item or decision of an answered round.

Not covered: a review that asks for nothing has no closing (a resubmission answers at least one
point of each review); an answer that changes nothing in the text (a revised build is
required); a review that is not a text file; a round that will never be answered.

STATUS: tested on scratch databases with made-up reviews. A real model proposed items in the walks of the
three tracks on 2026-12-23 (placeholder text only); no review of a real article was registered.
"""

from __future__ import annotations

import bisect
import itertools
import json
import re
from pathlib import Path

from . import charter, contracts, manuscript, manuscript_build, manuscript_review, store, submission
from .db import Database
from .hashing import sha256_bytes, sha256_file
from .provenance import Provenance
from .security.prompts import injection_spans, scan_injection

ACTOR = "tool:response"
ROLE = "agent:responder"
CONTRACT = "response_items"
FOLDER = "private/reviews-received"
DIFFS = "responses"
ACTIONS = ("text_change", "new_analysis", "new_experiment", "rebuttal")
VERDICTS = ("accepted", "rejected")
TARGETS = manuscript_review.TARGETS
MAX_BYTES = 1_000_000
MIN_QUOTE = 12


class ResponseError(ValueError):
    """The review was not registered, the item or the decision not recorded, or the resubmission refused."""


def _article(db: Database, project_id: str) -> dict:
    found = charter.in_force(db, project_id)
    if found is None:
        raise ResponseError("the project is not an article: no signed charter is recorded in it "
                            "(`auditpapers charter sign`)")
    return found


def _squeezed(text: str) -> str:
    return " ".join(text.split())


def _made(row_id: str) -> str:
    """The part of an id that sorts by the time the row was made, whatever its table."""
    return row_id.split("_", 1)[-1]


def _plain(text: object) -> str:
    """Words an agent or a file chose, for a sentence shown to a person: no control character, at most 80."""
    return "".join(char if char.isprintable() else "?" for char in str(text))[:80]


def _approved(db: Database, project_id: str, build_id: str) -> bool:
    return db.one("SELECT 1 AS yes FROM approval WHERE project_id = ? AND gate = 4 AND subject_type = "
                  "'manuscript_build' AND subject_id = ? AND state = 'approved'", (project_id, build_id)) is not None


def _answered(db: Database, project_id: str, submission_id: str) -> dict | None:
    return db.one("SELECT * FROM resubmission WHERE project_id = ? AND answers_submission_id = ?",
                  (project_id, submission_id))


def _still_open(db: Database, project_id: str, submission_id: str) -> None:
    again = _answered(db, project_id, submission_id)
    if again is not None:
        raise ResponseError(f"the submission {submission_id} was already answered ({again['id']}): a review of the "
                            f"resubmission is registered against {again['submission_id']}")


# -- reading a review: sentences and instruction-like text -------------------------------------

_SENTENCE_END = re.compile(r"""[.!?]["')\]]* (?=[^a-z])""")


def _tokens(words: str) -> list[tuple[int, int, int]]:
    """Each run of the text that is not whitespace: where it begins and ends, and where it begins once collapsed."""
    found, at = [], 0
    for match in re.finditer(r"\S+", words):
        found.append((match.start(), match.end(), at))
        at += match.end() - match.start() + 1
    return found


def _collapsed(tokens: list[tuple[int, int, int]], offset: int) -> int:
    """Where a place of the text as written falls once its whitespace is collapsed."""
    index = bisect.bisect_right([start for start, _, _ in tokens], offset) - 1
    if index < 0:
        return 0
    start, end, at = tokens[index]
    return at + min(offset, end) - start


def _line(tokens: list[tuple[int, int, int]], words: str, place: int) -> int:
    """The line of the text as written where a place of the collapsed text falls."""
    start, end, at = tokens[max(bisect.bisect_right([at for _, _, at in tokens], place) - 1, 0)]
    return words.count("\n", 0, min(start + place - at, end)) + 1


def flagged(words: str) -> list[dict]:
    """The passages of a review that read like an instruction to a model, by the line each begins on.

    The text is scanned as written and once more with its whitespace collapsed, so that an order
    wrapped over two lines is found as well. A heuristic: expect misses and false alarms.
    """
    hits = scan_injection(words)
    seen = {(hit["pattern"], hit["line"]) for hit in hits}
    whole, tokens = _squeezed(words), _tokens(words)
    for name, start, end in injection_spans(whole):
        line = _line(tokens, words, start)
        if (name, line) not in seen:
            seen.add((name, line))
            hits.append({"pattern": name, "line": line, "excerpt": whole[start:end][:80]})
    return hits


def _sentence_cuts(words: str, whole: str, tokens: list[tuple[int, int, int]]) -> list[int]:
    """The places of the collapsed review where a sentence may end or begin, in order, by the three rules of `_instruction_spans`."""
    after_a_mark = {match.end() for match in _SENTENCE_END.finditer(whole)}
    at_a_line_end, at_an_empty_line = set(), set()
    for (_, end, _), (start, _, at) in itertools.pairwise(tokens):
        breaks = words.count("\n", end, start)
        if breaks > 1:
            at_an_empty_line.add(at)
        elif breaks and words[end - 1] in ".!?":
            at_a_line_end.add(at)
    return sorted({0, len(whole)} | after_a_mark | at_a_line_end | at_an_empty_line)


def _instruction_spans(words: str, whole: str) -> list[tuple[int, int]]:
    """The sentences of the collapsed review that hold text reading like an instruction: where each begins and ends.

    A sentence ends at a full stop, a question or an exclamation mark followed by a space and
    something that is not a small letter, at such a mark that ends a line, or at an empty line
    of the review. Without those the sentence is long, and more is left out: the owner may still
    quote it.
    """
    tokens = _tokens(words)
    cuts = _sentence_cuts(words, whole, tokens)
    found = [(start, end) for _, start, end in injection_spans(whole)]
    found += [(_collapsed(tokens, start), _collapsed(tokens, end)) for _, start, end in injection_spans(words)]
    spans = []
    for start, end in found:
        start += len(whole[start:end]) - len(whole[start:end].lstrip(" .!?:;"))     # ". Act as" begins at "Act"
        if start < end:
            spans.append((max(cut for cut in cuts if cut <= start), min(cut for cut in cuts if cut >= end)))
    return spans


def _from_an_order(words: str, whole: str, quote: str) -> bool:
    """Whether every place of the review that holds the quote touches a sentence that reads like an instruction.

    ``whole`` is the review with its runs of whitespace collapsed, which is where a quote is
    looked for. A fragment of such a sentence holds no pattern by itself, and neither does a
    quote that begins in the sentence before: the sentences are found in the review, not in the
    quote, and a line break inside one does not end it.
    """
    spans = _instruction_spans(words, whole)
    places, start = [], whole.find(quote)
    while start != -1:
        places.append((start, start + len(quote)))
        start = whole.find(quote, start + 1)
    return bool(spans and places) and all(any(a < end and begin < b for a, b in spans) for begin, end in places)


# -- the review received -----------------------------------------------------------------------

def reviews(db: Database, project_id: str) -> list[dict]:
    """The reviews registered in the project, oldest first."""
    return db.query("SELECT * FROM review_received WHERE project_id = ? ORDER BY id", (project_id,))


def letters(db: Database, project_id: str) -> set[str]:
    """The manuscripts of the project that are letters of an answer, not texts of the article."""
    return {row["letter_manuscript_id"] for row in reviews(db, project_id)}


def _read_review(path: Path) -> tuple[bytes, str]:
    """The bytes of a review file and its words, or the refusal: not a file, too large, not UTF-8, empty."""
    try:
        if not path.is_file():
            raise ResponseError("the review cannot be read: it is not a file")
        with path.open("rb") as handle:
            raw = handle.read(MAX_BYTES + 1)            # never more than the limit, whatever its size says
    except OSError as error:
        raise ResponseError(f"the review cannot be read: {error.strerror or error}") from None
    if len(raw) > MAX_BYTES:
        raise ResponseError(f"the file is larger than {MAX_BYTES} bytes: a review is registered as text")
    try:
        words = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ResponseError("the review is not a text file in UTF-8") from None
    if not words.strip():
        raise ResponseError("the file holds no text")
    return raw, words


def receive(db: Database, project_id: str, path: str | Path, home: str | Path, prov: Provenance, *,
            submission_id: str | None = None, letter: str | None = None) -> dict:
    """Register the file at ``path`` as a review of a recorded submission. The owner's act.

    ``submission_id``: the submission it is of; the newest one when not given. ``letter``: the
    name of the manuscript that is the letter of the answer, opened with the first review of a
    submission (`response-<n>` when not given). The same file again writes nothing.
    Returns the review, its hash and size, the submission, the letter and its name, the
    instruction-like passages found (``hits``) and ``already``.
    """
    if not prov.actor.startswith("human:"):
        raise ResponseError("a review received is the owner's to register")
    _article(db, project_id)
    raw, words = _read_review(Path(path))
    digest = sha256_bytes(raw)
    uri = f"{FOLDER}/{project_id}/{digest}.txt"
    copy = Path(home) / uri
    hits = flagged(words)
    with db.tx():
        if submission_id is None:
            newest = db.one("SELECT id FROM venue_submission WHERE project_id = ? ORDER BY id DESC LIMIT 1",
                            (project_id,))
            if newest is None:
                raise ResponseError("no submission of this article is on record: a review is of a submission "
                                    "(`auditpapers article submitted`)")
            submission_id = newest["id"]
        elif db.one("SELECT 1 AS yes FROM venue_submission WHERE project_id = ? AND id = ?",
                    (project_id, submission_id)) is None:
            raise ResponseError(f"{submission_id} is not a submission of this article")
        current = db.one("SELECT * FROM review_received WHERE project_id = ? AND sha256 = ?", (project_id, digest))
        if current is not None and current["submission_id"] != submission_id:
            raise ResponseError(f"this file is already registered as {current['id']}, a review of the submission "
                                f"{current['submission_id']}: a review of {submission_id} is another file")
        if current is not None:
            letter_id = current["letter_manuscript_id"]
        else:                                           # the letter opened with an earlier review, if any
            first = db.one("SELECT letter_manuscript_id FROM review_received WHERE project_id = ? "
                           "AND submission_id = ? ORDER BY id LIMIT 1", (project_id, submission_id))
            letter_id = first and first["letter_manuscript_id"]
        if letter_id is not None:
            name = db.one("SELECT name FROM manuscript WHERE id = ?", (letter_id,))["name"]
            if letter is not None and letter != name:
                raise ResponseError(f"the letter of the answer to {submission_id} is the manuscript '{name}': one "
                                    "letter answers every review of a submission")
        if current is None:
            _still_open(db, project_id, submission_id)
            if letter_id is None:                       # the first review of the submission opens its letter
                name = letter or f"response-{len(letters(db, project_id)) + 1}"
                try:
                    letter_id = manuscript.create(db, project_id, name, prov)
                except manuscript.ManuscriptError as error:
                    raise ResponseError(f"the letter was not opened: {error} (name it with --letter)") from None
            review_id = store.insert(db, "review_received", {
                "project_id": project_id, "submission_id": submission_id, "letter_manuscript_id": letter_id,
                "sha256": digest, "uri": uri, "bytes": len(raw), "instruction_like": len(hits)}, prov)
        else:
            review_id = current["id"]
        if not copy.is_file() or sha256_file(copy) != digest:
            try:
                copy.parent.mkdir(parents=True, exist_ok=True)
                copy.write_bytes(raw)
            except OSError as error:
                raise ResponseError("the copy of the review was not written under the home: "
                                    f"{error.strerror or error}") from None
    return {"review": review_id, "sha256": digest, "bytes": len(raw), "submission": submission_id,
            "letter": letter_id, "letter_name": name, "hits": hits, "already": current is not None}


def _review(db: Database, project_id: str, review_id: str) -> dict:
    row = db.one("SELECT r.*, s.build_id AS build, s.manuscript_id AS manuscript FROM review_received r "
                 "JOIN venue_submission s ON s.id = r.submission_id WHERE r.project_id = ? AND r.id = ?",
                 (project_id, review_id))
    if row is None:
        raise ResponseError(f"{review_id} is not a review received in this project")
    return row


def text(db: Database, project_id: str, review_id: str, home: str | Path) -> str:
    """The words of a review, read from its copy under the home; refused when the copy is not the file registered."""
    row = _review(db, project_id, review_id)
    copy = Path(home) / row["uri"]
    if not copy.is_file():
        raise ResponseError(f"the review {review_id} is not under the home, at {row['uri']}: register the file again "
                            f"(`auditpapers article review-received --submission {row['submission_id']}`)")
    raw = copy.read_bytes()                              # read once: what is hashed is what is returned
    if sha256_bytes(raw) != row["sha256"]:
        raise ResponseError(f"the file at {row['uri']} is not the file that was registered as {review_id}")
    return raw.decode("utf-8")


def require_open_round(db: Database, project_id: str, review_id: str) -> None:
    """Refuse when the review is not of this project, or when its submission was already answered."""
    _still_open(db, project_id, _review(db, project_id, review_id)["submission_id"])


# -- the items ---------------------------------------------------------------------------------

def protocols(db: Database, project_id: str) -> list[dict]:
    """The signed protocols of the project, oldest first: the name and the version of each."""
    return db.query("SELECT name, version FROM protocol WHERE project_id = ? AND signed = 1 ORDER BY id", (project_id,))


_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")


def _problems(known: dict[str, set[str]], words: str, *, quote: str, action: str, proposal: str,
              targets: list[tuple[str, str]], amendment: tuple[str, str] | None, by_agent: bool) -> list[str]:
    """Why an item is not recorded; empty when it may be."""
    wrong = []
    whole = _squeezed(words)
    if action not in ACTIONS:
        return [f"'{action}' is not one of {', '.join(ACTIONS)}"]
    if len(quote) < MIN_QUOTE:
        wrong.append(f"the point quoted has at least {MIN_QUOTE} characters")
    elif quote not in whole:
        wrong.append("the point quoted is not in the review word for word")
    elif by_agent and (scan_injection(quote) or _from_an_order(words, whole, quote)):
        wrong.append("the point quoted reads like an instruction to a model: it is not answered as a point of the "
                     "review")
    if not proposal.strip():
        wrong.append("an item says what is done about the point")
    for kind, target in targets:
        if kind not in known:
            wrong.append(f"'{_plain(kind)}' is not one of {', '.join(TARGETS)}")
        elif target not in known[kind]:
            wrong.append(f"{_plain(target)} is not a {kind} of the build that was submitted")
    kinds = {kind for kind, _ in targets}
    if action == "text_change" and not kinds & {"statement", "section"}:
        wrong.append("a text change names the statement or the section it changes")
    if action == "rebuttal" and not targets:
        wrong.append("a rebuttal names the evidence it rests on: at least one record of the build that was submitted")
    named = amendment is not None and all(isinstance(part, str) and part.strip() for part in amendment)
    if action == "new_experiment" and not named:
        wrong.append("a new experiment names the amendment of the study protocol it needs: its name and its version")
    if named and not all(_WORD.fullmatch(part.strip()) for part in amendment):
        wrong.append("the name and the version of an amendment are plain words: letters, digits, '.', '_' and "
                     "'-', at most 80")
    if action != "new_experiment" and amendment is not None:
        wrong.append("only a new experiment names an amendment")
    return wrong


def _insert(db: Database, project_id: str, review_id: str, prov: Provenance, *, quote: str, action: str,
            proposal: str, targets: list[tuple[str, str]], amendment: tuple[str, str] | None) -> str:
    return store.insert(db, "response_item", {
        "project_id": project_id, "review_id": review_id, "quoted_point": quote, "action": action,
        "proposal": proposal.strip(),
        "targets_json": json.dumps([{"kind": kind, "id": target} for kind, target in targets], ensure_ascii=False),
        "amendment_name": amendment and amendment[0].strip(),
        "amendment_version": amendment and amendment[1].strip()}, prov)


def add_item(db: Database, project_id: str, review_id: str, home: str | Path, prov: Provenance, *, quote: str,
             action: str, proposal: str, targets=(), amendment: tuple[str, str] | None = None) -> str:
    """Record an item the owner wrote, or refuse and write nothing. Returns its id.

    ``targets``: pairs (kind, id) of the build that was submitted. ``amendment``: the name and
    the version of the amendment of the study protocol, for a new experiment.
    """
    if not prov.actor.startswith("human:"):
        raise ResponseError("an item is written by the owner; an agent proposes through its contract")
    with db.tx():
        row = _review(db, project_id, review_id)
        _still_open(db, project_id, row["submission_id"])
        given = {"quote": _squeezed(quote), "action": action, "proposal": proposal,
                 "targets": [tuple(pair) for pair in targets], "amendment": amendment and tuple(amendment)}
        wrong = _problems(manuscript_review.targets(db, project_id, row["build"]), text(db, project_id, review_id, home),
                          by_agent=False, **given)
        if wrong:
            raise ResponseError("the item was not recorded: " + "; ".join(wrong))
        return _insert(db, project_id, review_id, prov, **given)


def record_proposals(db: Database, project_id: str, review_id: str, home: str | Path, answer: dict, *,
                     run_ref: str) -> dict:
    """Record the items an agent proposed from a review, in the contract ``response_items``.

    An item that does not quote the review word for word, that touches a sentence that reads
    like an instruction, or that names a target that is not of the submitted build is left out,
    with why. A new analysis or a new experiment may name no target.
    Returns the ids of the items recorded and the items refused.
    """
    found = contracts.errors_for(CONTRACT, answer)
    if found:
        raise ResponseError("the answer is not a set of response items: " + "; ".join(found))
    with db.tx():
        row = _review(db, project_id, review_id)
        _still_open(db, project_id, row["submission_id"])
        words = text(db, project_id, review_id, home)
        known = manuscript_review.targets(db, project_id, row["build"])
        prov = Provenance(ROLE, f"response to {review_id}", run_ref=run_ref)
        kept, refused = [], []
        had = {(item["quoted_point"], item["action"]) for item in db.query(
            "SELECT quoted_point, action FROM response_item WHERE project_id = ? AND review_id = ? AND actor = ?",
            (project_id, review_id, ROLE))}
        for number, item in enumerate(answer["items"], 1):
            named = item.get("amendment")
            given = {"quote": _squeezed(item["quoted_point"]), "action": item["action"], "proposal": item["proposal"],
                     "targets": [(target["kind"], target["id"]) for target in item["targets"]],
                     "amendment": named and (named["name"], named["version"])}
            wrong = _problems(known, words, by_agent=True, **given)
            if not wrong and (given["quote"], given["action"]) in had:
                wrong = ["the same point with the same action was already proposed for this review"]
            if wrong:
                refused.append({"number": number, "quoted_point": item["quoted_point"], "action": item["action"],
                                 "why": wrong[0]})
            else:
                had.add((given["quote"], given["action"]))
                kept.append(_insert(db, project_id, review_id, prov, **given))
    return {"items": kept, "refused": refused}


def items(db: Database, project_id: str) -> list[dict]:
    """The response items of the project, oldest first, each with its state and the decision that gave it.

    ``state``: ``accepted`` or ``rejected`` by the newest decision; without one, ``accepted``
    when the owner wrote the item and ``proposed`` when an agent did.
    """
    rows = db.query(
        "SELECT i.id, i.review_id AS review, r.submission_id AS submission, i.quoted_point AS quote, i.action, "
        "i.proposal, i.targets_json, i.amendment_name, i.amendment_version, i.actor, i.created_at "
        "FROM response_item i JOIN review_received r ON r.id = i.review_id WHERE i.project_id = ? "
        "ORDER BY i.id", (project_id,))
    decided = {}
    for row in db.query("SELECT id, item_id, verdict, reason, actor FROM response_decision WHERE project_id = ? "
                        "ORDER BY id", (project_id,)):                  # the order they were recorded in
        decided[row["item_id"]] = row
    for row in rows:
        last = decided.get(row["id"])
        row["targets"] = json.loads(row.pop("targets_json"))
        row["state"] = last["verdict"] if last else "accepted" if row["actor"].startswith("human:") else "proposed"
        row["decision"], row["reason"] = last and last["id"], last and last["reason"]
        row["decided_by"] = last and last["actor"]
        row["amendment_signed"] = bool(row["amendment_name"]) and db.one(
            "SELECT 1 AS yes FROM protocol WHERE project_id = ? AND name = ? AND version = ? AND signed = 1",
            (project_id, row["amendment_name"], row["amendment_version"])) is not None
    return rows


def decide(db: Database, project_id: str, item_id: str, verdict: str, reason: str, prov: Provenance) -> str:
    """Record the owner's decision on an item. The newest decision counts. Returns its id."""
    if not prov.actor.startswith("human:"):
        raise ResponseError("the owner decides each response item, and no one else")
    if verdict not in VERDICTS:
        raise ResponseError("an item is accepted or rejected")
    if not isinstance(reason, str) or not reason.strip():
        raise ResponseError("a decision says why")
    with db.tx():
        row = db.one("SELECT r.submission_id FROM response_item i JOIN review_received r ON r.id = i.review_id "
                     "WHERE i.project_id = ? AND i.id = ?", (project_id, item_id))
        if row is None:
            raise ResponseError(f"{item_id} is not a response item of this project")
        _still_open(db, project_id, row["submission_id"])
        return store.insert(db, "response_decision", {"project_id": project_id, "item_id": item_id, "verdict": verdict,
                                                      "reason": reason.strip()}, prov)


# -- the diff ----------------------------------------------------------------------------------

def _build(db: Database, project_id: str, build_id: str) -> dict:
    row = db.one("SELECT * FROM manuscript_build WHERE project_id = ? AND id = ?", (project_id, build_id))
    if row is None:
        raise ResponseError(f"{build_id} is not a build of this project")
    return row


def _statement_text(db: Database, project_id: str, statement_id: str) -> str:
    """The words of a statement of the project."""
    return db.one("SELECT text FROM statement WHERE project_id = ? AND id = ?", (project_id, statement_id))["text"]


def _earlier(db: Database, project_id: str, statement_id: str) -> list[str]:
    """The wordings a statement superseded, the nearest first."""
    found, current = [], statement_id
    while True:
        row = db.one("SELECT supersedes_id FROM statement WHERE project_id = ? AND id = ?", (project_id, current))
        if row is None or row["supersedes_id"] is None:
            return found
        current = row["supersedes_id"]
        found.append(current)


def compare(db: Database, project_id: str, from_build: str, to_build: str) -> dict:
    """What changed between two builds of one manuscript, statement by statement. Writes nothing."""
    if from_build == to_build:
        raise ResponseError(f"{from_build} is not compared with itself")
    old, new = _build(db, project_id, from_build), _build(db, project_id, to_build)
    if old["manuscript_id"] != new["manuscript_id"]:
        raise ResponseError(f"{from_build} and {to_build} are builds of two manuscripts")
    before_record, after_record = json.loads(old["made_from_json"]), json.loads(new["made_from_json"])
    before = {item["statement"]: item for item in before_record["statements"]}
    changes, unchanged, matched = [], 0, set()
    for item in after_record["statements"]:
        now = item["statement"]
        if now in before:
            matched.add(now)
            if before[now]["bindings"] == item["bindings"]:
                unchanged += 1
            else:
                changes.append({"change": "printed", "section": item["section"], "from_statement": now,
                                "to_statement": now, "from_values": before[now]["bindings"],
                                "to_values": item["bindings"]})
            continue
        origin = next((earlier for earlier in _earlier(db, project_id, now) if earlier in before), None)
        if origin is None:
            changes.append({"change": "added", "section": item["section"], "to_statement": now,
                            "to_text": _statement_text(db, project_id, now)})
        else:
            matched.add(origin)
            changes.append({"change": "reworded", "section": item["section"], "from_statement": origin,
                            "to_statement": now, "from_text": _statement_text(db, project_id, origin),
                            "to_text": _statement_text(db, project_id, now), "from_values": before[origin]["bindings"],
                            "to_values": item["bindings"]})
    changes += [{"change": "removed", "section": item["section"], "from_statement": gone,
                 "from_text": _statement_text(db, project_id, gone)} for gone, item in before.items() if gone not in matched]
    return {"from": from_build, "to": to_build, "manuscript": old["manuscript_id"],
            "outline": {"from": before_record["outline"]["version"], "to": after_record["outline"]["version"],
                        "changed": before_record["outline"]["body_sha256"] != after_record["outline"]["body_sha256"]},
            "unchanged": unchanged, "changes": changes}


def _counts(listed: dict) -> dict:
    found = {kind: sum(1 for item in listed["changes"] if item["change"] == kind)
             for kind in ("reworded", "added", "removed", "printed")}
    return {kind: count for kind, count in found.items() if count or kind != "printed"}


def diff(db: Database, project_id: str, from_build: str, to_build: str, home: str | Path, prov: Provenance) -> dict:
    """List what changed between two builds of one manuscript and store the list as an artifact.

    The same two builds give the diff already stored, while its file is the one recorded.
    Returns the artifact (``diff``), its path and hash, the counts and ``already``.
    """
    if prov.actor.startswith("agent:"):
        raise ResponseError("a diff is asked for by a person or a tool, never by an agent")
    home = Path(home)
    with db.tx():
        # Compared first: this is what refuses one build given twice, a build of another project and
        # builds of two manuscripts, even when the list returned below is one stored earlier.
        listed = compare(db, project_id, from_build, to_build)
        for row in db.query(
                "SELECT a.id, a.uri, a.sha256 FROM artifact a WHERE a.project_id = ? AND a.kind = 'report' "
                "AND a.format = 'diff' AND a.stale = 0 AND EXISTS (SELECT 1 FROM dependency d WHERE "
                "d.dependent_id = a.id AND d.depends_on_type = 'manuscript_build' AND d.depends_on_id = ?) "
                "ORDER BY a.created_at DESC, a.id DESC", (project_id, to_build)):
            path = home / row["uri"]
            if path.is_file() and sha256_file(path) == row["sha256"]:
                stored = json.loads(path.read_text(encoding="utf-8"))
                if (stored.get("from"), stored.get("to")) == (from_build, to_build):
                    return {"diff": row["id"], "path": path, "sha256": row["sha256"], "counts": _counts(stored),
                            "listed": stored, "already": True}
        diff_id = store.new_row_id("artifact")
        data = (json.dumps(listed, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        path = home / DIFFS / project_id / f"{diff_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        try:
            maker = Provenance(ACTOR, f"diff of {from_build} and {to_build} asked by {prov.actor}",
                               run_ref=prov.run_ref or diff_id)
            store.insert(db, "artifact", {
                "id": diff_id, "project_id": project_id, "run_id": None, "kind": "report",
                "uri": path.relative_to(home).as_posix(), "sha256": sha256_bytes(data), "format": "diff",
                "bytes": len(data)}, maker)
            for build in (from_build, to_build):
                store.insert(db, "dependency", {"project_id": project_id, "dependent_type": "artifact",
                                                "dependent_id": diff_id, "depends_on_type": "manuscript_build",
                                                "depends_on_id": build}, maker)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    return {"diff": diff_id, "path": path, "sha256": sha256_bytes(data), "counts": _counts(listed),
            "listed": listed, "already": False}


# -- the letter, the resubmission --------------------------------------------------------------

def _letter(db: Database, project_id: str, letter_id: str) -> tuple[dict | None, str | None]:
    """The newest build of a letter and why it cannot go with a resubmission, or None."""
    name = db.one("SELECT name FROM manuscript WHERE id = ?", (letter_id,))["name"]
    build = manuscript_review.newest_build(db, project_id, letter_id)
    if build is None:
        return None, f"the letter '{name}' has no build"
    if build["stale"]:
        return build, f"the build {build['id']} of the letter '{name}' is stale: build it again"
    if build["state"] != "approved":
        return build, (f"the build {build['id']} of the letter '{name}' is not approved at gate 4 "
                       f"({build['state'] or 'no request on it'})")
    return build, None


def _revised(db: Database, project_id: str, manuscript_id: str, build_id: str) -> str | None:
    """The newest build of the manuscript made after ``build_id`` that is approved and not stale."""
    rows = db.query("SELECT id, stale FROM manuscript_build WHERE project_id = ? AND manuscript_id = ? "
                    "ORDER BY id", (project_id, manuscript_id))
    ids = [row["id"] for row in rows]
    later = rows[ids.index(build_id) + 1:] if build_id in ids else []
    return next((row["id"] for row in reversed(later) if not row["stale"] and _approved(db, project_id, row["id"])),
                None)


def _round_to_answer(db: Database, project_id: str, rounds: list[dict], answers: str | None) -> dict:
    """The round of ``state`` a resubmission answers: the one named, or the only one with no resubmission."""
    if answers is None:
        waiting = [round_ for round_ in rounds if round_["resubmission"] is None]
        if not waiting:
            raise ResponseError("no submission of this article waits for an answer: " + (
                "every reviewed submission was already answered" if rounds else
                "no review of it was received (`auditpapers article review-received`)"))
        if len(waiting) > 1:
            raise ResponseError("more than one submission waits for an answer ("
                                + ", ".join(item["submission"] for item in waiting)
                                + "): name the one this bundle answers with --answers")
        return waiting[0]
    if db.one("SELECT 1 AS yes FROM venue_submission WHERE project_id = ? AND id = ?",
              (project_id, answers)) is None:
        raise ResponseError(f"{answers} is not a submission of this article")
    _still_open(db, project_id, answers)
    round_ = next((item for item in rounds if item["submission"] == answers), None)
    if round_ is None:
        raise ResponseError(f"{answers} is not answered: no review of it was received")
    return round_


def _submission_of_answer(db: Database, project_id: str, bundle_id: str, build_id: str, answered_id: str,
                          submitted_on: str, home: Path, prov: Provenance,
                          reference: str | None) -> tuple[dict, dict | None]:
    """The submission of the revised bundle: recorded now, or the one the owner recorded first.

    Returns the submission (``submission``, ``venue``) and the row recorded first, or None when
    it is recorded now. A submission recorded first is taken, not doubled, only when it answers
    no other round, was made after ``answered_id``, and agrees on the reference, the day and the
    build's approval.
    """
    recorded = db.one("SELECT id, venue, submitted_on, reference FROM venue_submission WHERE project_id = ? "
                      "AND bundle_id = ?", (project_id, bundle_id))
    if recorded is None:
        try:
            return submission.record(db, project_id, bundle_id, submitted_on, home, prov, reference=reference), None
        except submission.SubmissionError as error:
            raise ResponseError(str(error)) from None
    if db.one("SELECT 1 AS yes FROM resubmission WHERE project_id = ? AND submission_id = ?",
              (project_id, recorded["id"])) is not None:
        raise ResponseError(f"{bundle_id} was submitted as {recorded['id']}, which already answers the "
                            "review(s) of another submission")
    if _made(recorded["id"]) < _made(answered_id):
        raise ResponseError(f"{bundle_id} was recorded as submitted ({recorded['id']}) before the "
                            f"submission {answered_id} that is answered: it is no answer to it")
    if reference is not None and reference != recorded["reference"]:
        raise ResponseError(f"{bundle_id} is already recorded as submitted ({recorded['id']}) with "
                            + (f"the reference '{recorded['reference']}'" if recorded["reference"]
                               else "no reference")
                            + ": leave --reference out, and that record is tied to the answer")
    if recorded["submitted_on"] != submitted_on:
        raise ResponseError(f"{bundle_id} is already recorded as submitted on {recorded['submitted_on']} "
                            f"({recorded['id']}): give that day, and that record is tied to the answer")
    if db.one("SELECT stale FROM manuscript_build WHERE id = ?", (build_id,))["stale"] \
            or not _approved(db, project_id, build_id):
        raise ResponseError(f"the build {build_id} went stale or lost its approval since it was "
                            f"submitted as {recorded['id']}: build again, and resubmit that build")
    return {"submission": recorded["id"], "venue": recorded["venue"]}, recorded


def not_made(accepted: list[dict], listed: dict) -> list[str]:
    """The items accepted as a change of the text whose statement or section the revised build holds as it was."""
    touched = {item.get("from_statement") for item in listed["changes"]} - {None}
    sections = {item["section"] for item in listed["changes"]}
    found = []
    for item in accepted:
        if item["action"] != "text_change":
            continue
        for target in item["targets"]:
            as_it_was = (target["kind"] == "statement" and target["id"] not in touched) or \
                        (target["kind"] == "section" and target["id"] not in sections)
            if as_it_was:
                found.append(f"{item['id']} was accepted as a change of the text, and the {target['kind']} "
                             f"{target['id']} is in the revised build as it was")
    return found


def resubmit(db: Database, project_id: str, bundle_id: str, submitted_on: str, home: str | Path, prov: Provenance, *,
             answers: str | None = None, reference: str | None = None) -> dict:
    """Record that the owner answered the reviews of a submission with this bundle of a revised build.

    ``answers``: the submission answered; the one that waits for an answer when not given.
    Writes the submission of the bundle, the diff between the two builds if it is not stored,
    and the resubmission that ties them to the build of the letter. Or refuses and writes nothing.
    """
    if not prov.actor.startswith("human:"):
        raise ResponseError("a resubmission is recorded by the person who resubmitted")
    _article(db, project_id)
    home = Path(home)
    stored_diff = None                              # bound before any refusal: a diff file written here is removed
    try:
        with db.tx():
            round_ = _round_to_answer(db, project_id, state(db, project_id)["rounds"], answers)
            bundle_row = next((item for item in submission.bundles(db, project_id) if item["bundle"] == bundle_id),
                              None)
            if bundle_row is None:
                raise ResponseError(f"{bundle_id} is not a bundle of this project (`auditpapers article bundle`)")
            if bundle_row["build"] == round_["build"]:
                raise ResponseError(f"{bundle_id} is the bundle that was submitted: nothing was revised (a "
                                    "resubmission is of a newer build of the manuscript)")
            if bundle_row["manuscript"] != round_["manuscript"]:
                raise ResponseError(f"{bundle_id} is a bundle of another manuscript than the one that was submitted")
            if _made(bundle_row["build"]) < _made(round_["build"]):
                raise ResponseError(f"{bundle_id} is a bundle of the build {bundle_row['build']}, made before the one "
                                    "that was submitted: a resubmission is of a newer build of the manuscript")
            round_items = [item for item in items(db, project_id) if item["submission"] == round_["submission"]]
            if not round_items:
                raise ResponseError("no response item was written: a resubmission answers at least one point "
                                    "(`auditpapers article response-item`)")
            bare = [review for review in round_["reviews"] if not any(item["review"] == review for item in round_items)]
            if bare:
                raise ResponseError(f"{', '.join(bare)} has no response item: a resubmission answers at least one "
                                    "point of each review (`auditpapers article response-item`)")
            undecided = [item["id"] for item in round_items if item["state"] == "proposed"]
            if undecided:
                raise ResponseError(f"{', '.join(undecided)} waits for your decision "
                                    "(`auditpapers article response-decide`)")
            letter_build, refused = _letter(db, project_id, round_["letter"])
            # a stale build of the letter was refused by _letter above, so verify says no staleness here
            changed = [] if refused else manuscript_build.verify(db, project_id, letter_build["id"], home)
            if refused or changed:
                raise ResponseError("the resubmission was not recorded: " + (refused or "; ".join(changed)))
            stored_diff = diff(db, project_id, round_["build"], bundle_row["build"], home, prov)
            unmade = not_made([item for item in round_items if item["state"] == "accepted"], stored_diff["listed"])
            if unmade:
                raise ResponseError("the resubmission was not recorded: " + "; ".join(unmade)
                                    + ": change it, or decide the item again")
            answered = db.one("SELECT venue, submitted_on FROM venue_submission WHERE id = ?",
                              (round_["submission"],))
            sent, recorded = _submission_of_answer(db, project_id, bundle_id, bundle_row["build"],
                                                   round_["submission"], submitted_on, home, prov, reference)
            # after the record: submission.record, or the day of the record taken, has checked that
            # submitted_on is a date; a refusal here rolls the new submission back with the rest
            if submitted_on < answered["submitted_on"]:
                raise ResponseError(f"{submitted_on} is before {answered['submitted_on']}, the day of the "
                                    f"submission {round_['submission']} that is answered")
            tex = db.one("SELECT tex_sha256 FROM manuscript_build WHERE id = ?", (letter_build["id"],))["tex_sha256"]
            resubmission_id = store.insert(db, "resubmission", {
                "project_id": project_id, "answers_submission_id": round_["submission"],
                "submission_id": sent["submission"], "letter_build_id": letter_build["id"], "letter_tex_sha256": tex,
                "diff_id": stored_diff["diff"], "diff_sha256": stored_diff["sha256"]}, prov)
    except BaseException:
        if stored_diff is not None and not stored_diff["already"]:
            stored_diff["path"].unlink(missing_ok=True)
        raise
    return {"resubmission": resubmission_id, "submission": sent["submission"], "answers": round_["submission"],
            "build": bundle_row["build"], "letter_build": letter_build["id"], "diff": stored_diff["diff"],
            "diff_path": stored_diff["path"], "counts": stored_diff["counts"], "venue": sent["venue"],
            "submitted_on": submitted_on, "taken": recorded is not None,
            "venue_of_the_reviews": answered["venue"] if answered["venue"] != sent["venue"] else None}


# -- where the answer stands -------------------------------------------------------------------

def state(db: Database, project_id: str) -> dict:
    """Where the answer to reviewers stands: one round for each reviewed submission, and whether all are closed.

    A round's ``missing`` says what is not there yet, one sentence each, in the order it is done.
    """
    rows = reviews(db, project_id)
    every = items(db, project_id)
    rounds = []
    for submission_id in dict.fromkeys(row["submission_id"] for row in rows):
        mine = [row for row in rows if row["submission_id"] == submission_id]
        sent = db.one("SELECT manuscript_id, build_id FROM venue_submission WHERE id = ?", (submission_id,))
        its = [item for item in every if item["submission"] == submission_id]
        counts = {name: sum(1 for item in its if item["state"] == name) for name in (*VERDICTS, "proposed")}
        waiting = [item["id"] for item in its if item["state"] == "proposed"]
        letter_id = mine[0]["letter_manuscript_id"]
        letter_build, refused = _letter(db, project_id, letter_id)
        revised = _revised(db, project_id, sent["manuscript_id"], sent["build_id"])
        again = _answered(db, project_id, submission_id)
        missing, since, resubmitted = [], [], None
        bare = [row["id"] for row in mine if not any(item["review"] == row["id"] for item in its)]
        # The first words of each sentence of `missing` are read by article_acts._response to choose
        # the next act ("no response item", "wait for your decision", "no build of the manuscript
        # newer", "no resubmission is recorded"): reword a sentence here and its test there together.
        if again is None:
            if not its:
                missing.append("no response item was written (`auditpapers article respond`, "
                               "`auditpapers article response-item`)")
            elif bare:
                missing.append(f"no response item was written for {', '.join(bare)}: a resubmission answers at "
                               "least one point of each review")
            if its and waiting:
                missing.append(f"{len(waiting)} item(s) wait for your decision: {', '.join(waiting)}")
            if revised is None:
                missing.append("no build of the manuscript newer than the one submitted is approved and not stale")
            if refused:
                missing.append(refused)
            missing.append("no resubmission is recorded (`auditpapers article resubmitted`)")
        else:
            resubmitted = db.one("SELECT id, build_id, submitted_on FROM venue_submission WHERE id = ?",
                                 (again["submission_id"],))
            for what, build in (("revised build", resubmitted["build_id"]), ("letter", again["letter_build_id"])):
                if db.one("SELECT stale FROM manuscript_build WHERE id = ?", (build,))["stale"] \
                        or not _approved(db, project_id, build):
                    since.append(f"the {what} {build} went stale or lost its approval")
        rounds.append({
            "submission": submission_id, "manuscript": sent["manuscript_id"], "build": sent["build_id"],
            "reviews": [row["id"] for row in mine], "instruction_like": sum(row["instruction_like"] for row in mine),
            "items": counts, "waiting": waiting,
            "amendments": [f"{item['amendment_name']} {item['amendment_version']} ("
                           + ("a signed protocol of that name and version is on record"
                              if item["amendment_signed"] else
                              "no signed protocol of that name and version is on record") + ")"
                           for item in its if item["state"] == "accepted" and item["amendment_name"]],
            "letter": letter_id, "letter_build": again["letter_build_id"] if again else letter_build and letter_build["id"],
            "revised": resubmitted["build_id"] if resubmitted else revised,
            "resubmission": again and again["id"], "resubmitted_as": resubmitted and resubmitted["id"],
            "resubmitted_on": resubmitted and resubmitted["submitted_on"], "missing": missing, "since": since,
            "holds": again is not None and not since})
    # The recorded resubmission closes a round, as a signature does: nothing is written to an answered
    # round again, so what goes stale afterwards is said and not asked for here.
    return {"reviews": len(rows), "rounds": rounds, "letters": sorted(letters(db, project_id)),
            "closed": bool(rounds) and all(found["resubmission"] for found in rounds)}


def sentence(found: dict) -> str:
    """What `state` found, in one sentence: the first round with no resubmission, or the last one."""
    if not found["rounds"]:
        return ("no review of a submission of this article was registered "
                "(`auditpapers article review-received`, after the venue answers)")
    at = next((item for item in found["rounds"] if not item["resubmission"]), found["rounds"][-1])
    if at["resubmission"]:
        said = (f"the answer to the review(s) of {at['submission']} was resubmitted on {at['resubmitted_on']} as "
                f"{at['resubmitted_as']}, with the letter {at['letter_build']}")
        if at["since"]:
            said += ("; since then " + " and ".join(at["since"]) + ": what was sent no longer stands on the records "
                     "as it was, and the phases of the manuscript say what is next")
        return said
    counts = at["items"]
    said = (f"the submission {at['submission']}: {len(at['reviews'])} review(s) received, {at['instruction_like']} "
            f"passage(s) that read like an instruction to a model; {sum(counts.values())} item(s): "
            f"{counts['accepted']} accepted, {counts['rejected']} rejected, {counts['proposed']} to decide")
    if at["amendments"]:
        said += "; amendment(s) named: " + ", ".join(at["amendments"])
    return said + "; " + "; ".join(at["missing"])
