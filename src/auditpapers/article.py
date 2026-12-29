"""Where an article stands, read from the database (ADR-061).

    position(db, project_id, home) -> Position | None

`article_acts` reads the same records to name the next act, through the five readings of the
phases that are public here: `flow_line`, `studies`, `study_line`, `texts` and `newest_builds`.

An article is a project with a charter in force (`charter.in_force`). Its position is the phases
of its track, in order, each with what the records say of it, then where the next move is and
whose it is. Nothing is written and no worker is called: this says where the article is, it does
not move it.

A phase is in one of four states:

  closed       a record closes it, and the record is named
  open         records of it exist and none closes it
  not started  no record of it exists
  not built    no code of this system runs it (no phase today)

A phase is never shown as closed because a later one started. What each phase is read from:

  - no record can close some phases today (``closes`` is False): the analysis (no gate by design)
    and the code of a study (no gate looks at it). They are shown open, with that sentence, and
    the next move is looked for after them. An open earlier phase is reported, never refused
    (ADR-061).
  - the literature (phase 1) is read with `literature_gate.state`: closed when, for each review of
    the project, the inclusion list and the citations are approved at gate 6 and what each request
    hashed is still what the database holds. A change since reopens it, and the sentence says to
    ask again. The owner is named as the one to move when a request waits for him, when one must
    be asked again, or when one can be asked for.
  - the conclusions of a survey come from its review (phase 7, read with
    `review_conclusions.state`): closed when, for each review of the project, the request of gate 4
    on its graded statements and its counts is approved and what it hashed is still what the
    database holds. A change since reopens it. It is read so only for an article with no experiment
    line; one that holds experiment records reads phase 7 from them.
  - the internal review (phase 9) is read with `manuscript_review.state`, for each manuscript: it is
    closed when it is closed for each of them, and not started while no build was read.
  - the submission (phase 10) is read with `submission.state`: closed when the owner recorded a
    submission whose build is still approved and not stale; open once a bundle was exported.
  - the answer to reviewers (phase 11) is read with `response.state`: not started while no review
    of a submission is registered, closed when every reviewed submission has a recorded resubmission
    (what goes stale afterwards is said in the line and reopens nothing here). The letter of an
    answer is a manuscript of the project, and it is left out of phases 8 and 9: they are about the
    texts of the article.
  - the archive (phase 12) is closed by the owner's archiving of the project and by nothing
    else. Its sentence names the newest release bundle (`release.newest`), says when an approved
    build is not in it, and says when the project was archived with none.
  - phases 3 to 7 are not computed again here. An agents' experiment is read with
    `flow.position`; a study with its signature, the state of its planned runs (`grid.state`) and
    the request on its conclusions. With several studies a phase is closed when it is closed for
    each of them.

A project whose charter changed type keeps what it recorded before: the phases outside the new
track that have records are listed in ``outside``.

STATUS: tested on scratch databases: a fresh article of each type, a signed review, one and two
studies signed and run, a request at gate 4 and its decision, a charter signed again with
another type, a manuscript, the readings and comments of its internal review, the answer to a review received,
lessons. The reading of an agents' flow is tested on positions made by the tests, not on a flow that ran; the closing of the manuscript's phase on build rows made by
the tests. Never run on a real article.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from . import (
    approvals,
    charter,
    design,
    flow,
    grid,
    hypotheses,
    ideas,
    literature_gate,
    manuscript_review,
    release,
    response,
    review_conclusions,
    submission,
)
from .db import Database
from .signing import RATIONALE

CLOSED, OPEN, NOT_STARTED, NOT_BUILT = "closed", "open", "not started", "not built"
OWNER = flow.OWNER
# Phases no code of this system runs: they would be in a track with nothing to record them. There
# is none today; the state stays so that a phase added to a track before its code can say so.
UNBUILT = ()
# The phases that are stages of the agents' flow, in the order the flow goes through them, each with
# the stages of the flow it holds (the keys of `flow.Position.ids`); `_STAGE` is the phase of each stage.
_FLOW = ((3, ("plan",)), (4, ("code", "review")), (5, ("execution",)), (7, ("conclusions",)))
_STAGE = {key: number for number, keys in _FLOW for key in keys}
# A decision of the owner on the conclusions closes phase 7 either way, as it ends the agents' flow.
_CONCLUSIONS_CLOSED = ("approved", "rejected")
_NO_CLOSING = "no record closes this phase yet"


@dataclass(frozen=True)
class Phase:
    number: int
    name: str
    state: str                 # closed | open | not started | not built
    what: str                  # one sentence
    ids: tuple[str, ...] = ()  # the records that say so
    closes: bool = True        # whether a record can close this phase today
    next: str | None = None    # whose move it is in this phase, when the records name one

    def to_dict(self) -> dict:
        return {"number": self.number, "name": self.name, "state": self.state, "what": self.what,
                "ids": list(self.ids), "closes": self.closes, "next": self.next}


@dataclass(frozen=True)
class Position:
    project: str
    project_id: str
    article_type: str
    charter: dict                  # id, version, sha256, signed_by, signed_at of the charter in force
    phases: tuple[Phase, ...]      # the phases of the track, in order
    outside: tuple[Phase, ...]     # phases outside the track that have records
    first_open: int | None         # the first phase of the track that is not closed
    at: int | None                 # the phase the next move is in
    next: str | None               # whose move it is
    waiting: tuple[dict, ...]      # the requests that wait for the owner in this project
    what: str                      # one sentence, for a person or a cold session
    # What the phases 3, 4, 5 and 7 were put together from, kept for `article_acts`, which names the act
    # of one experiment; `to_dict` leaves both out, since the phases already say what a reader needs.
    # One entry per experiment, in the order they are read: the agents' line (name None), then each
    # study by name, each with its own phases 3, 4, 5 and 7.
    experiments: tuple[tuple[str | None, dict[int, Phase]], ...] = ()
    survey: bool = False           # phase 7 is the conclusions of the reviews: no experiment, none in the track

    def to_dict(self) -> dict:
        return {"project": self.project, "project_id": self.project_id, "article_type": self.article_type,
                "charter": self.charter, "phases": [phase.to_dict() for phase in self.phases],
                "outside": [phase.to_dict() for phase in self.outside], "first_open": self.first_open,
                "at": self.at, "next": self.next, "waiting": list(self.waiting), "what": self.what}


def _project(db: Database, project_id: str) -> dict:
    return db.one("SELECT name, status FROM project WHERE id = ?", (project_id,))


def _phase(number: int, state: str, what: str, ids=(), *, closes: bool = True, mover: str | None = None) -> Phase:
    return Phase(number, charter.PHASES[number], state, what, tuple(ids), closes, mover)


# ------------------------------------------------------------------ phases 0, 1, 2
def _ideation(db: Database, project_id: str) -> Phase:
    """Phase 2 from the ideas of the article and the owner's decisions on them (`ideas.state`).

    Closed by an idea whose request at gate 1 stands approved: with several, the one decided last
    is the idea of the article. Open while ideas are recorded and none is approved, not started
    with none; the move is the owner's in both, since he writes, sends and decides. No reason of
    his is said here: the position goes into the manifest of a release.
    """
    found = ideas.state(db, project_id)
    chosen = found["approved"]
    if chosen:
        more = len(chosen["others"])
        what = f"the idea of the article is {chosen['id']}, approved at gate 1 ({chosen['approval_id']})"
        if more:
            what += f", the one decided last; {more + 1} ideas are approved"
        return _phase(2, CLOSED, what, (chosen["id"], chosen["approval_id"]))
    if not found["count"]:
        return _phase(2, NOT_STARTED, "no idea is recorded: `auditpapers article idea` records yours, "
                                      "`auditpapers article ideate` asks for proposals", mover=OWNER)
    return _phase(2, OPEN, f"ideas recorded: {found['count']} (waiting at gate 1: {len(found['waiting'])}; rejected: "
                           f"{found['rejected']}; not asked: {found['not_asked']}); none is approved: "
                           "`auditpapers article ideas` lists them", found["waiting"], mover=OWNER)


def _charter_phase(found: dict) -> Phase:
    return _phase(0, CLOSED, f"charter {found['version']} ({found['article_type']}) signed by "
                             f"{found['signed_by']} at {found['signed_at']}", (found["id"], found["decision_id"]))


def _literature(db: Database, project_id: str) -> Phase:
    signed = db.query("SELECT id, subject_id, subject_sha256 FROM decision WHERE project_id = ? AND subject_type = 'protocol' "
                      "AND rationale = ? AND verdict = 'approved' ORDER BY created_at, id",
                      (project_id, RATIONALE["review_protocol"]))
    searches = db.one("SELECT COUNT(*) AS n FROM search_run WHERE project_id = ?", (project_id,))["n"]
    if not signed and not searches:
        return _phase(1, NOT_STARTED, "no review protocol of this article is signed and no search is recorded",
                      mover=OWNER)
    names = ", ".join(sorted({row["subject_id"] for row in signed})) or "none"
    head = f"review protocol signed: {names}; searches recorded: {searches}"
    ids = [row["id"] for row in signed]
    reviews = literature_gate.state(db, project_id)
    if not reviews:
        return _phase(1, OPEN, f"{head}; no signed version of a review is recorded with its papers yet, so nothing "
                               "can be asked at gate 6: `literature status` says where it stands", ids)
    ids += [review[part]["approval"] for review in reviews for part in literature_gate.PARTS
            if review[part]["approval"]]
    # A review whose newest signature is on a version that is not recorded (no search of it ran, or the
    # version he signed last was never recorded) is not a closed one: gate 6 would be read on another text.
    newest = {row["subject_id"]: row["subject_sha256"] for row in signed}       # ordered: the last one stays
    recorded = {(row["name"], row["sha256"]) for row in db.query(
        "SELECT name, sha256 FROM protocol WHERE project_id = ? AND signed = 1", (project_id,))}
    unrecorded = sorted(name for name, sha256 in newest.items() if (name, sha256) not in recorded)
    if all(review["closed"] for review in reviews) and not unrecorded:
        return _phase(1, CLOSED, f"{head}; the inclusion list and the citations of each review are approved at gate 6 "
                                 "and the records are what was approved", ids)
    said, owner = [], False
    for review in reviews:
        for part in literature_gate.PARTS:
            sentence, his = _gate_line(
                f"{literature_gate.NOUN[part]} of {review['review']}", literature_gate.GATE, review[part], part,
                partial(literature_gate.problems, db, project_id, review["protocol_id"], part), lambda lines: False)
            said.append(sentence)
            owner = owner or his
    with_papers = {review["review"] for review in reviews}
    for name in unrecorded:
        if name not in with_papers:
            said.append(f"{name}: signed, and no version of it is recorded with its papers yet (nothing of it can "
                        "be asked at gate 6)")
        else:
            said.append(f"{name}: the version signed last is not recorded yet (`literature sign` or a search of it "
                        "records it); gate 6 is read on the version before")
    return _phase(1, OPEN, f"{head}; " + "; ".join(said), ids, mover=OWNER if owner else None)


def _gate_line(noun: str, gate: int, found: dict, part: str, missing: Callable[[], list[str]],
               his_when_not_ready: Callable[[list[str]], bool]) -> tuple[str, bool]:
    """One sentence on the newest request of one part at a gate, and whether the next move on it is the owner's.

    ``found`` holds the request's ``state``, ``current`` and ``approval``; ``part`` is the value of
    `literature submit --part` that asks for it. ``missing`` is called only when no request is approved
    or waiting (it reads the records again); ``his_when_not_ready`` says, from what is missing, whether
    the owner can supply it himself.
    """
    if found["state"] == "approved":
        if found["current"]:
            return f"{noun}: approved ({found['approval']})", False
        return f"{noun}: approved at gate {gate}, and the records changed since: ask again", True
    if found["state"] == "waiting":
        if found["current"]:
            return f"{noun}: waits for the owner at gate {gate} ({found['approval']})", True
        return f"{noun}: the request ({found['approval']}) is no longer for what the records hold: ask again", True
    earlier = {"rejected": f"the owner rejected the request ({found['approval']}); ",
               "cancelled": f"the request ({found['approval']}) was cancelled; "}.get(found["state"], "")
    lines = missing()
    if lines:
        listed = f"{len(lines)} thing(s) missing: `literature submit --part {part}` lists them"
        return f"{noun}: {earlier}not ready to be asked for ({listed})", his_when_not_ready(lines)
    return f"{noun}: {earlier}can be asked for (`literature submit --part {part}`)", True


# ------------------------------------------------------------------ phases 3 to 7
def flow_line(found: flow.Position) -> dict[int, Phase] | None:
    """The phases 3, 4, 5 and 7 of an agents' experiment, from the position of its flow; None when it has none.

    The phases before the stage the flow stands at are closed, that stage is open and names the flow's
    mover, the later ones are not reached; a flow that is done closes the four.
    """
    if found.phase == flow.STUDY or (found.phase == "plan" and not found.ids):
        return None
    at = None if found.phase == "done" else _STAGE[found.phase]
    line = {}
    for number, keys in _FLOW:
        ids = [found.ids[key] for key in keys if key in found.ids]
        if at is None or number < at:
            said = found.what if at is None and number == 7 else "closed by its request"
            line[number] = _phase(number, CLOSED, f"agents' experiment: {said}", ids)
        elif number == at:
            blocked = f" Blocked: {found.blocked}." if found.blocked else ""
            line[number] = _phase(number, OPEN, f"agents' experiment: {found.what}{blocked}", ids, mover=found.next)
        else:
            line[number] = _phase(number, NOT_STARTED, "agents' experiment: not reached")
    return line


def studies(db: Database, project_id: str) -> dict[str, dict]:
    """The studies the project has records of, by name: the decisions that signed each and the newest
    version of its protocol the database holds (a study's protocol is recorded when it first runs)."""
    found: dict[str, dict] = {}
    for row in db.query("SELECT id, subject_id, subject_sha256 FROM decision WHERE project_id = ? "
                        "AND subject_type = 'protocol' AND rationale = ? AND verdict = 'approved' "
                        "ORDER BY created_at, id", (project_id, RATIONALE["study_protocol"])):
        study = found.setdefault(row["subject_id"], {"signed": [], "signed_sha256": set(), "protocol": None})
        study["signed"].append(row["id"])
        study["signed_sha256"].add(row["subject_sha256"])
    for row in db.query("SELECT id, name, sha256, signed, body_json FROM protocol WHERE project_id = ? "
                        "ORDER BY created_at, id", (project_id,)):
        try:
            body = json.loads(row["body_json"] or "{}")
        except ValueError:
            continue
        if isinstance(body, dict) and "hypotheses" in body:
            found.setdefault(row["name"], {"signed": [], "signed_sha256": set(), "protocol": None})["protocol"] = {
                **row, "body": body}
    return found


def study_line(db: Database, project_id: str, name: str, study: dict) -> dict[int, Phase]:
    """The phases 3, 4, 5 and 7 of one study (an entry of `studies`): its signature, the code no gate
    looks at, the state of its final runs (`grid.state`) and the request on its conclusions at gate 4."""
    recorded = study["protocol"]
    if study["signed"] and recorded is not None and recorded["sha256"] not in study["signed_sha256"]:
        # Signed once, then changed and run: the version the runs are read from is not the one signed.
        design_phase = _phase(3, OPEN, f"study {name}: the version of its protocol that ran is not the one signed",
                              [recorded["id"], *study["signed"]], mover=OWNER)
    elif study["signed"]:
        design_phase = _phase(3, CLOSED, f"study {name}: its protocol is signed", study["signed"])
    else:
        # Not signed: the study is known only from its recorded protocol (`studies`), so `recorded` is set.
        design_phase = _phase(3, OPEN, f"study {name}: its protocol was run and is not signed", [recorded["id"]],
                              mover=OWNER)
    code = _phase(4, OPEN, f"study {name}: no gate looks at the code of a study; {_NO_CLOSING}", closes=False)
    if recorded is None:
        return {3: design_phase, 4: code,
                5: _phase(5, NOT_STARTED, f"study {name}: no run is recorded", mover=OWNER),
                7: _phase(7, NOT_STARTED, f"study {name}: no conclusions")}
    ids = [recorded["id"]]
    if design.problems(recorded["body"]):
        execution = _phase(5, OPEN, f"study {name}: the protocol recorded has problems, so its runs have no state",
                           ids, mover=OWNER)
    else:
        final = [run for run in grid.state(db, recorded["body"]).runs if run.kind == "final"]
        reported = sum(1 for run in final if run.status in grid.REPORTED)
        attempted = sum(1 for run in final if run.attempts)
        said = f"study {name}: {reported} of {len(final)} final runs completed or reported"
        if final and reported == len(final):
            execution = _phase(5, CLOSED, said, ids)
        elif attempted:
            execution = _phase(5, OPEN, said, ids, mover=OWNER)
        else:
            execution = _phase(5, NOT_STARTED, said, ids, mover=OWNER)
    experiment = db.one("SELECT id FROM experiment WHERE project_id = ? AND name = ? AND protocol_id = ?",
                        (project_id, hypotheses.EXPERIMENT, recorded["id"]))
    asked = experiment and approvals.latest_conclusions(db, project_id, experiment["id"])
    claims = experiment and db.one("SELECT COUNT(*) AS n FROM claim WHERE project_id = ? AND experiment_id = ? "
                                   "AND stale = 0", (project_id, experiment["id"]))["n"]
    if not asked and claims:
        conclusions = _phase(7, OPEN, f"study {name}: {claims} claim(s) written and not sent to gate 4 "
                                      "(`study submit`)", mover=OWNER)
    elif not asked:
        conclusions = _phase(7, NOT_STARTED, f"study {name}: no conclusions were written (`study conclude`)",
                             mover=OWNER if execution.state == CLOSED else None)
    elif asked["state"] in _CONCLUSIONS_CLOSED:
        conclusions = _phase(7, CLOSED, f"study {name}: its conclusions were {asked['state']} at gate 4", [asked["id"]])
    elif asked["state"] != "waiting" and not claims:
        # A stale claim cancels the request; with no claim standing there is nothing to send again.
        conclusions = _phase(7, OPEN, f"study {name}: the request on its conclusions was {asked['state']} and no "
                                      "claim stands (`study conclude`)", [asked["id"]], mover=OWNER)
    else:
        conclusions = _phase(7, OPEN, f"study {name}: the request on its conclusions is {asked['state']}",
                             [asked["id"]], mover=OWNER)
    return {3: design_phase, 4: code, 5: execution, 7: conclusions}


def _together(number: int, lines: list[dict[int, Phase]]) -> Phase:
    """One phase over every experiment of the article: closed when it is closed for each of them."""
    if not lines:
        what = {3: "no study protocol of this article is signed and no plan was proposed"}.get(
            number, "no experiment of this article is recorded")
        return _phase(number, NOT_STARTED, what, mover=OWNER if number == 3 else None)
    parts = [line[number] for line in lines]
    states = {part.state for part in parts}
    state = CLOSED if states == {CLOSED} else NOT_STARTED if states == {NOT_STARTED} else OPEN
    movers = [part.next for part in parts if part.next and part.state != CLOSED]
    return _phase(number, state, "; ".join(part.what for part in parts),
                  [found for part in parts for found in part.ids],
                  closes=all(part.closes for part in parts), mover=movers[0] if movers else None)


# What `review_conclusions.problems` says when the missing thing is a command of the owner that calls no model.
_HIS_COMMANDS = ("run `literature conclude`", "run `literature report`", "run `literature report` again")


def _survey_conclusions(db: Database, project_id: str) -> Phase:
    """The conclusions of an article with no experiment: what its reviews say, graded by code from the
    owner's judgments and approved by him at gate 4 (`review_conclusions`)."""
    reviews = review_conclusions.state(db, project_id)
    if not reviews:
        return _phase(7, NOT_STARTED, "no signed version of a review of this article is recorded with its papers")
    ids = [review["approval"] for review in reviews if review["approval"]]
    if all(review["closed"] for review in reviews):
        return _phase(7, CLOSED, "the conclusions of each review are approved at gate 4 and the records are what "
                                 "was approved", ids)
    if not ids and not any(review["statements"] for review in reviews):
        return _phase(7, NOT_STARTED, "no statement of a synthesis is recorded for "
                                      + ", ".join(review["review"] for review in reviews))
    said, owner = [], False
    for review in reviews:
        sentence, his = _gate_line(
            f"the conclusions of {review['review']}", review_conclusions.GATE, review, review_conclusions.PART,
            partial(review_conclusions.problems, db, project_id, review["protocol_id"]),
            lambda lines: all(line.endswith(_HIS_COMMANDS) for line in lines))
        said.append(sentence)
        owner = owner or his
    return _phase(7, OPEN, "; ".join(said), ids, mover=OWNER if owner else None)


def _analysis(db: Database, project_id: str) -> Phase:
    count = db.one("SELECT COUNT(*) AS n FROM analysis WHERE project_id = ?", (project_id,))["n"]
    return _phase(6, OPEN if count else NOT_STARTED,
                  f"analyses recorded: {count}; the analysis has no gate by design: {_NO_CLOSING}", closes=False)


# ------------------------------------------------------------------ phases 8 to 12
def newest_builds(db: Database, project_id: str) -> list[dict]:
    """The newest build of each manuscript of the project, with the newest request on it, if any."""
    found = []
    for row in db.query("SELECT id FROM manuscript WHERE project_id = ? ORDER BY created_at, id", (project_id,)):
        build = db.one("SELECT id, stale FROM manuscript_build WHERE project_id = ? AND manuscript_id = ? "
                       "ORDER BY created_at DESC, id DESC LIMIT 1", (project_id, row["id"]))
        if build is None:
            continue
        asked = db.one("SELECT id, state FROM approval WHERE project_id = ? AND gate = 4 AND subject_type = "
                       "'manuscript_build' AND subject_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",
                       (project_id, build["id"]))
        found.append({"manuscript_id": row["id"], "id": build["id"], "stale": build["stale"],
                      "approval_id": asked and asked["id"], "state": asked and asked["state"]})
    return found


def texts(db: Database, project_id: str) -> list[dict]:
    """The manuscripts of the article, without the letters of its answers to reviewers (phase 11)."""
    letters = response.letters(db, project_id)
    return [row for row in db.query("SELECT id, name FROM manuscript WHERE project_id = ? ORDER BY created_at, id",
                                    (project_id,)) if row["id"] not in letters]


def _manuscript(db: Database, project_id: str) -> Phase:
    rows = texts(db, project_id)
    if not rows:
        return _phase(8, NOT_STARTED, "no manuscript of this article is open", mover=OWNER)
    builds = {build["manuscript_id"]: build for build in newest_builds(db, project_id)}
    said, ids, closed = [], [], []
    for row in rows:
        build = builds.get(row["id"])
        if build is None:
            said.append(f"manuscript '{row['name']}': no build yet")
            ids.append(row["id"])
            closed.append(False)
            continue
        ids += [found for found in (build["id"], build["approval_id"]) if found]
        approved = build["state"] == "approved"
        if approved and not build["stale"]:
            said.append(f"manuscript '{row['name']}': its newest build was approved at gate 4")
        elif approved:
            # Invalidation cancels the approval of a build that goes stale; this reads the rows as they are.
            said.append(f"manuscript '{row['name']}': the build approved at gate 4 is stale")
        else:
            said.append(f"manuscript '{row['name']}': its newest build is "
                        f"{'at gate 4, ' + build['state'] if build['state'] else 'not sent to gate 4'}")
        closed.append(approved and not build["stale"])
    return _phase(8, CLOSED if all(closed) else OPEN, "; ".join(said), ids, mover=None if all(closed) else OWNER)


def _internal_review(db: Database, project_id: str) -> Phase:
    rows = texts(db, project_id)
    found = [(row["name"], manuscript_review.state(db, project_id, row["id"])) for row in rows]
    if not any(state["build"] for _, state in found):
        return _phase(9, NOT_STARTED, "no build of a manuscript of this article exists to be read")
    said = "; ".join(f"manuscript '{name}': {manuscript_review.sentence(state)}" for name, state in found)
    ids = [state["build"] for _, state in found if state["build"]]
    if all(state["closed"] for _, state in found):
        return _phase(9, CLOSED, said, ids)
    return _phase(9, OPEN if any(state["rounds"] for _, state in found) else NOT_STARTED, said, ids, mover=OWNER)


def _submission(db: Database, project_id: str) -> Phase:
    found = submission.state(db, project_id)
    said = submission.sentence(found)
    if found["closed"]:
        last = found["holding"][-1]
        return _phase(10, CLOSED, said, [last["id"], last["bundle"]])
    if found["submissions"] or found["bundles"]:
        return _phase(10, OPEN, said, [row["bundle"] for row in found["bundles"] if not row["stale"]][-1:],
                      mover=OWNER)
    reviewed = any(manuscript_review.state(db, project_id, row["id"])["closed"] for row in texts(db, project_id))
    return _phase(10, NOT_STARTED, said, mover=OWNER if reviewed else None)


def _response(db: Database, project_id: str) -> Phase:
    found = response.state(db, project_id)
    said = response.sentence(found)
    if not found["rounds"]:
        return _phase(11, NOT_STARTED, said)                      # the venue's move, not one the records can name
    ids = [row for at in found["rounds"] for row in (*at["reviews"], at["resubmission"]) if row]
    if found["closed"]:
        return _phase(11, CLOSED, said, ids)
    return _phase(11, OPEN, said, ids, mover=OWNER)


def _archive(db: Database, project_id: str, home: Path) -> Phase:
    counts = {row["status"]: row["n"] for row in db.query(
        "SELECT status, COUNT(*) AS n FROM lesson WHERE project_id = ? GROUP BY status", (project_id,))}
    lessons = ", ".join(f"{counts[status]} {status}" for status in ("proposed", "approved", "rejected", "revoked")
                        if status in counts) or "none"
    made = release.newest(db, project_id)
    if made is None:
        bundle, ids = "no release bundle was made (`auditpapers article release`)", []
    else:
        missing = release.not_in(db, project_id, made, home)
        behind = ("; its manifest cannot be read (`auditpapers article verify-release`)" if missing is None else
                  "; an approved build is not in it: make a new one" if missing else "")
        bundle, ids = f"release bundle {made['id']} of {made['created_at'][:10]}{behind}", [made["id"]]
    if _project(db, project_id)["status"] == "archived":
        said = (f"the project is archived; {bundle}" if made else "the project is archived with no release bundle")
        return _phase(12, CLOSED, f"{said}; lessons of the article: {lessons}", ids)
    return _phase(12, OPEN if counts or made else NOT_STARTED,
                  f"lessons of the article: {lessons}; {bundle}; the project is not archived "
                  "(`auditpapers project status <name> archived` is yours)", ids, mover=OWNER)


# ------------------------------------------------------------------ the position
def _named(phases) -> str:
    return ", ".join(f"phase {phase.number} {phase.name} ({phase.state})" for phase in phases)


def position(db: Database, project_id: str, home: str | Path) -> Position | None:
    """Where the article stands and whose move it is; None when the project is not an article."""
    found = charter.in_force(db, project_id)
    if found is None:
        return None
    experiments = []
    agents = flow_line(flow.position(db, project_id, Path(home)))
    if agents:
        experiments.append((None, agents))
    experiments += [(name, study_line(db, project_id, name, study))
                    for name, study in sorted(studies(db, project_id).items())]
    lines = [line for _, line in experiments]
    every = {0: _charter_phase(found), 1: _literature(db, project_id), 2: _ideation(db, project_id),
             6: _analysis(db, project_id),
             8: _manuscript(db, project_id), 9: _internal_review(db, project_id), 10: _submission(db, project_id),
             11: _response(db, project_id), 12: _archive(db, project_id, Path(home))}
    every.update({number: _together(number, lines) for number in (3, 4, 5, 7)})
    every.update({number: _phase(number, NOT_BUILT, "no code of this system runs this phase; nothing records it",
                                 closes=False) for number in UNBUILT})
    track = found["phases"]
    survey = 3 not in track and not lines
    if survey:
        every[7] = _survey_conclusions(db, project_id)
    phases = tuple(every[number] for number in track)
    outside = tuple(every[number] for number in sorted(every) if number not in track
                    and every[number].state in (CLOSED, OPEN))
    not_closed = [phase for phase in phases if phase.state != CLOSED]
    # The next move is in the first phase that is not closed and where the records name someone to move.
    movable = [phase for phase in not_closed if phase.state in (OPEN, NOT_STARTED) and phase.next]
    at = movable[0] if movable else None
    waiting = tuple({"id": row["id"], "gate": row["gate"], "subject_type": row["subject_type"],
                     "subject_id": row["subject_id"]} for row in db.query(
        "SELECT id, gate, subject_type, subject_id FROM approval WHERE project_id = ? AND state = 'waiting' "
        "ORDER BY created_at, id", (project_id,)))
    name = _project(db, project_id)["name"]
    what = f"Article {name} ({found['article_type']}, charter {found['version']}): "
    if at is None:
        what += "no phase waits for a move the records can name."
    else:
        what += f"the next move is in phase {at.number} {at.name} ({at.state}), by {at.next}: {at.what}."
    before = [phase for phase in not_closed if at is None or phase.number < at.number]
    if before:
        what += f" Not closed{'' if at is None else ' before it'}: {_named(before)}."
    if waiting:
        what += f" {len(waiting)} request(s) wait for the owner: {', '.join(row['id'] for row in waiting)}."
    if outside:
        what += f" Records outside the track of a {found['article_type']} article: {_named(outside)}."
    return Position(
        project=name, project_id=project_id, article_type=found["article_type"],
        charter={key: found[key] for key in ("id", "version", "sha256", "signed_by", "signed_at")},
        phases=phases, outside=outside, first_open=not_closed[0].number if not_closed else None,
        at=at.number if at else None, next=at.next if at else None, waiting=waiting, what=what,
        experiments=tuple(experiments), survey=survey)
