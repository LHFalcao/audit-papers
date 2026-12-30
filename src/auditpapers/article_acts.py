"""The one next act of an article, read from the records. Advice: nothing is run and nothing is written.

    next_act(db, project_id, home, given=Given()) -> Found | None

`article.position` says where an article stands and whose move the records name. This says what
that move is: one act, the phase it is in, its kind, one sentence, and the command a person would
type. It reads what the phase modules already read and decides nothing of its own.

**The rule.** Take the phases of the article's track in order (the charter, phase 0, is not
walked). In the first phase that is not closed and has an act whose condition holds, take the
first such act. A phase that is not closed and has no act is passed over and listed, with the
sentence the position gives for it: a phase no record can close (the analysis; the code of a
study), a phase that waits for someone outside (a venue's review) or for an execution that is
running, a phase whose missing thing belongs to an earlier phase.

**The kinds.** They say who or what would do the act; none is done here.

  owner   a command of the owner: a signature, a decision, a text, a record of what he did
  gate    a request waits for him: the command shows it; `inbox approve` or `inbox reject` decides
  model   a command that asks a model. It is typed by the owner: nothing here starts a call
  code    a command that asks no model and decides nothing (grades, a report, a bundle)
  cell    the next step of an agents' experiment: `flow run`, which may ask a model

**Two things kept as they are.** The owner's decisions in a review are blind to what a model said
(P-58): while a paper or a citation waits for him, the commands advised are `literature triage`
and `literature next --citations`, and no command that prints a model's opinion is listed as
worth a look. And the position is not changed: where it names another phase or another mover
than the act (it calls `study conclude`, `study submit` and `article bundle` the owner's, because
he types them), `Found` carries both and the command line prints both.

**What the order of acts adds to the records.** Three choices are made here and nowhere else, each
an order among acts that no gate asks for: a model screens before the owner is asked to decide,
only while no screener has read any paper of the review; a second reading of the citations is
asked for before the owner judges, only while no second reader has read any; the readings of the
internal review are asked for before the owner answers the comments. He may do them in another
order: nothing refuses it.

**Acts chosen by a sentence.** Some acts are told apart by words of a sentence another module
writes for the owner. Each such phrase has one name, in the module that writes it, and is matched
here by that name: `literature.NO_OWNER_DECISION`, `literature_gate.UNJUDGED`,
`review_conclusions.HIS_COMMANDS`, `article.CLAIMS_NOT_SENT`, and `response.NO_ITEM`,
`WAITS_FOR_DECISION`, `NO_NEWER_BUILD` and `NO_RESUBMISSION`.

The folders of a review and of the studies are known to the caller only: `Given` carries them, and
a command is printed with a placeholder where one was not given.

STATUS: tested on scratch databases, on the records the tests of `article.position` make. Never
run on a real article. The command each act prints is checked against the command line's own
commands and options by a test; no test types the command and reads what it does.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from . import (
    article,
    design,
    extractor,
    flow,
    ideas,
    literature,
    literature_gate,
    manuscript,
    manuscript_build,
    manuscript_review,
    protocol,
    release,
    response,
    review_conclusions,
    screening,
    submission,
    synthesis,
)
from .db import Database
from .ids import written_before
from .signing import RATIONALE

KIND_OWNER, KIND_GATE, KIND_MODEL, KIND_CODE, KIND_CELL = "owner", "gate", "model", "code", "cell"
KINDS = (KIND_OWNER, KIND_GATE, KIND_MODEL, KIND_CODE, KIND_CELL)
REVIEW_DIR, STUDY_DIR = "<review folder>", "<study folder>"
# The gate of each stage of an agents' experiment, by the phase the stage is.
_FLOW_GATE = {3: 1, 4: 2, 5: 3, 7: 4}


@dataclass(frozen=True)
class Given:
    """What only the caller knows: where the files of the review and of each study are."""

    review: str | None = None
    studies: tuple[str, ...] = ()


@dataclass(frozen=True)
class Act:
    phase: int
    name: str                      # a short key, stable: tests and a later runner read it
    kind: str                      # one of KINDS
    what: str                      # one sentence
    command: str                   # what a person would type
    ids: tuple[str, ...] = ()
    look: tuple[str, ...] = ()     # read-only commands worth a look before it

    def to_dict(self) -> dict:
        return {"phase": self.phase, "name": self.name, "kind": self.kind, "what": self.what,
                "command": self.command, "ids": list(self.ids), "look": list(self.look)}


@dataclass(frozen=True)
class Found:
    project: str
    article_type: str
    act: Act | None                # None: no phase of the track has an act the records can name
    passed: tuple[dict, ...]       # the phases not closed before the act, with no act: number, name, state, what
    position_at: int | None        # the phase `article.position` puts the next move in
    position_next: str | None      # and whose move it says it is
    what: str                      # one sentence

    def to_dict(self) -> dict:
        return {"project": self.project, "article_type": self.article_type,
                "act": self.act.to_dict() if self.act else None, "passed": list(self.passed),
                "position": {"at": self.position_at, "next": self.position_next}, "what": self.what}


def _ap(*words: str) -> str:
    return " ".join(("auditpapers", *words))


def _show(approval_id: str) -> str:
    return _ap("inbox", "show", approval_id)


def _gate(phase: int, name: str, what: str, approval_id: str) -> Act:
    return Act(phase, name, KIND_GATE, f"{what} waits for you ({approval_id}): `auditpapers inbox approve` or "
                                  "`inbox reject` decides it", _show(approval_id), (approval_id,))


# ------------------------------------------------------------------ phase 1
def _review_dir(given: Given, name: str | None) -> str:
    """The folder given, unless the id its protocol file states is another review's than `name`: then a
    placeholder that names the review. A folder that cannot be read is printed as given."""
    if not given.review:
        return REVIEW_DIR
    if name is None:
        return given.review
    try:
        stated = protocol.load(Path(given.review), "review_protocol").body.get("id")
    except Exception:  # noqa: BLE001 - a folder that cannot be read is not known to be another review's
        return given.review
    return given.review if stated == name else f"<folder of the review {name}>"


def _lit(given: Given, *words: str, review: str | None = None) -> str:
    """A command of `literature` with its `--dir`: the folder given, checked against the review the act names."""
    return _ap("literature", *words, "--dir", _review_dir(given, review))


def _with_text(db: Database, project_id: str, papers: list[str]) -> list[str]:
    return [paper for paper in papers if db.one(
        "SELECT 1 AS found FROM document WHERE project_id = ? AND paper_id = ?", (project_id, paper))]


def _inclusion_act(db: Database, project_id: str, review: dict, given: Given) -> Act:
    name, protocol_id = review["review"], review["protocol_id"]
    # The review is the newest signed version of its name (`literature_gate.state`): nothing of its
    # version is among what is missing, only papers that wait and an empty list.
    missing = literature_gate.problems(db, project_id, protocol_id, "inclusion")
    if not missing:
        return Act(1, "literature.submit-inclusion", KIND_OWNER,
                   f"the inclusion list of {name} can be sent to gate 6",
                   _lit(given, "submit", "--part", "inclusion", review=name))
    listed = literature.inclusion(db, project_id=project_id, protocol_id=protocol_id)
    if listed["waiting"]:
        proposed = db.one("SELECT COUNT(*) AS n FROM screening_decision WHERE project_id = ? AND protocol_id = ? "
                          "AND actor = ?", (project_id, protocol_id, screening.ROLE))["n"]
        count = len(listed["waiting"])
        first = [item for item in listed["waiting"] if item["stage"] == screening.STAGE
                 and item["why"].endswith(f"{literature.NO_OWNER_DECISION}{screening.STAGE}")]
        if first and not proposed:
            return Act(1, "literature.screen", KIND_MODEL,
                       f"{len(first)} paper(s) of {name} wait for your first decision and no screener has read any: a model "
                       "may screen them first (your decisions stay blind to what it says)",
                       _lit(given, "screen", "--provider", "claude", review=name))
        # P-58: his decision is made before he sees a proposal; `triage` and `next` show none.
        return Act(1, "literature.triage", KIND_OWNER, f"{count} paper(s) of {name} wait for your decision: "
                                                  f"{listed['waiting'][0]['why']}", _lit(given, "triage", review=name))
    if listed["not_retrieved"] and not listed["included"]:
        return Act(1, "literature.texts", KIND_OWNER,
                   f"{len(listed['not_retrieved'])} paper(s) of {name} reached the full text and no text is stored: "
                   "fetch, read or add one (`literature fetch-pdf`, `read`, `add-pdf`)",
                   _lit(given, "fetch-pdf", review=name),
                   look=(_lit(given, "status", review=name),))
    return Act(1, "literature.inclusion-missing", KIND_OWNER, f"the inclusion list of {name} cannot be sent: {missing[0]}",
               _lit(given, "status", review=name))


def _citations_act(db: Database, project_id: str, review: dict, given: Given) -> Act:
    name, protocol_id = review["review"], review["protocol_id"]
    if not literature_gate.citations(db, project_id, protocol_id):
        included = literature.inclusion(db, project_id=project_id, protocol_id=protocol_id)["included"]
        stored = _with_text(db, project_id, included)
        if not stored:
            return Act(1, "literature.texts", KIND_OWNER,
                       f"no included paper of {name} has a text stored: fetch, read or add one "
                       "(`literature fetch-pdf`, `read`, `add-pdf`)", _lit(given, "fetch-pdf", review=name))
        answered = {row["paper_id"] for row in db.query(
            "SELECT DISTINCT paper_id FROM extraction WHERE project_id = ? AND protocol_id = ? AND actor = ?",
            (project_id, protocol_id, extractor.ROLE))}
        left = [paper for paper in stored if paper not in answered]
        if left:
            return Act(1, "literature.extract", KIND_MODEL,
                       f"{len(left)} included paper(s) of {name} have a text and no extraction",
                       _lit(given, "extract", "--provider", "claude", review=name))
        return Act(1, "literature.synthesize", KIND_MODEL, f"no statement of a synthesis is recorded for {name}",
                   _lit(given, "synthesize", "--provider", "claude", review=name))
    missing = literature_gate.problems(db, project_id, protocol_id, "citations")
    unjudged = [line for line in missing if line.endswith(literature_gate.UNJUDGED)]
    if unjudged and not synthesis.reader_agreement(db, project_id, protocol_id):
        return Act(1, "literature.challenge", KIND_MODEL,
                   f"{len(unjudged)} citation(s) of {name} wait for your judgment and no second reader has read any: "
                   "a model of another family may read them first (your judgment stays blind to it)",
                   _lit(given, "challenge", "--provider", "codex", review=name))
    if unjudged:
        # P-58: `literature claims` prints the second reader's verdict; it is not advised while he judges.
        return Act(1, "literature.judge", KIND_OWNER, f"{len(unjudged)} citation(s) of {name} wait for your judgment "
                                                 "(`literature judge` records each)",
                   _lit(given, "next", "--citations", review=name))
    if missing:
        return Act(1, "literature.citations-missing", KIND_OWNER, f"the citations of {name} cannot be sent: {missing[0]}",
                   _lit(given, "claims", review=name))
    return Act(1, "literature.submit-citations", KIND_OWNER, f"the citations of {name} can be sent to gate 6",
               _lit(given, "submit", "--part", "citations", review=name))


def _literature(db: Database, project_id: str, given: Given) -> Act | None:
    for review in literature_gate.state(db, project_id):
        for part, act in (("inclusion", _inclusion_act), ("citations", _citations_act)):
            found = review[part]
            if found["state"] == "approved" and found["current"]:
                continue
            if found["state"] == "waiting" and found["current"]:
                return _gate(1, f"literature.gate-{part}", f"{literature_gate.NOUN[part]} of {review['review']}",
                             found["approval"])
            return act(db, project_id, review, given)
    # No review waits. What keeps the phase open is a signature: none, or one on a version with no papers.
    signed = db.one("SELECT COUNT(*) AS n FROM decision WHERE project_id = ? AND subject_type = 'protocol' "
                    "AND rationale = ? AND verdict = 'approved'", (project_id, RATIONALE["review_protocol"]))["n"]
    if not signed:
        return Act(1, "literature.sign", KIND_OWNER, "no review protocol of this article is signed", _lit(given, "sign"),
                   look=(_lit(given, "show"),))
    return Act(1, "literature.search", KIND_OWNER,
               "a review protocol is signed and that version is not recorded with its papers: a search records it "
               "(it goes to the network)", _lit(given, "search"), look=(_lit(given, "status"),))


# ------------------------------------------------------------------ phase 2
def _ideation(db: Database, project_id: str, project: str) -> Act | None:
    found = ideas.state(db, project_id)
    if found["waiting"]:
        return _gate(2, "ideation.gate", "an idea of the article", found["waiting"][0])
    listed = _ap("article", "ideas", "--project", project)
    fresh = [item["id"] for item in ideas.ideas(db, project_id) if item["state"] == ideas.NOT_ASKED]
    if fresh:
        return Act(2, "ideation.select", KIND_OWNER,
                   f"{len(fresh)} idea(s) are recorded and none was sent to gate 1: choose one, or reject them",
                   _ap("article", "select-idea", fresh[0]), tuple(fresh), (listed,))
    return Act(2, "ideation.idea", KIND_OWNER,
               ("no idea of the article is recorded" if not found["count"] else "every idea recorded was rejected")
               + ": write yours (`auditpapers article ideate` asks an agent for proposals instead)",
               _ap("article", "idea", "--project", project, "--text", "<the contribution>", "--refuted-if",
                   "<what would refute it>", "--rests-on", "<record>:<why>"), look=(listed,) if found["count"] else ())


# ------------------------------------------------------------------ phases 3 to 7
def _study_dir(given: Given, name: str) -> str:
    """The folder given for this study, by the id its protocol file states; a placeholder with none."""
    for folder in given.studies:
        try:
            if protocol.load(Path(folder), design.CONTRACT).body.get("id") == name:
                return folder
        except (OSError, ValueError, yaml.YAMLError):  # a folder that cannot be read is not this study's
            continue
    return f"<folder of the study {name}>"


def _flow_act(db: Database, project_id: str, project: str, number: int, phase: article.Phase) -> Act | None:
    if not phase.next:                              # only the stage the flow stands at names a mover
        return None
    if phase.next == flow.RUN:                      # an execution runs: no worker of `flow run` acts until it ends
        return None
    if phase.next == flow.OWNER:
        # The request is the flow's own: another request of the same gate may wait in the project
        # (an outline at gate 1, a study's conclusions or a build at gate 4).
        waiting = [row for row in db.query(
            "SELECT id FROM approval WHERE project_id = ? AND gate = ? AND state = 'waiting' "
            "ORDER BY created_at, id", (project_id, _FLOW_GATE[number])) if row["id"] in phase.ids]
        if waiting:
            # The flow's sentence comes first: it says what blocks the flow, when something does.
            return _gate(number, "flow.gate", f"{phase.what} The request at gate {_FLOW_GATE[number]}",
                         waiting[0]["id"])
        return Act(number, "flow.owner", KIND_OWNER, phase.what, _ap("flow", "status", "--project", project))
    return Act(number, "flow.step", KIND_CELL, f"{phase.what} (the next step is {phase.next}'s; `flow run` may ask a model)",
               _ap("flow", "run", "--project", project, "--protocol-dir", "<protocol folder>", "--workspace",
                   "<working copy>", "--request", "<what the experiment is asked to do>"),
               phase.ids, (_ap("flow", "status", "--project", project),))


def _study_act(db: Database, number: int, name: str, phase: article.Phase, folder: str) -> Act | None:
    if phase.state == article.CLOSED:
        return None
    if number == 3:
        return Act(3, "study.sign", KIND_OWNER, phase.what, _ap("study", "sign", folder), phase.ids,
                   (_ap("study", "check", folder),))
    if number == 5 and phase.next:
        return Act(5, "study.run", KIND_OWNER, f"{phase.what} (the runs are yours to start: they take machine time)",
                   _ap("study", "run", folder), phase.ids, (_ap("study", "status", folder),))
    if number != 7 or not phase.next:
        return None
    # The request on the conclusions, with the claims of its experiment that still stand: `study submit`
    # sends only those, and refuses when there is none.
    asked = phase.ids and db.one(
        "SELECT a.state, (SELECT COUNT(*) FROM claim c WHERE c.project_id = a.project_id AND c.experiment_id = "
        "a.subject_id AND c.stale = 0) AS standing FROM approval a WHERE a.id = ?", (phase.ids[0],))
    if asked and asked["state"] == "waiting":
        return _gate(7, "study.gate", f"the conclusions of the study {name}", phase.ids[0])
    # Written and not sent, or the request was cancelled and a claim still stands.
    if (asked and asked["standing"]) or (not asked and article.CLAIMS_NOT_SENT in phase.what):
        return Act(7, "study.submit", KIND_CODE, phase.what, _ap("study", "submit", folder))
    return Act(7, "study.conclude", KIND_CODE, phase.what, _ap("study", "conclude", folder))


def _experiment(db: Database, project_id: str, project: str, position: article.Position, given: Given,
                number: int) -> Act | None:
    """The act of the first experiment that has one in this phase, read from the lines the position kept:
    the agents' experiment first, then each study by name."""
    for name, line in position.experiments:
        if name is None:
            act = _flow_act(db, project_id, project, number, line[number])
        else:
            act = _study_act(db, number, name, line[number], _study_dir(given, name))
        if act:
            return act
    if number == 3 and not position.experiments:
        folder = given.studies[0] if given.studies else STUDY_DIR
        return Act(3, "study.sign", KIND_OWNER,
                   "no study protocol of this article is signed and no plan was proposed: sign a study (`study draft` "
                   "asks an agent for a first version), or start an agents' experiment with `flow init`",
                   _ap("study", "sign", folder), look=(_ap("study", "check", folder),))
    return None


def _survey(db: Database, project_id: str, given: Given) -> Act | None:
    for review in review_conclusions.state(db, project_id):
        if review["closed"]:
            continue
        name = review["review"]
        if review["state"] == "waiting" and review["current"]:
            return _gate(7, "survey.gate", f"the conclusions of {name}", review["approval"])
        missing = review_conclusions.problems(db, project_id, review["protocol_id"])
        if not missing:
            return Act(7, "survey.submit", KIND_OWNER, f"the conclusions of {name} can be sent to gate 4",
                       _lit(given, "submit", "--part", review_conclusions.PART, review=name))
        for ending, key in review_conclusions.HIS_COMMANDS.items():
            said = [line for line in missing if line.endswith(ending)]
            if said:
                return Act(7, f"survey.{key}", KIND_CODE, f"{name}: {said[0]}", _lit(given, key, review=name))
    return None


# ------------------------------------------------------------------ phases 8 to 12
def _on(project: str, name: str) -> tuple[str, ...]:
    return ("--project", project, "--manuscript", name)


def _manuscript(db: Database, project_id: str, project: str) -> Act | None:
    rows = article.texts(db, project_id)
    if not rows:
        return Act(8, "manuscript.create", KIND_OWNER, "no manuscript of this article is open",
                   _ap("manuscript", "create", "--project", project, "<name>"))
    builds = {build["manuscript_id"]: build for build in article.newest_builds(db, project_id)}
    for row in rows:
        build, on = builds.get(row["id"]), _on(project, row["name"])
        if build and build["state"] == "approved" and not build["stale"]:
            continue
        if build and build["state"] == "waiting" and not build["stale"]:
            return _gate(8, "manuscript.gate-build", f"the newest build of the manuscript '{row['name']}'",
                         build["approval_id"])
        show = _ap("manuscript", "show", *on)
        current = manuscript.outline(db, project_id, row["id"])
        if current is None:
            asked = db.one(
                "SELECT a.id FROM approval a JOIN manuscript_outline o ON o.id = a.subject_id AND o.project_id = "
                "a.project_id WHERE a.project_id = ? AND a.subject_type = ? AND a.state = 'waiting' AND "
                "o.manuscript_id = ? ORDER BY a.created_at DESC, a.id DESC LIMIT 1",
                (project_id, manuscript.OUTLINE_SUBJECT, row["id"]))
            if asked:
                return _gate(8, "manuscript.gate-outline", f"the outline of the manuscript '{row['name']}'", asked["id"])
            return Act(8, "manuscript.outline", KIND_OWNER, f"the manuscript '{row['name']}' has no approved outline",
                       _ap("manuscript", "outline", *on, "<outline.yaml>"), (row["id"],))
        written = {item["section"] for item in manuscript.statements(db, project_id, row["id"])}
        empty = [section["key"] for section in current["sections"] if section["key"] not in written]
        if empty:
            return Act(8, "manuscript.state", KIND_OWNER,
                       f"the manuscript '{row['name']}' has no statement in: {', '.join(empty)} (`manuscript write` "
                       "asks an agent for a draft of a section from the records you name)",
                       _ap("manuscript", "state", *on, "--section", empty[0], "<the sentence>"), (row["id"],), (show,))
        if build is None:
            has = "no build"
        elif build["stale"]:
            has = "a newest build that is stale"
        else:
            has = "a newest build that is " + (build["state"] or "not at gate 4")
        return Act(8, "manuscript.build", KIND_OWNER,
                   f"the manuscript '{row['name']}' has {has}: build it (a build that passes its checks is sent to "
                   "gate 4)", _ap("manuscript", "build", *on), (row["id"],), (_ap("manuscript", "check", *on), show))
    return None


# The value of `manuscript review --provider` for the family each adapter reads as. Only these two
# are advised: whether the next act may send a manuscript build to the third family (antigravity)
# is the owner's practice (ADR-064), so a re-read owed by another family prints a placeholder.
_JUDGES = (("claude", "anthropic"), ("codex", "openai"))
_ANOTHER_JUDGE = "<a judge of another family>"


def _judge_of(family: str) -> str:
    """The `--provider` value of a judge of this family, or a placeholder naming the family."""
    return next((option for option, of in _JUDGES if of == family), f"<the judge of the family {family}>")


def _internal_review(db: Database, project_id: str, project: str) -> Act | None:
    for row in article.texts(db, project_id):
        found, on = manuscript_review.state(db, project_id, row["id"]), _on(project, row["name"])
        if found["build"] is None:
            continue
        build = manuscript_build.newest(db, project_id, row["id"])
        if build["stale"] or build["state"] != "approved":
            continue                                 # the build is phase 8's: nothing is read before it stands
        comments = _ap("manuscript", "comments", *on)
        lacking = [profile for profile in manuscript_review.REQUIRED if not found["readers"][profile]]
        if not lacking and len(found["readers"][manuscript_review.BOARD]) < manuscript_review.BOARD_FAMILIES:
            lacking = [manuscript_review.BOARD]
        if lacking:
            second = lacking[0] == manuscript_review.BOARD and bool(found["readers"][manuscript_review.BOARD])
            # A judge of the writer's family is refused, and so is a family that already read for this profile.
            barred = {*manuscript_review.writers(db, project_id, found["build"])["families"],
                      *found["readers"][lacking[0]]}
            judge = next((option for option, family in _JUDGES if family not in barred), None)
            return Act(9, "review.read", KIND_MODEL,
                       f"the build {found['build']} of '{row['name']}' lacks a reading by: {', '.join(lacking)}"
                       + (" (a second family for the board)" if second else "")
                       + "; a judge of the family that wrote the text is refused"
                       + ("" if judge else "; neither Claude Code nor Codex can read this build (the writer's "
                                           "family, or it already read)"),
                       _ap("manuscript", "review", *on, "--profile", lacking[0], "--provider", judge or _ANOTHER_JUDGE),
                       (found["build"],), (comments,))
        if found["open"]:
            return Act(9, "review.resolve", KIND_OWNER,
                       f"{len(found['open'])} comment(s) on '{row['name']}' wait for your answer",
                       _ap("manuscript", "resolve", "--project", project, found["open"][0], "--as",
                           "<fix|limitation|rejected>", "--reason", "<why>"), tuple(found["open"]),
                       (_ap("manuscript", "comments", *on, "--open"),))
        if found["rereads"]:
            again = found["rereads"][0]
            answer = next(item["resolution_id"] for item in manuscript_review.comments(db, project_id, row["id"])
                          if item["id"] == again["comment"])
            if not written_before(answer, build["id"]):
                return Act(9, "review.revise", KIND_OWNER,
                           f"your answer to {again['comment']} asks for a change in '{row['name']}': revise the text "
                           f"and build it; the {again['profile']} ({again['family']}) reads the new build",
                           _ap("manuscript", "build", *on), (again["comment"],), (comments,))
            return Act(9, "review.reread", KIND_MODEL,
                       f"the {again['profile']} ({again['family']}) is to read a build of '{row['name']}' made after "
                       f"your answer to {again['comment']}: the newest build is one",
                       _ap("manuscript", "review", *on, "--profile", again["profile"], "--provider",
                           _judge_of(again["family"])),
                       (again["comment"],), (comments,))
    return None


def _fresh_bundle(db: Database, project_id: str, build_id: str) -> dict | None:
    found = [row for row in submission.bundles(db, project_id) if row["build"] == build_id and not row["stale"]]
    return found[-1] if found else None


def _submission(db: Database, project_id: str, project: str, home: Path) -> Act | None:
    for row in article.texts(db, project_id):
        on = _on(project, row["name"])
        found = submission.checklist(db, project_id, row["id"], home)
        if found["build"] is None or {"build", "review"} & set(found["failed"]):
            continue                                 # the build and its internal review are phases 8 and 9
        checklist = _ap("article", "checklist", *on)
        bundle = _fresh_bundle(db, project_id, found["build"])
        if bundle and not found["failed"]:
            return Act(10, "submission.record", KIND_OWNER,
                       f"the bundle {bundle['bundle']} of '{row['name']}' is exported and no submission is recorded: "
                       "submit it by hand to the venue, then record it",
                       _ap("article", "submitted", "--project", project, "--bundle", bundle["bundle"], "--on",
                           "<YYYY-MM-DD>"), (bundle["bundle"],), (checklist,))
        if found["failed"]:
            item = next(item for item in found["items"] if item["key"] == found["failed"][0])
            return Act(10, "submission.checklist", KIND_OWNER,
                       f"the checklist of '{row['name']}' fails on {item['key']}: {item['what']}", checklist,
                       (found["build"],))
        return Act(10, "submission.bundle", KIND_CODE,
                   f"no item of the checklist of '{row['name']}' fails and the build {found['build']} has no bundle: "
                   "export it (some items are yours to judge: the checklist names them)",
                   _ap("article", "bundle", *on), (found["build"],), (checklist,))
    return None


def _response(db: Database, project_id: str, project: str) -> Act | None:
    names = {row["id"]: row["name"] for row in db.query("SELECT id, name FROM manuscript WHERE project_id = ?",
                                                        (project_id,))}
    shown = _ap("article", "response", "--project", project)
    for at in response.state(db, project_id)["rounds"]:
        missing = at["missing"]
        if not missing:
            continue
        # The sentences are those response.state writes in `missing`; the act is chosen by the
        # words of the first one that response names.
        first = missing[0]
        if first.startswith(response.NO_ITEM):
            answered = {item["review"] for item in response.items(db, project_id)}
            review = next((found for found in at["reviews"] if found not in answered), at["reviews"][0])
            return Act(11, "response.items", KIND_OWNER,
                       f"{first} (`article respond` sends the review to a provider: that is yours to judge)",
                       _ap("article", "response-item", "--project", project, "--review", review, "--quote",
                           "<the reviewer's words>", "--action", "<action>", "--proposal", "<what is done or answered>"),
                       tuple(at["reviews"]), (shown,))
        if response.WAITS_FOR_DECISION in first:
            return Act(11, "response.decide", KIND_OWNER, first,
                       _ap("article", "response-decide", "--project", project, at["waiting"][0],
                           "<verdict>", "--reason", "<why>"), tuple(at["waiting"]), (shown,))
        name = names.get(at["manuscript"], "<name>")
        if first.startswith(response.NO_NEWER_BUILD):
            return Act(11, "response.revise", KIND_OWNER, f"{first}: revise '{name}' and build it (it goes to gate 4 again)",
                       _ap("manuscript", "build", *_on(project, name)), (at["build"],), (shown,))
        if first.startswith(response.NO_RESUBMISSION):
            bundle = at["revised"] and _fresh_bundle(db, project_id, at["revised"])
            if not bundle:
                return Act(11, "response.bundle", KIND_CODE,
                           f"the revised build of '{name}' has no bundle: a resubmission names one",
                           _ap("article", "bundle", *_on(project, name)), (at["build"],),
                           (_ap("article", "checklist", *_on(project, name)), shown))
            return Act(11, "response.resubmit", KIND_OWNER,
                       f"everything of the answer is there: resubmit the bundle {bundle['bundle']} by hand, then record it",
                       _ap("article", "resubmitted", "--project", project, "--bundle", bundle["bundle"], "--on",
                           "<YYYY-MM-DD>"), (bundle["bundle"],), (_ap("article", "diff", "--project", project), shown))
        return Act(11, "response.letter", KIND_OWNER, first, shown, tuple(at["reviews"]))
    return None


def _archive(db: Database, project_id: str, project: str, home: Path) -> Act | None:
    proposed = [row["id"] for row in db.query(
        "SELECT id FROM lesson WHERE project_id = ? AND status = 'proposed' ORDER BY id", (project_id,))]
    if proposed:
        return Act(12, "archive.lessons", KIND_OWNER, f"{len(proposed)} lesson(s) of the article wait for your decision",
                   _ap("lessons", "decide", proposed[0], "<approved|rejected>", "--reason", "<why>"), tuple(proposed),
                   (_ap("lessons", "list", "--status", "proposed"),))
    made = release.newest(db, project_id)
    missing = release.not_in(db, project_id, made, home) if made is not None else []
    if made is not None and missing is None:
        return Act(12, "archive.unread", KIND_OWNER,
                   f"the manifest of the release bundle {made['id']} cannot be read, so nothing says what it "
                   "holds: verify it, or make a new one",
                   _ap("article", "verify-release", "--project", project), (made["id"],))
    behind = bool(missing)
    if made is None or behind:
        return Act(12, "archive.release", KIND_OWNER,
                   "no release bundle was made" if made is None else
                   f"an approved build is not in the release bundle {made['id']}: make a new one",
                   _ap("article", "release", "--project", project), (made["id"],) if made else ())
    return Act(12, "archive.archive", KIND_OWNER,
               f"the release bundle {made['id']} holds what is approved: archiving the project closes the article",
               _ap("project", "status", project, "archived"), (made["id"],),
               (_ap("article", "verify-release", "--project", project),))


# ------------------------------------------------------------------ the next act
def next_act(db: Database, project_id: str, home: str | Path, given: Given | None = None) -> Found | None:
    """The one next act of the article; None when the project is not an article. Writes nothing."""
    position = article.position(db, project_id, home)
    if position is None:
        return None
    given, home, project = given or Given(), Path(home), position.project
    act, passed = None, []
    for phase in position.phases:
        if phase.state == article.CLOSED:                # the charter (phase 0) is always closed
            continue
        number, act = phase.number, None                 # phase 6 has no act: it is passed over
        if number == 1:
            act = _literature(db, project_id, given)
        elif number == 2:
            act = _ideation(db, project_id, project)
        elif number == 7 and position.survey:
            act = _survey(db, project_id, given)
        elif number in (3, 4, 5, 7):
            act = _experiment(db, project_id, project, position, given, number)
        elif number == 8:
            act = _manuscript(db, project_id, project)
        elif number == 9:
            act = _internal_review(db, project_id, project)
        elif number == 10:
            act = _submission(db, project_id, project, home)
        elif number == 11:
            act = _response(db, project_id, project)
        elif number == 12:
            act = _archive(db, project_id, project, home)
        if act is not None:
            break
        passed.append({"number": number, "name": phase.name, "state": phase.state, "what": phase.what})
    what = f"Article {project} ({position.article_type}): "
    if act is None:
        what += "no phase of its track has an act the records can name."
    else:
        what += f"the next act is in phase {act.phase} ({act.kind}): {act.what}."
    return Found(project=project, article_type=position.article_type, act=act, passed=tuple(passed),
                 position_at=position.at, position_next=position.next, what=what)
