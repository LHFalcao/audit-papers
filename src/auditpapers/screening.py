"""Screening by a model: one paper, one question, one proposal.

A screener is asked about one paper at a time, in a call with no tools. It is given the
criteria of the signed protocol and the registry's record of the paper (title, year, venue,
abstract), and nothing else: not what another screener proposed, not what the owner
decided, not where the paper came from. Two screeners of different model families read
the same papers apart from each other; where they disagree is where the owner looks first.

What code does with the answer:

- an exclusion that names no exclusion criterion of the protocol is recorded as ``unsure``;
- a record that carries instruction-like text gets ``unsure`` whatever the model said, with
  the reason, so a poisoned abstract cannot argue its own way in or out;
- the proposal is written as the screener's row (``source`` names the provider and the
  model). It binds nothing: ``literature.screening_status`` reports the owner's decision
  as the verdict and everything else as proposals.

No model screens on the full text: that verdict is the owner's (`literature decide --stage full_text`).
"""

from __future__ import annotations

from . import callguard, literature, roles
from .db import Database
from .provenance import Provenance
from .providers.base import QuotaExceeded, RunContext, StructuredProvider

ROLE = "agent:screener"
STAGE = "title_abstract"
_SOURCE = "screener:"


def _source(provider: str, model: str) -> str:
    """Who proposed: the provider, the model and the version of the screener's contract."""
    return f"{_SOURCE}{provider}/{model}@{roles.load('screener').sha256[:12]}"


def label(provider: StructuredProvider) -> str:
    """The source a proposal of this provider is written with, under the current contract."""
    return _source(provider.name, provider.model)


def family(source: str) -> str:
    """The screener without the contract version: ``screener:<provider>/<model>``."""
    return source.split("@", 1)[0]


def criteria_text(body: dict) -> str:
    """The protocol's question and criteria as the screener reads them."""
    lines = [f"Review question: {' '.join(body['question'].split())}",
             f"Kind of review: {body.get('review_kind') or 'not stated'}",
             f"Publication window: {body['window']['from_year']} to {body['window']['to_year']}",
             "", "Inclusion criteria (all must hold):"]
    lines += [f"  {item['id']}: {item['text']}" for item in body["inclusion_criteria"]]
    lines += ["", "Exclusion criteria (any one excludes):"]
    lines += [f"  {item['id']}: {item['text']}" for item in body["exclusion_criteria"]]
    return "\n".join(lines)


def paper_text(paper: dict) -> str:
    """The registry's record of a paper as the screener reads it. No identifier, no source.

    Each field is on one line: a line break inside a title or an abstract is read as a space, so
    that a record cannot write a line that looks like another field, to a model or on the screen.
    """
    def one_line(value) -> str:
        return " ".join(str(value).split())

    return "\n".join([
        f"Title: {one_line(paper['title'])}",
        f"Year: {paper['year'] or 'not recorded'}",
        f"Venue: {one_line(paper['venue'] or '') or 'not recorded'}",
        f"Abstract: {one_line(paper['abstract'] or '') or '(the record has no abstract)'}",
    ])


def propose(
    db: Database, project_id: str, protocol_id: str, paper_id: str, *,
    providers: list[StructuredProvider], run_ref: str,
) -> dict:
    """Ask a screener about one paper and record its proposal. Returns what was recorded."""
    _, body = literature._review_protocol(db, project_id, protocol_id)
    paper = literature._require(db, "paper", paper_id, project_id)
    contract = roles.load("screener")
    ctx = RunContext(db=db, run_id=run_ref, project_id=project_id, agent=ROLE)
    generation, hits = roles.run_structured(
        ctx, providers, contract, {"criteria": criteria_text(body), "paper": paper_text(paper)})
    answer = generation.data
    verdict, criterion, reason = answer["verdict"], answer.get("criterion"), answer["reason"].strip()
    changed = None
    allowed = {item["id"] for item in body["exclusion_criteria"]}
    if hits:
        changed = (f"recorded as unsure: the record carries instruction-like text "
                   f"({', '.join(sorted({hit['pattern'] for hit in hits}))}); the screener said {verdict}")
        verdict = "unsure"
    elif verdict == "exclude" and criterion not in allowed:
        changed = (f"recorded as unsure: the screener excluded on '{criterion}', which is not an "
                   f"exclusion criterion of the protocol")
        verdict = "unsure"
    if verdict != "exclude":
        criterion = None
    source = _source(generation.provider, generation.model)
    decision_id = literature.screen(
        db, project_id=project_id, protocol_id=protocol_id, paper_id=paper_id, stage=STAGE,
        verdict=verdict, criterion=criterion,
        rationale=(f"[{changed}] {reason}" if changed else reason)[:1000],
        prov=Provenance(ROLE, source, run_ref=run_ref))
    return {"decision_id": decision_id, "paper_id": paper_id, "verdict": verdict, "criterion": criterion,
            "screener": source, "changed": changed, "said": answer, "call_id": generation.call_id,
            "instruction_like": hits}


def next_for_owner(db: Database, project_id: str, protocol_id: str) -> dict | None:
    """The next paper with no verdict of the owner, as a screener sees it: no proposal shown.

    A paper he marked ``unsure`` has a verdict and is not shown again here; the inclusion
    list keeps it waiting for him (``literature.inclusion``).

    The owner's decisions are what the screeners are measured against, so they are made
    before the owner sees what a model proposed for the paper.
    """
    _, body = literature._review_protocol(db, project_id, protocol_id)
    listed = literature.screening_status(db, project_id=project_id, protocol_id=protocol_id, stage=STAGE)
    left = [row["paper_id"] for row in listed if not row["verdict"]]
    if not left:
        return None
    paper = literature._require(db, "paper", left[0], project_id)
    return {"paper_id": left[0], "left": len(left), "paper": paper_text(paper),
            "criteria": criteria_text(body)}


def owner_minutes(db: Database, project_id: str, protocol_id: str) -> dict:
    """The owner's timed screening decisions: how many, and the minutes they took."""
    row = db.one(
        "SELECT COUNT(*) AS decisions, COALESCE(SUM(review_seconds), 0) / 60.0 AS minutes "
        "FROM screening_decision WHERE project_id = ? AND protocol_id = ? AND stage = ? "
        "AND actor LIKE ? AND review_seconds IS NOT NULL", (project_id, protocol_id, STAGE, "human:%"))
    return {"decisions": row["decisions"], "minutes": row["minutes"]}


def waiting(db: Database, project_id: str, protocol_id: str, screener: str) -> list[str]:
    """Papers this screener has not given a proposal for, in a stable order.

    ``screener`` carries the contract's version, so a proposal made under an earlier wording
    of the contract does not count: after a change, every paper waits again.
    """
    done = {row["paper_id"] for row in db.query(
        "SELECT DISTINCT paper_id FROM screening_decision WHERE project_id = ? AND protocol_id = ? "
        "AND stage = ? AND actor = ? AND source = ?", (project_id, protocol_id, STAGE, ROLE, screener))}
    listed = literature.screening_status(db, project_id=project_id, protocol_id=protocol_id, stage=STAGE)
    return [row["paper_id"] for row in listed if row["paper_id"] not in done]


def screen_waiting(
    db: Database, project_id: str, protocol_id: str, *, providers: list[StructuredProvider],
    run_ref: str, limit: int | None = None, stop_at_failure: bool = False,
) -> list[dict]:
    """One proposal for each waiting paper. A paper whose call fails is reported and skipped.

    A usage limit ends the run at once: asking about the next paper would fail the same way.
    So does a call limit that holds the run or the day (``callguard``); the lock on one call
    that keeps failing holds that paper only.

    ``stop_at_failure``: the first call that gives no proposal ends the run, whatever the
    error. For a provider whose usage limit has words this code does not know: its limit
    would be read as one failed call, and every paper left would be asked and fail.
    """
    def stopped(paper_id: str, error: Exception) -> dict:
        return {"paper_id": paper_id, "verdict": None, "stopped": True,
                "error": f"the call gave no proposal, stopped here: {type(error).__name__}: {error}"[:300]}

    out = []
    for paper_id in waiting(db, project_id, protocol_id, label(providers[0]))[:limit]:
        try:
            out.append(propose(db, project_id, protocol_id, paper_id, providers=providers,
                               run_ref=run_ref))
        except QuotaExceeded as error:
            out.append({"paper_id": paper_id, "verdict": None, "stopped": True,
                        "error": f"usage limit reached, stopped here: {error}"[:300]})
            break
        except callguard.CallLimitReached as error:
            if not error.holds_the_run:
                if stop_at_failure:
                    out.append(stopped(paper_id, error))
                    break
                out.append({"paper_id": paper_id, "verdict": None,
                            "error": f"{type(error).__name__}: {error}"[:300]})
                continue
            out.append({"paper_id": paper_id, "verdict": None, "stopped": True,
                        "error": f"a call limit was reached, stopped here: {error}"[:300]})
            break
        except (literature.LiteratureError, RuntimeError, ValueError) as error:
            if stop_at_failure:
                out.append(stopped(paper_id, error))
                break
            out.append({"paper_id": paper_id, "verdict": None, "error": f"{type(error).__name__}: {error}"[:300]})
    return out


def proposals(db: Database, project_id: str, protocol_id: str) -> dict[str, dict[str, dict]]:
    """``{paper: {screener: {"verdict", "criterion", "rationale", "current"}}}``: the latest of each.

    A screener here is a provider and a model, whatever the version of the contract: a
    proposal under a newer version replaces the earlier one of the same screener.
    ``current`` says whether the proposal was made under the contract as it is now; one
    made under an earlier wording answers a different question and is not compared.
    """
    now = "@" + roles.load("screener").sha256[:12]
    out: dict[str, dict[str, dict]] = {}
    for row in db.query(
        "SELECT paper_id, source, verdict, criterion, rationale FROM screening_decision "
        "WHERE project_id = ? AND protocol_id = ? AND stage = ? AND actor = ? ORDER BY id",
        (project_id, protocol_id, STAGE, ROLE)):
        out.setdefault(row["paper_id"], {})[family(row["source"])] = {
            "verdict": row["verdict"], "criterion": row["criterion"], "rationale": row["rationale"],
            "current": row["source"].endswith(now)}
    return out


def agreement(db: Database, project_id: str, protocol_id: str) -> dict:
    """Where the screeners stand against each other and against the owner.

    ``disagree`` lists the papers on which two screeners gave different verdicts. For each
    screener, ``against_owner`` counts its proposals on papers the owner decided (a paper with any verdict of his, ``unsure``
    included: a screener may say ``unsure`` too; ``review_report`` counts only include and
    exclude as decided): the same
    verdict, a different one, and the two that matter most apart: a paper the owner
    included that the screener would have excluded (``missed``), and the reverse.
    Only proposals made under the current wording of the contract are counted;
    ``earlier_wording`` says how many of each screener were left out for that.
    """
    everything = proposals(db, project_id, protocol_id)
    found = {paper: {name: answer for name, answer in by.items() if answer["current"]}
             for paper, by in everything.items()}
    found = {paper: by for paper, by in found.items() if by}
    earlier: dict[str, int] = {}
    for by in everything.values():
        for name, answer in by.items():
            if not answer["current"]:
                earlier[name] = earlier.get(name, 0) + 1
    owner = {row["paper_id"]: row["verdict"] for row in literature.screening_status(
        db, project_id=project_id, protocol_id=protocol_id, stage=STAGE) if row["verdict"]}
    disagree = sorted(paper for paper, by in found.items()
                      if len({answer["verdict"] for answer in by.values()}) > 1)
    against: dict[str, dict] = {}
    for paper, by in found.items():
        for screener, answer in by.items():
            counts = against.setdefault(screener, {"proposed": 0, "decided": 0, "same": 0,
                                                   "different": 0, "missed": 0, "let_in": 0})
            counts["proposed"] += 1
            if paper not in owner:
                continue
            counts["decided"] += 1
            counts["same" if answer["verdict"] == owner[paper] else "different"] += 1
            counts["missed"] += owner[paper] == "include" and answer["verdict"] == "exclude"
            counts["let_in"] += owner[paper] == "exclude" and answer["verdict"] == "include"
    both = sum(1 for by in found.values() if len(by) > 1)
    return {"papers": len(found), "read_by_two": both, "disagree": disagree, "against_owner": against,
            "earlier_wording": earlier}

