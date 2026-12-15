"""Study planner: the owner's request becomes the draft of a study protocol (ADR-059).

What the model is told is the role's contract (roles/study-planner.yaml), run by the one
runner of roles. This wrapper is the deterministic part around it: it checks the request,
tells the model what the code can run, puts the answer together with the owner's parts
(studydraft.assemble) and, when the result does not pass, asks once more with what was wrong.

Nothing is written here but the record of the calls: no file, no approval, no protocol. The
draft is returned to whoever called; signing a study is the owner's act.
"""

from __future__ import annotations

import json

from .. import hypotheses, roles, studydraft
from ..contracts import errors_for, schema
from ..providers.base import RunContext, StructuredProvider

ROLE = "agent:study-planner"
ROUNDS = 2   # the proposal, and one more when it does not pass


class StudyPlannerError(ValueError):
    """The request is not one a study can be drafted from."""


def can_run() -> str:
    """What the model may choose from, read from the code and the study contract."""
    protocol = schema(studydraft.PROTOCOL)["properties"]
    return json.dumps({
        "statistics": list(hypotheses.STATISTICS),
        "units_of_analysis": list(hypotheses.UNITS),
        "metrics_a_hypothesis_can_be_tested_on": sorted(hypotheses.LOSS),
        "corrections": protocol["analysis"]["properties"]["multiple_comparisons"]["properties"]["correction"]["enum"],
        "aggregates": protocol["analysis"]["properties"]["aggregate"]["enum"],
        "model_roles": protocol["models"]["items"]["properties"]["role"]["enum"],
        "on_failed_run": protocol["stopping_rule"]["properties"]["on_failed_run"]["enum"],
    }, indent=2, sort_keys=True)


def propose(ctx: RunContext, providers: list[StructuredProvider], request: dict) -> dict:
    """The draft, what is wrong with it, the model's reasons and how many times it was asked."""
    if ctx.agent != ROLE:
        raise PermissionError(f"the study planner runs as {ROLE}")
    wrong = errors_for(studydraft.REQUEST, request)
    if wrong:
        raise StudyPlannerError("the request does not meet its contract: " + "; ".join(wrong))
    contract = roles.load("study-planner")
    inputs = {"request": json.dumps(request, indent=2, sort_keys=True), "can_run": can_run()}
    first, hits = None, []
    for round_no in range(1, ROUNDS + 1):
        generation, found = roles.run_structured(ctx, providers, contract, inputs, attempt_no=round_no)
        hits += found
        proposal = generation.data
        draft, problems = studydraft.assemble(request, proposal)
        if first is None:
            first = list(problems)
        if not problems:
            break
        inputs |= {"previous": json.dumps(proposal, indent=2, sort_keys=True), "problems": "\n".join(problems)}
    return {"draft": draft, "problems": problems, "ready": not problems, "first_problems": first,
            "proposal": proposal, "reasons": proposal["reasons"], "rounds": round_no,
            "provider": generation.provider, "injection_hits": hits}
