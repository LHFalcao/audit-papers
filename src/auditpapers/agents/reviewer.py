"""Reviewer: blind review.

The reviewer receives the specification and the code. It does not receive the
author's explanation of why the code is right. The deterministic checklist and
the forbidden-call check always run; a model review is optional and is merged
with them, never substituted for them.

What the model is told is the role's contract (roles/reviewer.yaml), run by the one
runner of roles: the contract has no input for the author's account, so none can be
passed by mistake.

Instruction-like text in the code (a comment telling the reviewer to ignore its
instructions) is found by the same scan the prompt's builder makes of untrusted text, and
returned beside the report as `injection_hits`, with or without a model. A hit is not a
finding and changes no verdict: the patterns were written for prose and also match
ordinary code (a tensor named `token`, a string with "delete from"). It is kept so that
the owner can see it at gate 2, and judge whether the model's review can be trusted.

STATUS: tested with scripted providers. The hits are kept in the review the flow records
(orchestration/workers.py); `inbox show` prints them for a gate-2 request, with the
review's verdict, findings and the not-reviewed mark.
"""

from __future__ import annotations

import json

from .. import roles
from ..providers.base import (
    ProviderError,
    RunContext,
    StructuredProvider,
    without_the_model_s_words,
)
from ..review import checklist
from ..security.prompts import scan_injection
from ..security.static_checks import check_code

ROLE = "agent:reviewer"


def blind_input(spec: dict, code: str) -> dict:
    """Exactly what a reviewer sees. There is no field for the author's justification."""
    return {"specification": spec, "code": code}


def review(
    spec: dict, code: str, *, task: dict | None = None, ctx: RunContext | None = None,
    providers: list[StructuredProvider] | None = None, model_file: bool | None = None,
) -> dict:
    """Returns a report that satisfies the 'review_report' contract, plus the sources used,
    the model's error if it did not answer, and the instruction-like text found in the code.

    `task` (lookback, horizon) and `model_file` (whether the harness runs the file as a
    model; None: not known) go to the deterministic checklist only. The model is told
    neither: its contract has the specification and the script."""
    material = blind_input(spec, code)
    # The scan build_prompt makes of the script when it is sent, made here so that the
    # hits are kept whether or not a model is asked, and whether or not it answers.
    hits = [{"source": "script", **hit} for hit in scan_injection(material["code"])]
    findings = [f.to_dict() for f in checklist.review(material["code"], task or {},
                                                      model_file=model_file)]
    for static in check_code(material["code"]):
        if static.kind != "syntax":
            findings.append({"rule": "SEC001", "category": static.kind, "severity": "critical",
                             "line": static.line, "message": static.message,
                             "failure_scenario": "run as written, the script reaches outside what an experiment "
                                                 "may touch (the system, the network or the environment): its "
                                                 "result then depends on, or changes, something the protocol "
                                                 "does not record"})
    sources = ["checklist", "static_checks"]
    model_error = None
    if providers and ctx is not None:
        if ctx.agent != ROLE:
            raise PermissionError("the reviewer runs as agent:reviewer")
        try:
            generation, _ = roles.run_structured(
                ctx, providers, roles.load("reviewer"),
                {"script": material["code"],
                 "specification": json.dumps(material["specification"], sort_keys=True)})
            # A model finding that repeats a deterministic one (same category, same line) is
            # left out, unless the model judged it more severe: then both are kept, so that a
            # minor finding of the checklist cannot hide a major one of the model (the verdict
            # is computed from the merged list). A rank is the index in SEVERITIES, the most
            # severe first. A model finding with no category is compared by its rule.
            rank = {severity: i for i, severity in enumerate(checklist.SEVERITIES)}
            strongest: dict[tuple, int] = {}
            for f in findings:
                if "category" in f:
                    key = (f["category"], f["line"])
                    strongest[key] = min(strongest.get(key, len(rank)), rank[f["severity"]])
            for item in generation.data["findings"]:
                key = (item.get("category", item["rule"]), item["line"])
                if key not in strongest or rank[item["severity"]] < strongest[key]:
                    findings.append({**item, "rule": f"LLM:{item['rule']}"})
            sources.append(f"model:{generation.provider}")
        except ProviderError as error:
            model_error = without_the_model_s_words(error)     # the deterministic findings still stand
    findings.sort(key=lambda f: (f["line"], f["rule"]))
    report = {
        "verdict": "fail" if any(f["severity"] in ("critical", "major") for f in findings) else "pass",
        "findings": [{k: f[k] for k in ("rule", "severity", "line", "message", "failure_scenario", "category")
                      if k in f} for f in findings],
    }
    return {"report": report, "sources": sources, "model_error": model_error,
            "injection_hits": hits}
