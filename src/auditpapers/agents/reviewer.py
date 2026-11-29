"""Reviewer: blind review.

The reviewer receives the specification and the code. It does not receive the
author's explanation of why the code is right. The deterministic checklist and
the forbidden-call check always run; a model review is optional and is merged
with them, never substituted for them.
"""

from __future__ import annotations

import json

from ..providers.base import ProviderError, RunContext, StructuredProvider
from ..providers.router import generate_structured
from ..review import checklist
from ..security.prompts import build_prompt
from ..security.static_checks import check_code

ROLE = "agent:reviewer"

_INSTRUCTIONS = """Review the forecasting script in the UNTRUSTED-DATA block against the specification.
Report only defects you can point to by line. Check, in this order:
temporal split; scaling fitted on training rows only; no feature built from future rows;
lookback and horizon equal to the specification; test set never used to select the model;
seeds fixed; metrics adequate for the data.
Use severity 'critical' for anything that leaks the future into training or inputs."""


def blind_input(spec: dict, code: str) -> dict:
    """Exactly what a reviewer sees. There is no field for the author's justification."""
    return {"specification": spec, "code": code}


def review(
    spec: dict, code: str, *, task: dict | None = None, ctx: RunContext | None = None,
    providers: list[StructuredProvider] | None = None,
) -> dict:
    """Returns a report that satisfies the 'review_report' contract, plus the sources used."""
    material = blind_input(spec, code)
    findings = [f.to_dict() for f in checklist.review(material["code"], task or {})]
    for static in check_code(material["code"]):
        if static.kind != "syntax":
            findings.append({"rule": "SEC001", "category": static.kind, "severity": "critical",
                             "line": static.line, "message": static.message})
    sources = ["checklist", "static_checks"]
    model_error = None
    if providers and ctx is not None:
        if ctx.agent != ROLE:
            raise PermissionError("the reviewer runs as agent:reviewer")
        prompt, _ = build_prompt(_INSTRUCTIONS, untrusted={"script": material["code"]},
                                 trusted={"specification": json.dumps(material["specification"], sort_keys=True)})
        try:
            generation = generate_structured(ctx, providers, prompt, "review_report")
            seen = {(f["category"], f["line"]) for f in findings if "category" in f}
            for item in generation.data["findings"]:
                key = (item.get("category", item["rule"]), item["line"])
                if key not in seen:
                    findings.append({**item, "rule": f"LLM:{item['rule']}"})
            sources.append(f"model:{generation.provider}")
        except ProviderError as error:
            model_error = str(error)     # the deterministic findings still stand
    findings.sort(key=lambda f: (f["line"], f["rule"]))
    report = {
        "verdict": "fail" if any(f["severity"] in ("critical", "major") for f in findings) else "pass",
        "findings": [{k: f[k] for k in ("rule", "severity", "line", "message", "category") if k in f} for f in findings],
    }
    return {"report": report, "sources": sources, "model_error": model_error}
