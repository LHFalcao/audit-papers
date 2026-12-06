"""Planner: a request becomes an experiment specification tied to the pre-registered protocol.

What the model is told is the role's contract (roles/planner.yaml), run by the one
runner of roles. This wrapper is the deterministic part around it: it gathers the
inputs, checks the answer against the registered protocol and asks for gate 1.
"""

from __future__ import annotations

import json
from pathlib import Path

from .. import approvals, memory, roles, store
from ..hashing import sha256_file, sha256_json
from ..provenance import Provenance
from ..providers.base import InvalidOutput, RunContext, StructuredProvider

ROLE = "agent:planner"


def plan(
    ctx: RunContext, providers: list[StructuredProvider], request: str, home: str | Path,
    *, untrusted: dict[str, str] | None = None,
) -> dict:
    """Returns the validated spec, where it was stored and the gate-1 approval request."""
    if ctx.agent != ROLE:
        raise PermissionError("the planner runs as agent:planner")
    db = ctx.db
    protocol = db.one("SELECT sha256, signed, body_json FROM protocol WHERE project_id = ? "
                      "ORDER BY created_at DESC, id DESC LIMIT 1", (ctx.project_id,))
    if protocol is None:
        raise RuntimeError("the project has no registered protocol to plan against")
    dataset = db.one("SELECT sha256 FROM dataset WHERE project_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",
                     (ctx.project_id,))
    context = memory.agent_context(db, ctx.project_id, ROLE)
    trusted = {part["kind"] + str(i): part["text"] for i, part in enumerate(context["parts"])}
    generation, hits = roles.run_structured(
        ctx, providers, roles.load("planner"),
        {"request": request.strip(), "sources": untrusted or {}, "memory": trusted,
         "protocol": json.dumps({"protocol_sha256": protocol["sha256"],
                                 "signed": bool(protocol["signed"]),
                                 "protocol": json.loads(protocol["body_json"])},
                                indent=2, sort_keys=True)})
    spec = generation.data
    # Deterministic check: the plan must point at the protocol that is actually registered.
    if spec["protocol_sha256"] != protocol["sha256"]:
        raise InvalidOutput("the plan is not tied to the registered protocol (protocol_sha256 differs)")
    prov = Provenance(ROLE, f"call:{generation.call_id}", run_ref=ctx.run_id)
    path = Path(home) / "specs" / f"{ctx.run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    spec_sha = sha256_json(spec)
    artifact_id = store.insert(db, "artifact", {
        "project_id": ctx.project_id, "run_id": None, "kind": "spec",
        "uri": path.relative_to(home).as_posix(), "sha256": sha256_file(path), "format": "json",
        "bytes": path.stat().st_size,
    }, prov)
    approval_id = approvals.request(
        db, project_id=ctx.project_id, gate=1, action="approve_plan", subject_type="artifact",
        subject_id=artifact_id,
        bundle={"code": spec_sha, "data": dataset["sha256"] if dataset else "no-dataset", "config": protocol["sha256"]},
        max_budget_usd=spec["estimated_cost_usd"], estimated_cost_usd=spec["estimated_cost_usd"],
        protocol_sha256=protocol["sha256"], prov=prov,
    )
    return {"spec": spec, "spec_sha256": spec_sha, "artifact_id": artifact_id, "approval_id": approval_id,
            "injection_hits": hits, "provider": generation.provider, "attempts": generation.attempts}
