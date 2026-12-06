"""Programmer: generates code on a branch, inside the sandbox, using the deterministic tools.

The code agent's shell runs in the same disposable container as experiment
code. After it returns, the changed files are checked by deterministic code
before a gate-2 approval is even requested.

What the agent is told is the role's contract (roles/programmer.yaml).
"""

from __future__ import annotations

from pathlib import Path

from .. import approvals, roles
from ..hashing import sha256_tree
from ..provenance import Provenance
from ..providers.base import CodeAgentProvider, RunContext
from ..security.static_checks import check_code

ROLE = "agent:programmer"
ALLOWED_TOOLS = ("Read", "Edit", "Write")   # no shell outside the sandbox, no network, no git push


def implement(
    ctx: RunContext, code_agent: CodeAgentProvider, spec: dict, spec_approval_id: str, workspace: str | Path,
    *, branch: str, dataset_sha256: str, timeout_s: int = 1800,
) -> dict:
    if ctx.agent != ROLE:
        raise PermissionError("the programmer runs as agent:programmer")
    plan_approval = approvals.get(ctx.db, spec_approval_id)
    if plan_approval["gate"] != 1 or plan_approval["state"] not in ("approved", "executing", "completed"):
        raise PermissionError("the plan has not been approved at gate 1")
    workspace = Path(workspace)
    import json

    task, _ = roles.render(roles.load("programmer"),
                           {"branch": branch,
                            "specification": json.dumps(spec, indent=2, sort_keys=True)})
    result = code_agent.run(task, workspace, allowed_tools=ALLOWED_TOOLS, timeout_s=timeout_s)
    findings = []
    for name in result.files_changed:
        path = workspace / name
        if path.suffix == ".py" and path.exists():
            findings += [{"file": name, **f.to_dict()} for f in check_code(path.read_text(encoding="utf-8"))]
    code_sha = sha256_tree(workspace, patterns=("**/*.py",))
    outcome = {"branch": branch, "files_changed": list(result.files_changed), "code_sha256": code_sha,
               "static_findings": findings, "approval_id": None, "status": "blocked" if findings else "ready"}
    if findings:
        return outcome      # nothing is sent for approval until the deterministic checks are clean
    prov = Provenance(ROLE, f"spec:{plan_approval['bundle']['code']}", run_ref=ctx.run_id)
    outcome["approval_id"] = approvals.request(
        ctx.db, project_id=ctx.project_id, gate=2, action="approve_code", subject_type="branch",
        subject_id=branch, bundle={"code": code_sha, "data": dataset_sha256, "config": plan_approval["bundle"]["config"]},
        max_budget_usd=plan_approval["max_budget_usd"], protocol_sha256=plan_approval["protocol_sha256"], prov=prov,
    )
    return outcome
