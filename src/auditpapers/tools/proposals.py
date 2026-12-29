"""Tools that change state: an agent proposes, and the owner's gate decides.

  plan_propose   the planner registers an experiment specification and asks for gate 1
  code_propose   the programmer asks for gate 2 on the code in its working copy

Neither tool approves anything, starts a run or writes a result. Each one checks what it
can check without a model (the contract of the specification, the protocol it points at,
the static rules on the code) and refuses before anything is written when a check fails.

Both are safe to repeat. A specification is stored under its own hash, and an approval
request is identified by what it asks for: calling the tool again with the same content
returns the request that already exists, in whatever state the owner left it, and
creates nothing. So an agent that does not know whether its call arrived may call again.

What the code of a proposal is, is decided here and not by the agent: every Python file
of the working copy goes into the hash, and the files checked are the ones git reports
as changed or new there.

STATUS: tested against a database and a real git working copy. The workers of the orchestration
call both in the agent's role (orchestration/workers.py).
"""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404 - fixed argv, no shell
from pathlib import Path

from .. import answers, approvals, contracts, flow, store
from .. import protocol as protocol_mod
from ..codestate import working_copy_sha256
from ..hashing import sha256_file, sha256_json
from ..provenance import Provenance
from ..security.static_checks import check_code
from ..session.policy import READ_ONLY
from . import Refusal, Registry, Session, Tool

PLANNER, PROGRAMMER = "agent:planner", "agent:programmer"
_ID = {"type": "string", "minLength": 1, "maxLength": 80}
_BRANCH = {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9._/-]{0,79}$"}
# Where an experiment's code may not be: the session policy's read-only areas, here as prefixes
# from the top of the working copy (the policy matches them at any depth and in any case).
_NOT_EXPERIMENT_CODE = tuple(f"{area}/" for area in READ_ONLY)
_OPEN = ("approved", "executing", "completed")
_WAIT = ("Stop here: only the owner decides this request. Do not start the work it would "
         "allow, and do not ask again with other words.")


def _provenance(session: Session) -> Provenance:
    return Provenance(session.role, f"session:{session.session_id}", run_ref=session.run_ref)


def _asked(session: Session, approval_id: str, what: str, ids: dict, data: dict) -> dict:
    """The answer for an approval request, new or already there."""
    approval = approvals.get(session.db, approval_id)
    ids = {**ids, "approval": [approval_id]}
    data = {**data, "state": approval["state"], "gate": approval["gate"]}
    if approval["state"] == "waiting":
        return answers.ok(
            f"{what} is registered and waits for the owner at gate {approval['gate']}.",
            ids=ids, data=data,
            next_steps=[_WAIT])
    return answers.warning(
        f"{what} was already asked for, and the request is {approval['state']}.",
        ids=ids, data=data,
        next_steps=["Nothing new was created. Read the request with approval_status."])


def _plan_propose(session: Session, arguments: dict) -> dict:
    spec = arguments["spec"]
    found = contracts.errors_for("experiment_spec", spec)
    if found:
        raise Refusal("The specification does not satisfy its contract.",
                      cause="; ".join(found[:3])[:300],
                      retry="Send a specification with every required field and no other.",
                      stop="Stop after two refused specifications.")
    db, project_id = session.db, session.project_id
    protocol = protocol_mod.of_experiment(db, project_id)     # not a review's nor a study's: an article holds those too
    if protocol is None:
        raise Refusal("This project has no registered protocol to plan against.",
                      cause="a plan is tied to a pre-registered protocol",
                      stop="Stop: registering a protocol is the owner's step.")
    if spec["protocol_sha256"] != protocol["sha256"]:
        raise Refusal("The specification does not point at the registered protocol.",
                      cause="protocol_sha256 differs from the project's protocol",
                      retry="Read the protocol with store_list and copy its sha256 exactly.",
                      stop="Stop after one more attempt.")
    # Two hashes of the specification. spec_sha (of its content) names the file and is the code of
    # the gate-1 bundle; file_sha (of the file as written) is what the artifact records and what
    # the workers check before they read it.
    spec_sha = sha256_json(spec)
    path = Path(session.home) / "specs" / f"{spec_sha}.json"
    text = json.dumps(spec, indent=2, sort_keys=True) + "\n"
    try:
        whole = path.is_file() and path.read_text(encoding="utf-8") == text
    except (OSError, UnicodeDecodeError):
        whole = False
    if not whole:
        # Written under another name and moved into place: a write cut short leaves no file, and
        # one found cut (from before this) is written again, never recorded as the specification.
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f".{path.name}.{os.getpid()}.part")
        try:
            partial.write_text(text, encoding="utf-8")
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)
    file_sha = sha256_file(path)
    prov = _provenance(session)
    existing = db.one("SELECT id FROM artifact WHERE project_id = ? AND kind = 'spec' "
                      "AND sha256 = ? ORDER BY id LIMIT 1", (project_id, file_sha))
    artifact_id = existing["id"] if existing else store.insert(db, "artifact", {
        "project_id": project_id, "run_id": None, "kind": "spec",
        "uri": path.relative_to(session.home).as_posix(), "sha256": file_sha, "format": "json",
        "bytes": path.stat().st_size}, prov)
    cost = float(spec["estimated_cost_usd"])
    approval_id = approvals.request(
        db, project_id=project_id, gate=1, action=flow.PLAN_ACTION, subject_type="artifact",
        subject_id=artifact_id,
        bundle={"code": spec_sha, "data": _newest_dataset_sha(db, project_id),
                "config": protocol["sha256"]},
        max_budget_usd=cost, estimated_cost_usd=cost, protocol_sha256=protocol["sha256"],
        prov=prov)
    return _asked(session, approval_id, f"The plan '{spec['title'][:60]}'",
                  {"artifact": [artifact_id]}, {"spec_sha256": spec_sha})


def _newest_dataset_sha(db, project_id: str) -> str:
    """The hash of the project's newest dataset, or 'no-dataset'."""
    dataset = db.one("SELECT sha256 FROM dataset WHERE project_id = ? "
                     "ORDER BY created_at DESC, id DESC LIMIT 1", (project_id,))
    return dataset["sha256"] if dataset else "no-dataset"


def _changed_files(workspace: Path) -> list[str]:
    """Paths git reports as changed or new in a working copy, relative, with forward slashes."""
    try:
        done = subprocess.run(  # nosec B603 B607 - fixed words, no shell
            ["git", "-C", str(workspace), "status", "--porcelain", "--untracked-files=all", "-z"],
            capture_output=True, check=False, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise Refusal("The working copy could not be read.", cause=type(error).__name__,
                      stop="Stop: this is a fault of the tool; leave it for the owner.") from error
    if done.returncode != 0:
        raise Refusal("The working copy is not a git working copy.",
                      cause=done.stderr.decode("utf-8", "replace").strip()[:200],
                      stop="Stop: this is a fault of the setup; leave it for the owner.")
    fields = done.stdout.decode("utf-8", "replace").split("\0")
    paths, skip = [], False
    for entry in fields:
        if skip:
            skip = False
            continue
        if len(entry) < 4:
            continue
        status, path = entry[:2], entry[3:]
        # A rename or a copy, in either column, is followed by its old name in the next field.
        skip = "R" in status or "C" in status
        if "D" not in status:
            paths.append(path)
    return sorted(set(paths))


def _code_propose(session: Session, arguments: dict) -> dict:
    if session.workspace is None:
        raise Refusal("This session was started without a working copy.",
                      cause="the tool server does not know where the code is",
                      stop="Stop: this is a fault of the setup; leave it for the owner.")
    workspace = Path(session.workspace)
    db, project_id = session.db, session.project_id
    plan = db.one("SELECT * FROM approval WHERE id = ? AND project_id = ?",
                  (arguments["plan_approval_id"], project_id))
    # Gate 1 has other subjects than the agents' plan: the outline of a manuscript, an idea of an
    # article (the same rule as flow._plan). Code is proposed for a plan.
    if plan is None or plan["gate"] != 1 or plan["action"] != flow.PLAN_ACTION:
        raise Refusal("That is not a plan approval of this project.",
                      cause="unknown id, a request of another gate, or a request of gate 1 that is not on a plan "
                            "(the outline of a manuscript, an idea of an article)",
                      retry="Take the id from approval_status; do not write it from memory.",
                      stop="Stop after one more attempt.")
    if plan["state"] not in _OPEN:
        raise Refusal(f"The plan is {plan['state']}, not approved.",
                      cause="code is proposed only for a plan the owner approved at gate 1",
                      stop="Stop: wait for the owner. Do not propose code for this plan.")
    changed = [path for path in _changed_files(workspace) if path.endswith(".py")]
    if not changed:
        raise Refusal("No Python file was written or changed in the working copy.",
                      cause="there is no code to propose",
                      retry="Write the experiment first, then call this tool.",
                      stop="Stop after one more attempt.")
    misplaced = [path for path in changed if path.startswith(_NOT_EXPERIMENT_CODE)]
    if misplaced:
        raise Refusal("Files of the project itself were changed.",
                      cause=", ".join(misplaced[:5])[:300],
                      stop="Stop: an experiment does not change tests, tools or protocols. "
                           "Leave this for the owner.")
    findings = []
    for name in changed:
        # Strict, as Python reads a source file and as working_copy_sha256 hashes it below: a file that is not
        # UTF-8 is a finding the agent can fix, not a failure of the tool.
        try:
            text = (workspace / name).read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            findings.append(f"{name}: not UTF-8 text")
            continue
        findings += [f"{name}:{found.line} {found.message}" for found in check_code(text)]
    if findings:
        raise Refusal(f"The code has {len(findings)} finding(s) of the static checks.",
                      cause="; ".join(findings[:5])[:300],
                      retry="Fix exactly these lines, then call this tool again.",
                      stop="Stop after three refused proposals.")
    bundle = json.loads(plan["bundle_json"])
    code_sha = working_copy_sha256(workspace)
    approval_id = approvals.request(
        db, project_id=project_id, gate=2, action="approve_code", subject_type="branch",
        subject_id=arguments["branch"],
        bundle={"code": code_sha, "data": _newest_dataset_sha(db, project_id),
                "config": bundle["config"]},
        max_budget_usd=plan["max_budget_usd"], protocol_sha256=plan["protocol_sha256"],
        # The provenance names the plan, so that the chain plan -> code can be followed
        # (flow.py); the session is in run_ref and in the tool-call record.
        prov=Provenance(session.role, f"plan:{plan['id']}", run_ref=session.run_ref))
    return _asked(session, approval_id, f"The code of branch '{arguments['branch']}'", {},
                  {"code_sha256": code_sha, "files_checked": changed})


def register(registry: Registry) -> Registry:
    registry.add(Tool(
        "plan_propose",
        "Register an experiment specification and ask the owner to approve it at gate 1. "
        "The specification must point at the project's registered protocol. Safe to call "
        "again with the same specification: nothing is created twice.",
        {"type": "object", "additionalProperties": False, "required": ["spec"],
         "properties": {"spec": {"type": "object"}}},
        frozenset({PLANNER}), _plan_propose))
    registry.add(Tool(
        "code_propose",
        "Ask the owner to approve, at gate 2, the code now in your working copy, for a plan "
        "already approved at gate 1. The static checks run first; a finding refuses the "
        "proposal. Safe to call again on unchanged code: nothing is created twice.",
        {"type": "object", "additionalProperties": False,
         "required": ["branch", "plan_approval_id"],
         "properties": {"branch": _BRANCH, "plan_approval_id": _ID}},
        frozenset({PROGRAMMER}), _code_propose))
    return registry
