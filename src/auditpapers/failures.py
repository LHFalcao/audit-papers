"""What to do when an agent fails, and how often each one does.

Every agent call already leaves a row, however it ends (`calls.dispatch`). This module
adds the two things that turn those rows into behaviour:

  decide   given the kind of failure, the attempt, what the role's policy allows and how
           the role has been doing in this run, name ONE action: try again, let another
           provider take over, use the role's deterministic stand-in, ask the owner, or
           stop the role for the run. It is a pure function: it calls nothing and waits
           for nothing, so every path can be tested without a model.
  report   failure counts and rates per role, provider and model, read from the rows.

The policy is conservative on purpose. A stop by the budget or the data policy is a
decision someone took, not a fault: it is never retried and never routed around. Only a
provider's limit lets another provider take over by default, because an answer from
another family is a different answer. A role that fails several times in a row is
stopped instead of being asked again.

STATUS: no module of src imports this one yet, so `decide`, `report`, `kind_of` and `Policy`
are reached by tests only. The callers still do what they did (one bounded
second attempt, a batch stopped at the first usage limit). Wiring it in, declaring the
policy in each role's contract and injecting each failure into a whole run are the next
parts (notes: backlog B-01). One rule of ADR-046 is kept without it: when the reviewer
agent fails, the flow's review worker (orchestration/workers.py) marks the file "not
reviewed by an agent". A failing checklist is recorded with the mark and sends the code
back; a passing one is not recorded, and the step stops for the owner with the mark in
its note (the agent is asked again on the next run). A stop by a call guard
lock or a budget ends a flow step as refused by a limit, and is not retried.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .db import Database

# The status of a `task` row, and the kind of failure it stands for.
KINDS = {
    "timeout": "no_answer_in_time",
    "invalid": "answer_outside_contract",
    "quota": "provider_limit",
    "error": "provider_error",
    "blocked": "stopped_by_policy",
}
ACTIONS = ("retry", "fall_back", "degrade", "ask_owner", "stop_role")


@dataclass(frozen=True)
class Policy:
    """What a role allows when one of its calls fails."""

    retries: dict = field(default_factory=lambda: {
        "no_answer_in_time": 1, "answer_outside_contract": 1, "provider_error": 1})
    fall_back_on: tuple[str, ...] = ("provider_limit",)
    degrade_to: str | None = None     # the name of a deterministic stand-in, if the role has one
    breaker: int = 3                  # failures in a row after which the role is stopped for the run

    @classmethod
    def from_dict(cls, body: dict | None) -> Policy:
        """A policy from the block a role's contract may carry. Unknown kinds are refused."""
        body = body or {}
        unknown = [kind for kind in [*body.get("retries", {}), *body.get("fall_back_on", [])]
                   if kind not in KINDS.values()]
        if unknown:
            raise ValueError(f"unknown kind of failure in a policy: {', '.join(sorted(set(unknown)))}")
        if "stopped_by_policy" in body.get("retries", {}) or "stopped_by_policy" in body.get("fall_back_on", []):
            raise ValueError("a stop by the budget or the data policy is never retried or routed around")
        base = cls()
        return cls(retries={**base.retries, **body.get("retries", {})},
                   fall_back_on=tuple(body.get("fall_back_on", base.fall_back_on)),
                   degrade_to=body.get("degrade_to"), breaker=int(body.get("breaker", base.breaker)))


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str


def kind_of(status: str) -> str:
    """The kind of failure of a recorded call. A call that ended well has none."""
    if status not in KINDS:
        raise ValueError(f"'{status}' is not the status of a failed call")
    return KINDS[status]


def decide(kind: str, *, attempt: int, policy: Policy | None = None, providers_left: int = 0,
           failures_in_a_row: int = 1) -> Decision:
    """The one thing to do after a failed call.

    ``attempt`` is the number of the call that just failed, from 1. ``providers_left``
    counts the providers not yet tried for this call. ``failures_in_a_row`` counts the
    role's failed calls in this run since its last good one, this one included.
    """
    policy = policy or Policy()
    if kind not in KINDS.values():
        raise ValueError(f"unknown kind of failure: {kind}")
    if kind == "stopped_by_policy":
        return Decision("ask_owner", "the budget or the data policy stopped the call: that is a decision, "
                                     "not a fault, and it is not retried or routed around")
    if failures_in_a_row >= policy.breaker:
        return Decision("stop_role", f"{failures_in_a_row} failures in a row: the role is stopped for this "
                                     "run instead of being asked again")
    if attempt <= policy.retries.get(kind, 0):
        return Decision("retry", f"attempt {attempt} of {policy.retries[kind] + 1} allowed for this kind")
    if kind in policy.fall_back_on and providers_left > 0:
        return Decision("fall_back", "the policy lets another provider take over for this kind of failure")
    if policy.degrade_to:
        return Decision("degrade", f"the role's deterministic stand-in '{policy.degrade_to}' answers instead; "
                                   "the result is marked as not coming from the agent")
    return Decision("ask_owner", "nothing the policy allows is left: the item waits for the owner")


def report(db: Database, project_id: str | None = None) -> dict:
    """Fresh calls and failures per role, provider and model. Cached answers are not calls."""
    where, values = ("WHERE mode = 'fresh'", ())
    if project_id is not None:
        where, values = where + " AND project_id = ?", (project_id,)
    rows = db.query(f"SELECT role, provider, model, status, COUNT(*) AS n FROM task {where} "  # nosec B608
                    "GROUP BY role, provider, model, status ORDER BY role, provider, model, status", values)
    groups: dict[tuple, dict] = {}
    for row in rows:
        group = groups.setdefault((row["role"], row["provider"], row["model"]),
                                  {"role": row["role"], "provider": row["provider"], "model": row["model"],
                                   "calls": 0, "failed": 0, "by_kind": {}})
        group["calls"] += row["n"]
        if row["status"] != "ok":
            group["failed"] += row["n"]
            group["by_kind"][kind_of(row["status"])] = row["n"]
    found = list(groups.values())
    for group in found:
        group["failure_rate"] = group["failed"] / group["calls"]
    calls = sum(group["calls"] for group in found)
    failed = sum(group["failed"] for group in found)
    return {"calls": calls, "failed": failed, "failure_rate": failed / calls if calls else None,
            "groups": found}
