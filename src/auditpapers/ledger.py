"""Cost ledger and budgets.

Three billing kinds are tracked and never added together:
  subscription  usage inside a flat fee already paid (tokens are recorded; no
                command splits the fee, `apportion_subscription` computes the shares)
  api           incremental spend through paid APIs
  gpu           paid compute minutes

A paid call is authorized against the global and the per-project ceiling
before it is made. No budget row means a ceiling of zero: paid calls are
refused until a human sets one. A paid call with no estimate is refused too,
whatever the ceiling: an estimate of zero would fit under any of them.

budget.yaml is checked whole before anything is written (``budget_problems``)
and applied in one transaction: a bad entry anywhere applies nothing. Its
ceilings are US dollars a month, the only unit the ledger counts in; a file
in another currency or period is refused, not read as dollars a month. What
the file says and the ledger does not keep is reported as not applied, never
as applied: the limit of active projects is stored nowhere, a flat fee
(global or of a project) is not a ceiling, and the ceilings are recorded in
the name of the person who applies the file, whatever its decided_by says.

A project's status (active, paused, archived) is changed by a human through
``set_project_status``, with an audit entry. ``check_active_limit`` counts the
active projects; only ``queue.next_item`` calls it, with the limit it is given.

STATUS: tested on in-memory databases: ceilings, refusals, the budget file
(the repository's own, and malformed ones), project status changes.
"""

from __future__ import annotations

import math
from pathlib import Path

import yaml

from . import audit, store
from .db import Database
from .ids import month_of, utcnow
from .provenance import Provenance

BILLING = ("subscription", "api", "gpu")
# The kinds a ceiling in dollars caps. A subscription is a flat fee: its use is counted in tokens.
PAID = tuple(kind for kind in BILLING if kind != "subscription")
PROJECT_STATUS = ("active", "paused", "archived")
BUDGET_KEYS = ("period", "currency", "global", "per_project", "active_projects_limit", "decided_by")
_FLAT_FEE = ("a flat fee is not a ceiling: subscription use is recorded in tokens, not capped in dollars "
             "(`authorize` lets every subscription call through), and no command splits the fee "
             "(`ledger.apportion_subscription` computes each project's share by tokens when called from Python); "
             "nothing was stored")


class BudgetExceeded(RuntimeError):
    """The call would exceed a budget ceiling."""


class BudgetFileError(ValueError):
    """budget.yaml cannot be applied as written. Nothing was applied."""


def set_budget(db: Database, *, scope: str, billing: str, limit_usd: float, prov: Provenance,
               project_id: str | None = None) -> str:
    """Write one ceiling row and return its id; the latest row of a scope and kind is the one in force.

    The scope, the kind and the amount are checked by the table, and that only a human sets a
    ceiling by `store.insert`. A row of kind 'subscription' would be stored and never read:
    `authorize` lets a subscription call through before it reads any ceiling.
    """
    if scope == "project" and not project_id:
        raise ValueError("a project budget needs a project id")
    return store.insert(db, "budget", {"scope": scope, "project_id": project_id if scope == "project" else None,
                                       "billing": billing, "limit_usd": float(limit_usd)}, prov)


def limit(db: Database, billing: str, project_id: str | None = None) -> float | None:
    """Latest ceiling for this scope, or None when none was ever set."""
    if project_id:
        row = db.one("SELECT limit_usd FROM budget WHERE scope = 'project' AND project_id = ? AND billing = ? "
                     "ORDER BY created_at DESC, id DESC LIMIT 1", (project_id, billing))
    else:
        row = db.one("SELECT limit_usd FROM budget WHERE scope = 'global' AND billing = ? "
                     "ORDER BY created_at DESC, id DESC LIMIT 1", (billing,))
    return None if row is None else float(row["limit_usd"])


def spent(db: Database, billing: str, month: str, project_id: str | None = None) -> float:
    sql = "SELECT COALESCE(SUM(usd), 0) AS total FROM cost_entry WHERE billing = ? AND month = ?"
    params: list = [billing, month]
    if project_id:
        sql += " AND project_id = ?"
        params.append(project_id)
    return float(db.one(sql, params)["total"])


def authorize(db: Database, *, project_id: str | None, billing: str, estimated_usd: float,
              month: str | None = None) -> None:
    """Refuse a paid call that would cross the global or the project ceiling.

    The estimate is compared with what is already recorded and nothing is reserved: two paid
    calls authorized at the same moment can both pass under one ceiling. Nothing in the
    program starts two paid calls at once today (sweep S-154, a proposal with the owner).
    """
    if billing not in BILLING:
        raise ValueError(f"unknown billing kind: {billing}")
    if estimated_usd < 0:
        raise ValueError("estimate cannot be negative")
    if billing == "subscription":
        return   # flat fee: usage is recorded, not capped in dollars (callguard caps its tokens)
    if not estimated_usd > 0:   # zero, or not a number
        raise BudgetExceeded(f"a paid {billing} call needs an estimate of its cost above zero: "
                             "without one no ceiling can refuse it")
    month = month or month_of(utcnow())
    scopes = [("global", None)] + ([("project", project_id)] if project_id else [])
    for scope, pid in scopes:
        ceiling = limit(db, billing, pid)
        used = spent(db, billing, month, pid)
        if ceiling is None:
            raise BudgetExceeded(f"no {scope} {billing} budget is set: paid calls are refused until a human sets one")
        if used + estimated_usd > ceiling + 1e-9:
            raise BudgetExceeded(
                f"{scope} {billing} budget for {month}: spent {used:.4f} + estimate {estimated_usd:.4f} "
                f"exceeds the ceiling {ceiling:.2f}"
            )


def record(db: Database, *, agent: str, provider: str, billing: str, call_id: str, prov: Provenance,
           project_id: str | None = None, experiment_id: str | None = None, run_id: str | None = None,
           model: str | None = None, tokens_in: int = 0, tokens_out: int = 0, usd: float = 0.0,
           gpu_minutes: float = 0.0) -> str:
    """Record one call. Subscription calls carry tokens and zero incremental dollars."""
    if billing == "subscription" and usd:
        raise ValueError("subscription usage has no incremental cost; the fee is apportioned separately")
    return store.insert(db, "cost_entry", {
        "project_id": project_id, "experiment_id": experiment_id, "run_id": run_id, "agent": agent,
        "provider": provider, "model": model, "billing": billing, "tokens_in": int(tokens_in),
        "tokens_out": int(tokens_out), "usd": float(usd), "gpu_minutes": float(gpu_minutes),
        "call_id": call_id, "month": month_of(prov.at),
    }, prov)


def summary(db: Database, month: str) -> list[dict]:
    return db.query(
        "SELECT c.billing, c.provider, c.agent, p.name AS project, COUNT(*) AS calls, "
        "SUM(c.tokens_in) AS tokens_in, SUM(c.tokens_out) AS tokens_out, SUM(c.usd) AS usd, "
        "SUM(c.gpu_minutes) AS gpu_minutes FROM cost_entry c LEFT JOIN project p ON p.id = c.project_id "
        "WHERE c.month = ? GROUP BY c.billing, c.provider, c.agent, p.name "
        "ORDER BY c.billing, c.provider, c.agent", (month,),
    )


def apportion_subscription(db: Database, month: str, provider: str, monthly_fee_usd: float) -> list[dict]:
    """Split a flat fee across projects in proportion to the tokens each one used."""
    rows = db.query(
        "SELECT p.name AS project, SUM(c.tokens_in + c.tokens_out) AS tokens FROM cost_entry c "
        "LEFT JOIN project p ON p.id = c.project_id "
        "WHERE c.month = ? AND c.provider = ? AND c.billing = 'subscription' GROUP BY p.name", (month, provider),
    )
    total = sum(r["tokens"] or 0 for r in rows)
    return [{"project": r["project"], "tokens": r["tokens"] or 0,
             "share_usd": 0.0 if not total else monthly_fee_usd * (r["tokens"] or 0) / total} for r in rows]


def _amount_problem(where: str, value) -> str | None:
    """A ceiling is null (left unset) or a number of dollars, zero or more."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return f"{where}: a ceiling is a number of US dollars, zero or more, or null; got {value!r}"
    return None


def budget_problems(config) -> list[str]:
    """What keeps budget.yaml from being applied as written (empty = it can be).

    ``decided_by`` is not checked: the ledger records the person who applies the file, and
    ``load_budget_file`` reports a file that names someone else.
    """
    if not isinstance(config, dict):
        return ["the budget file must be a mapping of settings (period, currency, global, per_project, ...)"]
    problems = [f"{key}: not a setting of the budget file (known: {', '.join(BUDGET_KEYS)})"
                for key in config if key not in BUDGET_KEYS]
    if config.get("currency", "USD") != "USD":
        problems.append(f"currency: the ledger counts in US dollars; a ceiling in {config['currency']!r} would be "
                        "read as dollars. Convert it and write currency: USD")
    if config.get("period", "month") != "month":
        problems.append(f"period: the ledger caps spending per month; got {config['period']!r}")
    limit_count = config.get("active_projects_limit")
    if limit_count is not None and (isinstance(limit_count, bool) or not isinstance(limit_count, int)
                                    or limit_count < 1):
        problems.append(f"active_projects_limit: a whole number, one or more; got {limit_count!r}")
    ceilings = config.get("global")
    if ceilings is not None and not isinstance(ceilings, dict):
        problems.append(f"global: a mapping of billing kind to ceiling; got {ceilings!r}")
    for billing, value in (ceilings if isinstance(ceilings, dict) else {}).items():
        if billing not in BILLING:
            problems.append(f"global.{billing}: not a billing kind ({', '.join(BILLING)})")
        elif problem := _amount_problem(f"global.{billing}", value):
            problems.append(problem)
    projects = config.get("per_project")
    if projects is not None and not isinstance(projects, dict):
        problems.append(f"per_project: a mapping of project name to ceilings; got {projects!r}")
    for name, limits in (projects if isinstance(projects, dict) else {}).items():
        if not isinstance(name, str) or not name.strip():
            problems.append(f"per_project: a project name is text; got {name!r}")
            continue
        if limits is not None and not isinstance(limits, dict):
            problems.append(f"per_project.{name}: a mapping of billing kind to ceiling; got {limits!r}")
            continue
        for billing, value in (limits or {}).items():
            if billing not in BILLING:
                problems.append(f"per_project.{name}.{billing}: not a billing kind ({', '.join(BILLING)})")
            elif problem := _amount_problem(f"per_project.{name}.{billing}", value):
                problems.append(problem)
    return problems


def load_budget_file(db: Database, path: str | Path, prov: Provenance, *, known_projects_only: bool = False) -> dict:
    """Apply budget.yaml. Only a human can do it; null values are left unset.

    The whole file is checked first (BudgetFileError lists every problem, and nothing is
    written) and then applied in one transaction. A project the file names and the
    database does not know is created and listed in "created_projects", or refused with
    ``known_projects_only``. What the file says and the ledger does not keep is listed in
    "not_applied" with the reason: a subscription fee, global or of a project (``authorize``
    never caps a subscription call), the limit of active projects, and a ``decided_by``
    that names someone other than ``prov.actor``, in whose name the ceilings are recorded.
    """
    if not prov.actor.startswith("human:"):
        raise PermissionError("budget ceilings are a human decision, never an agent's or a tool's")
    prov.validate()
    try:
        config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise BudgetFileError(f"the budget file is not valid YAML: {exc}") from exc
    problems = budget_problems(config)
    projects = config.get("per_project") if isinstance(config, dict) else None
    projects = projects if isinstance(projects, dict) else {}
    unknown = [name for name in projects if isinstance(name, str)
               and db.one("SELECT id FROM project WHERE name = ?", (name,)) is None]
    if known_projects_only and unknown:
        problems += [f"per_project.{name}: no project of that name; check the spelling, or create the project "
                     "first" for name in unknown]
    if problems:
        raise BudgetFileError("the budget file was not applied:\n  " + "\n  ".join(problems))
    ceilings = config.get("global") or {}
    applied: dict = {"global": {}, "per_project": {}, "created_projects": unknown, "not_applied": {}}
    with db.tx():
        for billing in PAID:
            value = ceilings.get(billing)
            if value is not None:
                set_budget(db, scope="global", billing=billing, limit_usd=value, prov=prov)
                applied["global"][billing] = value
        for name, limits in projects.items():
            project_id = store.ensure_project(db, name, prov)
            for billing, value in (limits or {}).items():
                if value is None:
                    continue
                if billing == "subscription":
                    applied["not_applied"][f"per_project.{name}.subscription"] = {"value": value, "why": _FLAT_FEE}
                    continue
                set_budget(db, scope="project", billing=billing, limit_usd=value, prov=prov, project_id=project_id)
                applied["per_project"].setdefault(name, {})[billing] = value
    if ceilings.get("subscription") is not None:
        applied["not_applied"]["global.subscription"] = {"value": ceilings["subscription"], "why": _FLAT_FEE}
    if config.get("active_projects_limit") is not None:
        applied["not_applied"]["active_projects_limit"] = {
            "value": config["active_projects_limit"],
            "why": "stored nowhere: the ledger has no place for it. `queue.next_item` checks the limit it is "
                   "given, and nothing else counts the active projects"}
    if config.get("decided_by") is not None and config["decided_by"] != prov.actor:
        applied["not_applied"]["decided_by"] = {
            "value": config["decided_by"],
            "why": f"the ceilings are recorded as decided by {prov.actor}, who applied the file: the ledger "
                   "records who applies it, and the name the file gives is not stored"}
    return applied


def active_projects(db: Database) -> list[str]:
    return [r["name"] for r in db.query("SELECT name FROM project WHERE status = 'active' ORDER BY created_at, id")]


def check_active_limit(db: Database, limit_count: int) -> None:
    active = active_projects(db)
    if len(active) > limit_count:
        raise BudgetExceeded(f"{len(active)} active projects, limit is {limit_count}: pause one before starting another")


def set_project_status(db: Database, project_id: str, status: str, prov: Provenance, *,
                       reason: str | None = None) -> bool:
    """Pause, resume or archive a project. Only a human does it; the change is audited.

    Returns False, writing nothing, when the project already has that status.
    """
    if not prov.actor.startswith("human:"):
        raise PermissionError("a project is paused, resumed or archived by a human, never by an agent or a tool")
    prov.validate()
    if status not in PROJECT_STATUS:
        raise ValueError(f"unknown project status {status!r} (known: {', '.join(PROJECT_STATUS)})")
    with db.tx():
        row = db.one("SELECT status FROM project WHERE id = ?", (project_id,))
        if row is None:
            raise ValueError(f"no project {project_id}")
        if row["status"] == status:
            return False
        db.execute("UPDATE project SET status = ? WHERE id = ?", (status, project_id))
        audit.append(db, actor=prov.actor, action=f"project:{status}", subject_type="project",
                     subject_id=project_id, project_id=project_id,
                     details={"from": row["status"], "to": status, "reason": reason, "source": prov.source,
                              "run_ref": prov.run_ref})
    return True
