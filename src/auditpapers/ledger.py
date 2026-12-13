"""Cost ledger and budgets.

Three billing kinds are tracked and never added together:
  subscription  usage inside a flat fee already paid (tokens are recorded, the
                fee is apportioned afterwards)
  api           incremental spend through paid APIs
  gpu           paid compute minutes

A paid call is authorized against the global and the per-project ceiling
before it is made. No budget row means a ceiling of zero: paid calls are
refused until a human sets one. A paid call with no estimate is refused too,
whatever the ceiling: an estimate of zero would fit under any of them.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from . import store
from .db import Database
from .ids import month_of, utcnow
from .provenance import Provenance

BILLING = ("subscription", "api", "gpu")


class BudgetExceeded(RuntimeError):
    """The call would exceed a budget ceiling."""


def set_budget(db: Database, *, scope: str, billing: str, limit_usd: float, prov: Provenance,
               project_id: str | None = None) -> str:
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
    """Refuse a paid call that would cross the global or the project ceiling."""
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


def load_budget_file(db: Database, path: str | Path, prov: Provenance) -> dict:
    """Apply budget.yaml. Only a human can do it; null values are left unset."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    applied = {"global": {}, "per_project": {}}
    for billing in ("api", "gpu"):
        value = (config.get("global") or {}).get(billing)
        if value is not None:
            set_budget(db, scope="global", billing=billing, limit_usd=value, prov=prov)
            applied["global"][billing] = value
    for name, limits in (config.get("per_project") or {}).items():
        project_id = store.ensure_project(db, name, prov)
        for billing, value in (limits or {}).items():
            if value is not None:
                set_budget(db, scope="project", billing=billing, limit_usd=value, prov=prov, project_id=project_id)
                applied["per_project"].setdefault(name, {})[billing] = value
    applied["active_projects_limit"] = config.get("active_projects_limit", 1)
    return applied


def active_projects(db: Database) -> list[str]:
    return [r["name"] for r in db.query("SELECT name FROM project WHERE status = 'active' ORDER BY created_at, id")]


def check_active_limit(db: Database, limit_count: int) -> None:
    active = active_projects(db)
    if len(active) > limit_count:
        raise BudgetExceeded(f"{len(active)} active projects, limit is {limit_count}: pause one before starting another")
