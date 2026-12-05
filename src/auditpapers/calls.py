"""Records of what the agents were asked and what their sessions did.

Two tables, both evidence about the system itself, both written by code and never by
an agent:

  task        one row per agent call, written when the call ends, however it ends.
              It is also a cache: the same role, provider, model, contract, prompt
              version and input is answered from the stored row instead of a new call,
              unless a fresh call is asked for (a benchmark, a blind re-review).
  tool_call   what a session tried to do with a tool: a 'decision' row before the call
              (allowed or blocked, and by which rule) and a 'result' row after an
              allowed one. A blocked attempt is a data point, not only a refusal.

`dispatch` is the way an agent is called from now on: it wraps the provider router,
consults the cache and writes the task row.
"""

from __future__ import annotations

import json
import time

from . import contracts, ledger, store
from .db import Database
from .hashing import canonical_json, sha256_bytes, sha256_json, sha256_text_normalized
from .provenance import Provenance
from .providers.base import (
    Generation,
    InvalidOutput,
    PolicyViolation,
    ProviderError,
    ProviderTimeout,
    QuotaExceeded,
    RunContext,
    StructuredProvider,
    Usage,
)
from .providers.router import generate_structured
from .security.redact import redact, sensitive_field

RUNNER = "tool:runner"
HOOKS = "tool:hooks"
STATUSES = ("ok", "invalid", "quota", "timeout", "blocked", "error")
_SUMMARY_LIMIT = 400
_VALUE_LIMIT = 80
_ERROR_LIMIT = 500


# --- agent calls -------------------------------------------------------------

def record_task(
    db: Database, *, project_id: str, role: str, provider: str, model: str, contract: str,
    prompt_sha256: str, input_sha256: str, status: str, run_ref: str,
    output: dict | None = None, error: str | None = None, mode: str = "fresh",
    cached_from: str | None = None, call_id: str | None = None, attempts: int = 1,
    cycle: str | None = None, attempt_no: int = 1, session_id: str | None = None,
    usage: Usage | None = None, duration_ms: int = 0,
) -> str:
    """Write the row of one agent call. Returns its id."""
    usage = usage or Usage()
    row = {
        "project_id": project_id, "role": role, "provider": provider, "model": model,
        "contract": contract, "prompt_sha256": prompt_sha256, "input_sha256": input_sha256,
        "mode": mode, "cached_from": cached_from, "status": status,
        "output_json": canonical_json(output) if output is not None else None,
        "output_sha256": sha256_json(output) if output is not None else None,
        "error": _clean(error, _ERROR_LIMIT) if error else None,
        "call_id": call_id, "attempts": attempts, "cycle": cycle, "attempt_no": attempt_no,
        "session_id": session_id, "tokens_in": usage.tokens_in, "tokens_out": usage.tokens_out,
        "usd": usage.usd, "duration_ms": max(0, int(duration_ms)),
    }
    prov = Provenance(RUNNER, f"dispatch:{contract}", run_ref=run_ref)
    return store.insert(db, "task", row, prov, audit_action=f"task:{status}")


def cached(
    db: Database, *, project_id: str, role: str, provider: str, model: str, contract: str,
    prompt_sha256: str, input_sha256: str,
) -> dict | None:
    """The latest fresh, successful call with this key, if its answer still holds.

    An answer whose stored text no longer matches its hash, or that no longer satisfies
    the contract (the contract may have changed since), is not reused.
    """
    row = db.one(
        "SELECT * FROM task WHERE project_id = ? AND role = ? AND provider = ? AND model = ? "
        "AND contract = ? AND prompt_sha256 = ? AND input_sha256 = ? "
        "AND mode = 'fresh' AND status = 'ok' ORDER BY id DESC LIMIT 1",
        (project_id, role, provider, model, contract, prompt_sha256, input_sha256))
    if row is None:
        return None
    if sha256_bytes(row["output_json"].encode("utf-8")) != row["output_sha256"]:
        return None
    try:
        data = contracts.validate(contract, json.loads(row["output_json"]))
    except (ValueError, contracts.ContractError):
        return None
    return {**row, "data": data}


def dispatch(
    ctx: RunContext, providers: list[StructuredProvider], prompt: str, contract: str, *,
    prompt_sha256: str, fresh: bool = False, cycle: str | None = None, attempt_no: int = 1,
    session_id: str | None = None, max_attempts: int = 2, timeout_s: int = 120,
) -> Generation:
    """Call an agent and record the call.

    `prompt_sha256` is the version of the prompt: the hash of the role's contract or
    template, without the input. With `fresh=False` a stored answer for the same key is
    returned without calling anything, and the reuse is itself recorded. Whatever
    happens, one row is written; an exception from the router is recorded and raised
    again unchanged.
    """
    if not providers:
        raise ProviderError("no provider configured")
    input_sha256 = sha256_text_normalized(prompt)
    key = {"project_id": ctx.project_id, "role": ctx.agent, "contract": contract,
           "prompt_sha256": prompt_sha256, "input_sha256": input_sha256}
    place = {"cycle": cycle, "attempt_no": attempt_no, "session_id": session_id,
             "run_ref": ctx.run_id}
    started = time.monotonic()

    if not fresh:
        for provider in providers:
            hit = cached(ctx.db, provider=provider.name, model=provider.model, **key)
            if hit is None:
                continue
            record_task(ctx.db, provider=provider.name, model=provider.model, status="ok",
                        output=hit["data"], mode="cached", cached_from=hit["id"],
                        call_id=hit["call_id"], attempts=0,
                        duration_ms=_elapsed_ms(started), **key, **place)
            ctx.emit("cached", provider=provider.name, task=hit["id"])
            return Generation(hit["data"], Usage(), provider.name, provider.model,
                              hit["call_id"] or "", 0)

    seen = len(ctx.events)
    try:
        out = generate_structured(ctx, providers, prompt, contract,
                                  max_attempts=max_attempts, timeout_s=timeout_s)
    except (ProviderError, ledger.BudgetExceeded) as error:
        invalid = sum(1 for event in ctx.events[seen:] if event["kind"] == "invalid_output")
        status = _status_of(error)
        # The router may have tried several providers before giving up; the row names the
        # first one, and the audit log has every attempt.
        record_task(ctx.db, provider=providers[0].name, model=providers[0].model,
                    status=status, error=f"{type(error).__name__}: {error}",
                    attempts=invalid + (0 if status in ("invalid", "blocked") else 1),
                    duration_ms=_elapsed_ms(started), **key, **place)
        raise
    billing = next((p.capabilities.billing for p in providers if p.name == out.provider), "")
    usage = out.usage if billing == "api" else Usage(out.usage.tokens_in, out.usage.tokens_out)
    record_task(ctx.db, provider=out.provider, model=out.model, status="ok", output=out.data,
                call_id=out.call_id, attempts=out.attempts, usage=usage,
                duration_ms=_elapsed_ms(started), **key, **place)
    return out


def attempts_in_cycle(db: Database, project_id: str, cycle: str) -> int:
    """How many fresh calls a cycle has made: the number to report beside its result."""
    row = db.one("SELECT COUNT(*) AS n FROM task WHERE project_id = ? AND cycle = ? "
                 "AND mode = 'fresh'", (project_id, cycle))
    return int(row["n"])


def _status_of(error: Exception) -> str:
    if isinstance(error, InvalidOutput):
        return "invalid"
    if isinstance(error, QuotaExceeded):
        return "quota"
    if isinstance(error, ProviderTimeout):
        return "timeout"
    if isinstance(error, (PolicyViolation, ledger.BudgetExceeded)):
        return "blocked"
    return "error"


def _elapsed_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


# --- tool calls --------------------------------------------------------------

def summarize_input(tool_input) -> tuple[str, str]:
    """A short, redacted description of a tool input, and the hash of the whole input.

    The summary is for a person reading the log; the hash tells two inputs apart. The
    whole input is never stored: it can carry text that must not be copied around.
    """
    try:
        digest = sha256_json(tool_input)
    except TypeError:
        digest = sha256_bytes(repr(tool_input).encode("utf-8"))
    if isinstance(tool_input, dict):
        parts = []
        for name, value in tool_input.items():
            shown = "[REDACTED]" if sensitive_field(str(name)) else _short(value)
            parts.append(f"{name}={shown}")
        text = "; ".join(parts)
    else:
        text = _short(tool_input, _SUMMARY_LIMIT)
    return _clean(text, _SUMMARY_LIMIT), digest


def record_tool_decision(
    db: Database, *, project_id: str, session_id: str, call_ref: str, role: str, tool: str,
    tool_input, decision: str, run_ref: str, rule: str | None = None, paths=(),
) -> str:
    """Write what was decided about a tool call, before it runs."""
    return _tool_row(db, project_id=project_id, session_id=session_id, call_ref=call_ref,
                     role=role, tool=tool, tool_input=tool_input, paths=paths, run_ref=run_ref,
                     phase="decision", decision=decision, rule=rule)


def record_tool_result(
    db: Database, *, project_id: str, session_id: str, call_ref: str, role: str, tool: str,
    tool_input, outcome: str, run_ref: str, duration_ms: int | None = None, paths=(),
) -> str:
    """Write how an allowed tool call ended."""
    return _tool_row(db, project_id=project_id, session_id=session_id, call_ref=call_ref,
                     role=role, tool=tool, tool_input=tool_input, paths=paths, run_ref=run_ref,
                     phase="result", outcome=outcome, duration_ms=duration_ms)


def _tool_row(db: Database, *, project_id, session_id, call_ref, role, tool, tool_input, paths,
              run_ref, phase, **fields) -> str:
    summary, digest = summarize_input(tool_input)
    row = {"project_id": project_id, "session_id": session_id, "call_ref": call_ref,
           "role": role, "phase": phase, "tool": tool, "input_summary": summary,
           "input_sha256": digest, "paths_json": sorted({str(path) for path in paths}),
           **fields}
    prov = Provenance(HOOKS, f"session:{session_id}", run_ref=run_ref)
    action = f"tool_call:{fields.get('decision') or fields.get('outcome')}"
    return store.insert(db, "tool_call", row, prov, audit_action=action)


def blocked_calls(db: Database, project_id: str, session_id: str | None = None) -> list[dict]:
    """Blocked attempts, by rule: how often each rule was tested by a session."""
    sql = ("SELECT rule, COUNT(*) AS n FROM tool_call WHERE project_id = ? "
           "AND decision = 'blocked'")
    params: list = [project_id]
    if session_id:
        sql += " AND session_id = ?"
        params.append(session_id)
    return db.query(sql + " GROUP BY rule ORDER BY n DESC, rule", params)


def _short(value, limit: int = _VALUE_LIMIT) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = canonical_json(value)
        except TypeError:
            text = repr(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _clean(text: str, limit: int) -> str:
    text = redact(" ".join(str(text).split()))[0]
    return text if len(text) <= limit else text[: limit - 3] + "..."
