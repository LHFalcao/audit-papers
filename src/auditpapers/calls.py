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

import contextlib
import json
import time

from . import callguard, contracts, ledger, store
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
from .tool_log import (
    HOOKS,
    _clean,
    blocked_calls,
    record_tool_decision,
    record_tool_result,
    summarize_input,
)

# The tool-call half lives in tool_log.py, which the session hook can import cheaply. It
# stays reachable from here, where the rest of the code looks for it.
__all__ = ["HOOKS", "RUNNER", "STATUSES", "attempts_in_cycle", "blocked_calls", "cached",
           "dispatch", "record_task", "record_tool_decision", "record_tool_result",
           "summarize_input"]

RUNNER = "tool:runner"
STATUSES = ("ok", "invalid", "quota", "timeout", "blocked", "error")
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
    input_sha256: str | None = None,
) -> Generation:
    """Call an agent and record the call.

    `prompt_sha256` is the version of the prompt: the hash of the role's contract or
    template, without the input. With `fresh=False` a stored answer for the same key is
    returned without calling anything, and the reuse is itself recorded. A fresh call
    is first checked against the outer locks (callguard.py) and refused, with a row, when
    one is reached. However the call ends, one row is written: an exception from the
    router, of any kind, is recorded and raised again unchanged, and an answer that cannot
    be recorded leaves an 'error' row without it, and its exception is raised again too.
    Only when the database itself refuses the row is there none; the call's own error is
    then still the one raised.
    `input_sha256` identifies the input; it defaults to the hash of the
    prompt, and a caller whose prompt carries something random (the boundary around
    untrusted text) gives the hash of the inputs themselves.
    """
    if not providers:
        raise ProviderError("no provider configured")
    input_sha256 = input_sha256 or sha256_text_normalized(prompt)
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

    # The outer lock: the same failing call, the calls of this run, the tokens of the day.
    # A chain with a subscription anywhere in it is held by the tokens: when they are spent,
    # the call stops instead of moving on to the paid provider.
    kinds = [provider.capabilities.billing for provider in providers]
    billing = "subscription" if "subscription" in kinds else kinds[0]
    try:
        callguard.check(ctx.db, run_ref=ctx.run_id, billing=billing, limits=ctx.call_limits, **key)
    except callguard.CallLimitReached as error:
        if not callguard.already_refused(ctx.db, run_ref=ctx.run_id, **key):
            record_task(ctx.db, provider=providers[0].name, model=providers[0].model,
                        status="blocked", error=f"{type(error).__name__}: {error}", attempts=0,
                        duration_ms=_elapsed_ms(started), **key, **place)
        ctx.emit("call_limit", reason=str(error))
        raise

    seen = len(ctx.events)
    try:
        out = generate_structured(ctx, providers, prompt, contract,
                                  max_attempts=max_attempts, timeout_s=timeout_s)
    except BaseException as error:
        # Every way of failing leaves its row, an unexpected one too (an adapter that breaks
        # on an answer it did not foresee) and an interruption (the call was sent and may have
        # been answered and counted by the provider): the error is recorded and raised again unchanged.
        invalid = sum(1 for event in ctx.events[seen:] if event["kind"] == "invalid_output")
        status = _status_of(error)
        # The router may have tried several providers before giving up; the row names the
        # first one, and the audit log has every attempt. If the row cannot be written (the
        # database itself failed), the call's own error is still the one raised: the caller
        # acts on it (a quota stops a batch, an invalid answer stalls a step).
        with contextlib.suppress(Exception):
            record_task(ctx.db, provider=providers[0].name, model=providers[0].model,
                        status=status, error=f"{type(error).__name__}: {error}",
                        attempts=invalid + (0 if status in ("invalid", "blocked") else 1),
                        duration_ms=_elapsed_ms(started), **key, **place)
        raise
    billing = next((p.capabilities.billing for p in providers if p.name == out.provider), "")
    usage = out.usage if billing == "api" else Usage(out.usage.tokens_in, out.usage.tokens_out)
    try:
        record_task(ctx.db, provider=out.provider, model=out.model, status="ok", output=out.data,
                    call_id=out.call_id, attempts=out.attempts, usage=usage,
                    duration_ms=_elapsed_ms(started), **key, **place)
    except Exception as error:
        # The answer could not be recorded: the call is recorded as an error, without the
        # answer, and the error is raised again unchanged. If even that row cannot be
        # written (the database itself failed), the first error is still the one raised.
        with contextlib.suppress(Exception):
            record_task(ctx.db, provider=out.provider, model=out.model, status="error",
                        error=f"{type(error).__name__}: {error}", call_id=out.call_id,
                        attempts=out.attempts, usage=usage, duration_ms=_elapsed_ms(started),
                        **key, **place)
        raise
    return out


def attempts_in_cycle(db: Database, project_id: str, cycle: str) -> int:
    """How many fresh calls a cycle has made: the number to report beside its result."""
    row = db.one("SELECT COUNT(*) AS n FROM task WHERE project_id = ? AND cycle = ? "
                 "AND mode = 'fresh'", (project_id, cycle))
    return int(row["n"])


def _status_of(error: BaseException) -> str:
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
