"""One entry point for structured generation, whichever provider answers.

Rules enforced here, the same for every backend:
  - the data policy is checked before anything is sent; private data only goes
    to providers that declared they may receive it;
  - every call is authorized against the budget for its own billing kind, so a
    fallback from a subscription to a paid API is a new authorization and
    fails loudly when no API budget exists. A second attempt is authorized
    again, after what the first one cost;
  - only a quota error triggers a fallback, and every fallback is an event and
    an audit entry. Timeouts, cancellations and invalid output are reported,
    never papered over by switching provider;
  - the output is parsed and validated against the contract; invalid output is
    retried on the same provider a bounded number of times. An answer that is not
    text, or that only Python reads as JSON (NaN, Infinity, a number too large for a
    float, half of a surrogate pair), is invalid output too: the record could not
    hash it;
  - the destination and the authentication context of every send are recorded;
  - what is kept of an invalid answer (the contract's error quotes it) is redacted before
    it is cut: cut first, a key would keep its start (security/redact.py).

STATUS: tested with scripted providers (tests/test_agents.py, tests/test_calls.py).
"""

from __future__ import annotations

import json

from .. import audit, contracts, ledger
from ..hashing import sha256_json
from ..ids import new_id
from ..provenance import Provenance
from ..security.redact import redact_and_cut
from .base import (
    Generation,
    InvalidOutput,
    PolicyViolation,
    ProviderError,
    QuotaExceeded,
    RunContext,
    StructuredProvider,
)


def _not_json(word: str):
    raise ValueError(f"{word} is not a JSON number")


def _extract_json(raw) -> dict:
    """Parse the answer. Tolerates a code fence around the JSON, nothing more.

    What the record of the call could not hash is refused here, as an invalid answer: an
    answer that is not text (a gateway answers None when the model refuses), NaN and
    Infinity, a number too large for a float (Python reads it as infinity), and a string
    that cannot be written as UTF-8.
    """
    if not isinstance(raw, str):
        raise ValueError(f"the answer is not text but {type(raw).__name__}")  # noqa: TRY004 - an invalid answer
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    value = json.loads(text, parse_constant=_not_json)
    if not isinstance(value, dict):
        raise ValueError("answer is not a JSON object")  # noqa: TRY004 - invalid JSON payload content
    sha256_json(value)    # raises ValueError for what canonical JSON cannot carry
    return value


def generate_structured(
    ctx: RunContext,
    providers: list[StructuredProvider],
    prompt: str,
    contract: str,
    *,
    max_attempts: int = 2,
    timeout_s: int = 120,
) -> Generation:
    if not providers:
        raise ProviderError("no provider configured")
    schema = contracts.schema(contract)
    prov = Provenance(ctx.agent, f"prompt:{contract}", run_ref=ctx.run_id)
    last_quota: QuotaExceeded | None = None
    for position, provider in enumerate(providers):
        caps = provider.capabilities
        if ctx.data_classification == "private" and not caps.accepts_private_data:
            ctx.emit("policy_block", provider=provider.name)
            audit.append(ctx.db, actor=ctx.agent, action="provider:policy_block", subject_type="provider",
                         subject_id=provider.name, project_id=ctx.project_id,
                         details={"classification": ctx.data_classification, "run_id": ctx.run_id})
            if position == len(providers) - 1 or last_quota is None:
                raise PolicyViolation(
                    f"private data may not be sent to '{provider.name}': it did not declare a no-training guarantee"
                )
            continue
        if len(prompt) > caps.max_prompt_chars:
            raise ProviderError(f"prompt exceeds the limit of '{provider.name}'")
        # A new provider is a new authorization. Raises BudgetExceeded when it does not fit.
        ledger.authorize(ctx.db, project_id=ctx.project_id, billing=caps.billing, estimated_usd=ctx.estimated_usd)
        if position > 0:
            ctx.emit("fallback", to=provider.name, billing=caps.billing)
            audit.append(ctx.db, actor=ctx.agent, action="provider:fallback", subject_type="provider",
                         subject_id=provider.name, project_id=ctx.project_id,
                         details={"reason": "quota", "billing": caps.billing, "run_id": ctx.run_id})
        errors: list[str] = []
        try:
            for attempt in range(1, max_attempts + 1):
                if attempt > 1:
                    ledger.authorize(ctx.db, project_id=ctx.project_id, billing=caps.billing,
                                     estimated_usd=ctx.estimated_usd)
                call_id = new_id("call")
                audit.append(ctx.db, actor=ctx.agent, action="provider:send", subject_type="provider",
                             subject_id=provider.name, project_id=ctx.project_id,
                             details={"call_id": call_id, "model": provider.model, "billing": caps.billing,
                                      "auth_context": caps.auth_context, "contract": contract,
                                      "classification": ctx.data_classification, "prompt_chars": len(prompt),
                                      "run_id": ctx.run_id})
                raw, usage = provider.generate(prompt, schema, timeout_s=timeout_s)
                ledger.record(ctx.db, agent=ctx.agent, provider=provider.name, model=provider.model,
                              billing=caps.billing, call_id=call_id, prov=prov, project_id=ctx.project_id,
                              run_id=ctx.run_id, tokens_in=usage.tokens_in, tokens_out=usage.tokens_out,
                              usd=usage.usd if caps.billing == "api" else 0.0)
                try:
                    data = contracts.validate(contract, _extract_json(raw))
                except (ValueError, contracts.ContractError) as error:
                    errors.append(redact_and_cut(str(error), 200))
                    ctx.emit("invalid_output", provider=provider.name, attempt=attempt)
                    continue
                ctx.emit("generated", provider=provider.name, attempt=attempt)
                return Generation(data, usage, provider.name, provider.model, call_id, attempt)
            raise InvalidOutput(f"'{provider.name}' produced no valid '{contract}' in {max_attempts} attempts: {errors}")
        except QuotaExceeded as error:
            last_quota = error
            ctx.emit("quota", provider=provider.name)
            continue
    raise last_quota or ProviderError("no provider could answer")
