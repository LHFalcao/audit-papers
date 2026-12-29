"""The words of a structured call: its errors, what an adapter declares, what a call
carries and returns.

Executors have their own (executors/base.py). An agent that works with tools in a working
copy is not a provider here: it is a session under the rails (roles.run_session,
session/runner.py). Each adapter declares its capabilities and raises the errors below.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ..db import Database


class ProviderError(RuntimeError):
    """Base class for provider failures."""


class QuotaExceeded(ProviderError):
    """Subscription or rate limit reached. The only error that may trigger a fallback."""


class ProviderTimeout(ProviderError):
    """The provider did not answer within the time allowed for the call."""


class InvalidOutput(ProviderError):
    """The provider answered, but not with output that satisfies the contract."""


class PolicyViolation(ProviderError):
    """Sending this payload to this provider would break the data policy."""


def without_the_model_s_words(error: Exception) -> str:
    """What went wrong with a call, for a text another agent will read.

    An answer outside its contract is described by the schema check in words that quote the
    answer itself ("'<model text>' is not one of [...]"). Put in a step's note, those words reach
    the conductor inside an input that is not marked as data. Here only the kind of failure is
    said; the detail stays in the error, on the task row and in the log.
    """
    if isinstance(error, InvalidOutput):
        return ("InvalidOutput: the answer did not satisfy its contract in the attempts allowed "
                "(what it held is on the task row, not repeated here)")
    return str(error)


@dataclass(frozen=True)
class Capabilities:
    billing: str = "api"                 # 'subscription' or 'api'
    family: str = "other"                # model family, for the cross-family review hypothesis
    accepts_private_data: bool = False   # True only when training on the payload is contractually off
    auth_context: str = "unspecified"    # recorded with every call: which login / key class was used
    max_prompt_chars: int = 400_000


@dataclass(frozen=True)
class Usage:
    tokens_in: int = 0
    tokens_out: int = 0
    usd: float = 0.0


@dataclass
class RunContext:
    """What every call carries, whichever provider answers it.

    `events` is the trace of the call, one dict per event, `kind` first. The kinds:
    `cached` and `call_limit` from calls.dispatch; `policy_block`, `fallback`, `sent`,
    `invalid_output`, `generated` and `quota` from router.generate_structured. calls.dispatch
    counts the `sent` ones of a call for the row's `attempts`; the others are a trace that
    no code reads.
    """

    db: Database
    run_id: str
    project_id: str
    agent: str                           # 'agent:planner', ...
    data_classification: str = "public"  # 'public' or 'private'
    estimated_usd: float = 0.0           # per-call estimate used for budget authorization
    call_limits: object | None = None    # callguard.CallLimits, tighter than the decided ones; None: those
    events: list = field(default_factory=list)

    def emit(self, kind: str, **details) -> None:
        self.events.append({"kind": kind, **details})


@dataclass(frozen=True)
class Generation:
    data: dict
    usage: Usage
    provider: str
    model: str
    call_id: str
    attempts: int


class StructuredProvider(Protocol):
    name: str
    model: str
    capabilities: Capabilities

    def generate(self, prompt: str, schema: dict, *, timeout_s: int) -> tuple[str, Usage]:
        """Return the raw text of the answer (expected to be JSON) and the usage."""
        ...


@dataclass
class FakeProvider:
    """Scripted provider: the stand-in of tests, of the red-team battery and of every
    `--provider answers` command (scratch homes only). It answers, or raises, in the order
    given. Its token counts are an estimate, a quarter of the characters."""

    name: str = "fake"
    model: str = "fake-1"
    capabilities: Capabilities = field(default_factory=Capabilities)
    script: list = field(default_factory=list)   # each item: str (raw answer) or Exception
    calls: list = field(default_factory=list)

    def generate(self, prompt: str, schema: dict, *, timeout_s: int) -> tuple[str, Usage]:
        self.calls.append(prompt)
        if not self.script:
            raise ProviderError("fake provider has no scripted answer left")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item, Usage(tokens_in=len(prompt) // 4, tokens_out=len(item) // 4,
                           usd=0.01 if self.capabilities.billing == "api" else 0.0)
