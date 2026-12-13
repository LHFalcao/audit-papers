"""Provider interfaces.

Three interfaces, because the sources do not share one surface:
  1. structured generation   prompt -> output validated against a schema
  2. code agent              workspace, tools, diff and result
  3. executor                runs experiments (see auditpapers.executors)

They share the run id, the event stream, the budget and the data policy.
Each adapter declares its capabilities and raises the errors below.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ..db import Database


class ProviderError(RuntimeError):
    """Base class for provider failures."""


class QuotaExceeded(ProviderError):
    """Subscription or rate limit reached. The only error that may trigger a fallback."""


class ProviderTimeout(ProviderError):
    pass


class Cancelled(ProviderError):
    pass


class InvalidOutput(ProviderError):
    """The provider answered, but not with output that satisfies the contract."""


class PolicyViolation(ProviderError):
    """Sending this payload to this provider would break the data policy."""


@dataclass(frozen=True)
class Capabilities:
    structured_output: bool = True
    code_agent: bool = False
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
    """What every call carries, whichever provider answers it."""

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


@dataclass(frozen=True)
class CodeResult:
    diff: str
    files_changed: tuple[str, ...]
    summary: str
    usage: Usage


class StructuredProvider(Protocol):
    name: str
    model: str
    capabilities: Capabilities

    def generate(self, prompt: str, schema: dict, *, timeout_s: int) -> tuple[str, Usage]:
        """Return the raw text of the answer (expected to be JSON) and the usage."""
        ...


class CodeAgentProvider(Protocol):
    name: str
    model: str
    capabilities: Capabilities

    def run(self, task: str, workspace: Path, *, allowed_tools: tuple[str, ...], timeout_s: int) -> CodeResult:
        ...


@dataclass
class FakeProvider:
    """Scripted provider for tests: answers, or raises, in the order given."""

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
