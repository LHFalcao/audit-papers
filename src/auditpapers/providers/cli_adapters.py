"""Adapters for the two subscription CLIs and the API gateway.

STATUS: NOT VERIFIED. None of these three adapters was executed in the session
that created them (no CLI, no network, no credentials there). The command
lines follow the public documentation as the author remembered it and must be
checked against the current docs before use:
  Claude Code, non-interactive: `claude -p ... --output-format json`
  Codex, non-interactive:       `codex exec ...`  (https://learn.chatgpt.com/docs/non-interactive-mode)
  Gateway:                      an OpenAI-compatible /v1/chat/completions endpoint (for example LiteLLM)

The shared rules (budget, data policy, fallback, validation, audit) live in
router.py and are tested there with scripted providers. What remains to be
verified here is only the translation to and from each backend.
"""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404 - fixed argv, no shell
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .base import Capabilities, ProviderError, ProviderTimeout, QuotaExceeded, Usage

_QUOTA_HINTS = ("usage limit", "rate limit", "quota", "too many requests", "limit reached")


def _run(argv: list[str], *, timeout_s: int, cwd: str | None = None, stdin: str | None = None) -> str:
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, cwd=cwd,  # nosec B603
                              input=stdin, check=False)
    except subprocess.TimeoutExpired as error:
        raise ProviderTimeout(f"{argv[0]} did not answer in {timeout_s}s") from error
    except OSError as error:
        raise ProviderError(f"could not start {argv[0]}: {error}") from error
    text = (done.stdout or "") + (done.stderr or "")
    if done.returncode != 0:
        if any(hint in text.lower() for hint in _QUOTA_HINTS):
            raise QuotaExceeded(f"{argv[0]}: quota reached")
        raise ProviderError(f"{argv[0]} exited with {done.returncode}: {text.strip()[:300]}")
    return done.stdout


@dataclass
class ClaudeCodeProvider:
    """Claude Code in non-interactive (print) mode. Billed to the subscription."""

    name: str = "claude-code"
    model: str = "default"
    executable: str = "claude"
    argv_prefix: list = field(default_factory=list)   # e.g. a sandbox launcher
    capabilities: Capabilities = field(default_factory=lambda: Capabilities(
        structured_output=True, code_agent=True, billing="subscription", family="anthropic",
        accepts_private_data=False, auth_context="claude subscription login"))

    def generate(self, prompt: str, schema: dict, *, timeout_s: int) -> tuple[str, Usage]:
        full = f"{prompt}\n\nAnswer with one JSON object that satisfies this JSON Schema, and nothing else:\n{json.dumps(schema)}"
        out = _run([*self.argv_prefix, self.executable, "-p", full, "--output-format", "json"], timeout_s=timeout_s)
        try:
            envelope = json.loads(out)
        except json.JSONDecodeError as error:
            raise ProviderError("claude: output was not the expected JSON envelope") from error
        usage = envelope.get("usage") or {}
        return str(envelope.get("result", "")), Usage(int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0)))


@dataclass
class CodexProvider:
    """Codex in non-interactive mode. Billed to the subscription."""

    name: str = "codex"
    model: str = "default"
    executable: str = "codex"
    argv_prefix: list = field(default_factory=list)
    capabilities: Capabilities = field(default_factory=lambda: Capabilities(
        structured_output=True, code_agent=True, billing="subscription", family="openai",
        # Set to True only after both training options are switched off in the account,
        # and record that decision in the project notes.
        accepts_private_data=False, auth_context="codex subscription login"))

    def generate(self, prompt: str, schema: dict, *, timeout_s: int) -> tuple[str, Usage]:
        full = f"{prompt}\n\nAnswer with one JSON object that satisfies this JSON Schema, and nothing else:\n{json.dumps(schema)}"
        return _run([*self.argv_prefix, self.executable, "exec", full], timeout_s=timeout_s), Usage()


@dataclass
class GatewayProvider:
    """OpenAI-compatible gateway (for example LiteLLM). Billed per call."""

    model: str
    name: str = "gateway"
    base_url_env: str = "LITELLM_BASE_URL"
    api_key_env: str = "LITELLM_API_KEY"
    usd_per_1k_in: float = 0.0
    usd_per_1k_out: float = 0.0
    capabilities: Capabilities = field(default_factory=lambda: Capabilities(
        structured_output=True, code_agent=False, billing="api", family="other",
        accepts_private_data=False, auth_context="gateway api key"))

    def generate(self, prompt: str, schema: dict, *, timeout_s: int) -> tuple[str, Usage]:
        base, key = os.environ.get(self.base_url_env), os.environ.get(self.api_key_env)
        if not base or not key:
            raise ProviderError(f"{self.base_url_env} and {self.api_key_env} must be set outside the repository")
        if not base.startswith(("https://", "http://127.0.0.1", "http://localhost")):
            raise ProviderError("the gateway must be reached over https or on localhost")
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": schema.get("title", "output"), "schema": schema}},
        }).encode("utf-8")
        request = urllib.request.Request(
            base.rstrip("/") + "/v1/chat/completions", data=body, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:  # nosec B310
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            if error.code == 429:
                raise QuotaExceeded("gateway: rate limit or quota reached") from error
            raise ProviderError(f"gateway answered {error.code}") from error
        except TimeoutError as error:
            raise ProviderTimeout(f"gateway did not answer in {timeout_s}s") from error
        except urllib.error.URLError as error:
            raise ProviderError(f"gateway unreachable: {error.reason}") from error
        usage = payload.get("usage") or {}
        tokens_in, tokens_out = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        cost = tokens_in / 1000 * self.usd_per_1k_in + tokens_out / 1000 * self.usd_per_1k_out
        return payload["choices"][0]["message"]["content"], Usage(tokens_in, tokens_out, cost)
