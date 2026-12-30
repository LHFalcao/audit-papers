"""Adapter for an API gateway: a model reached over HTTP and billed per call.

STATUS: the gateway adapter was never executed against a real gateway, and no command of the
program builds it. It follows the shape of an OpenAI-compatible /v1/chat/completions endpoint
(for example LiteLLM) and is tested with a stand-in for the opener and with a local server.

Two rules hold for it:

1. The key is sent only to an address that was checked: https, or http on this machine. The
   address is parsed, because a name that only begins with "localhost" is another host.
2. No redirect is followed (http_open.py): it would carry the key to an address that was
   not checked.

The answer comes back as text and is validated by the router (router.py), as the answers of the
CLI adapters (cli_adapters.py) are.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from ..http_open import open_without_redirect
from .base import Capabilities, ProviderError, ProviderTimeout, QuotaExceeded, Usage
from .cli_adapters import whole_count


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
        billing="api", family="other", accepts_private_data=False, auth_context="gateway api key"))

    def generate(self, prompt: str, schema: dict, *, timeout_s: int) -> tuple[str, Usage]:
        base, key = os.environ.get(self.base_url_env), os.environ.get(self.api_key_env)
        if not base or not key:
            raise ProviderError(
                f"{self.base_url_env} and {self.api_key_env} must be set outside the repository")
        # The address is parsed: a name that only begins with "localhost" is another host, and the
        # key would go to it in clear.
        try:
            where = urllib.parse.urlsplit(base)
            host = where.hostname
        except ValueError:
            where, host = None, None
        local = where is not None and where.scheme == "http" and host in ("localhost", "127.0.0.1", "::1")
        if where is None or not host or not (where.scheme == "https" or local):
            raise ProviderError("the gateway must be reached over https or on localhost")
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": schema.get("title", "output"),
                                                "schema": schema}},
        }).encode("utf-8")
        request = urllib.request.Request(
            base.rstrip("/") + "/v1/chat/completions", data=body, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        try:
            # No redirect is followed: it would carry the key to an address that was not checked above.
            with open_without_redirect(request, timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            if error.code == 429:
                raise QuotaExceeded("gateway: rate limit or quota reached") from error
            raise ProviderError(f"gateway answered {error.code}") from error
        except TimeoutError as error:
            raise ProviderTimeout(f"gateway did not answer in {timeout_s}s") from error
        except urllib.error.URLError as error:
            if isinstance(error.reason, TimeoutError):
                raise ProviderTimeout(f"gateway did not answer in {timeout_s}s") from error
            raise ProviderError(f"gateway unreachable: {error.reason}") from error
        except ValueError as error:
            raise ProviderError("gateway answered something that is not JSON") from error
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ProviderError("gateway answered without a message") from error
        # A gateway that words its counts otherwise still answered: the answer is kept, the count is none.
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        tokens_in = whole_count(usage.get("prompt_tokens"))
        tokens_out = whole_count(usage.get("completion_tokens"))
        cost = tokens_in / 1000 * self.usd_per_1k_in + tokens_out / 1000 * self.usd_per_1k_out
        return content, Usage(tokens_in, tokens_out, cost)
