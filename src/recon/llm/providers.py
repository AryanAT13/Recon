"""Hosted model providers behind one call shape: a prompt and a JSON schema in, JSON text out."""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from google import genai
from google.genai import errors, types

from recon.config import ProviderName, RetryPolicy


@dataclass(frozen=True)
class Request:
    system: str
    prompt: str
    schema: dict[str, Any]
    temperature: float
    max_output_tokens: int
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int


class ProviderError(Exception):
    """Transient failure (timeout, 5xx); worth retrying."""


class RateLimited(ProviderError):
    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class QuotaExhausted(Exception):
    """Daily allowance used up; switch provider instead of waiting."""


class ProviderRejected(Exception):
    """Bad request, credentials or model; retrying will not help."""


class Provider(Protocol):
    name: ProviderName

    def complete(self, model: str, request: Request) -> Completion: ...


def _seconds(text: str) -> float | None:
    match = re.search(r'"?retryDelay"?\s*:\s*"?([\d.]+)s', text)
    return float(match.group(1)) if match else None


def classify_gemini(exc: errors.APIError) -> Exception:
    detail = f"{exc.message} {json.dumps(exc.details, default=str)}"
    if exc.code == 429:
        if "PerDay" in detail:
            return QuotaExhausted(f"gemini daily quota: {exc.message}")
        return RateLimited(f"gemini rate limited: {exc.message}", _seconds(detail))
    if exc.code >= 500 or exc.code == 408:
        return ProviderError(f"gemini {exc.code}: {exc.message}")
    return ProviderRejected(f"gemini {exc.code}: {exc.message}")


class GeminiProvider:
    name: ProviderName = "gemini"

    def __init__(self, api_key: str, timeout_s: float) -> None:
        options = types.HttpOptions(timeout=int(timeout_s * 1000))
        self._client = genai.Client(api_key=api_key, http_options=options)

    def complete(self, model: str, request: Request) -> Completion:
        config = types.GenerateContentConfig(
            system_instruction=request.system,
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
            response_mime_type="application/json",
            response_json_schema=request.schema,
        )
        try:
            response = self._client.models.generate_content(
                model=model, contents=request.prompt, config=config
            )
        except errors.APIError as exc:
            raise classify_gemini(exc) from exc
        except httpx.TransportError as exc:
            raise ProviderError(f"gemini transport: {exc}") from exc
        usage = response.usage_metadata
        return Completion(
            text=response.text or "",
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=(usage.candidates_token_count or 0) if usage else 0,
        )


class OpenAICompatProvider:
    """Any OpenAI-style /chat/completions endpoint; used for Cloudflare Workers AI."""

    def __init__(
        self,
        name: ProviderName,
        base_url: str,
        api_key: str,
        timeout_s: float,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name = name
        self._http = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_s,
            transport=transport,
        )

    def complete(self, model: str, request: Request) -> Completion:
        body = {
            "model": model,
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.prompt},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": request.schema},
            },
        } | request.options
        try:
            response = self._http.post("/chat/completions", json=body)
        except httpx.TransportError as exc:
            raise ProviderError(f"{self.name} transport: {exc}") from exc
        text = response.text
        if "daily free allocation" in text.lower() or '"code": 4006' in text:
            raise QuotaExhausted(f"{self.name} daily quota: {text[:300]}")
        if response.status_code == 429:
            retry_after = response.headers.get("retry-after")
            raise RateLimited(
                f"{self.name} rate limited", float(retry_after) if retry_after else None
            )
        if response.status_code >= 500:
            raise ProviderError(f"{self.name} {response.status_code}: {text[:300]}")
        if response.status_code >= 400:
            raise ProviderRejected(f"{self.name} {response.status_code}: {text[:300]}")
        data = response.json()
        usage = data.get("usage") or {}
        return Completion(
            text=data["choices"][0]["message"].get("content") or "",
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )


def build_provider(name: ProviderName, retry: RetryPolicy) -> Provider:
    """Credentials come from the environment (.env is loaded by the CLI)."""
    try:
        if name == "gemini":
            return GeminiProvider(os.environ["GEMINI_API_KEY"], retry.timeout_s)
        account = os.environ["CLOUDFLARE_ACCOUNT_ID"]
        return OpenAICompatProvider(
            name,
            f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1",
            os.environ["CLOUDFLARE_API_TOKEN"],
            retry.timeout_s,
        )
    except KeyError as exc:
        raise ProviderRejected(f"{name}: missing credential {exc.args[0]}") from exc
