"""Picks a provider, paces and retries live calls, fails over to the backup, and meters usage."""

import random
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from recon.config import ModelConfig, ModelProfile, ProviderName
from recon.llm.cassette import Cassette, CassetteMiss, Mode
from recon.llm.providers import (
    Completion,
    Provider,
    ProviderError,
    ProviderRejected,
    QuotaExhausted,
    RateLimited,
    Request,
    build_provider,
)


class BudgetExhausted(Exception):
    pass


class ModelUnavailable(Exception):
    pass


@dataclass
class Meter:
    """Checked before every live call; the orchestrator sets the limits per cycle."""

    max_calls: int | None = None
    max_cost_usd: float | None = None
    calls: int = 0
    cost_usd: float = 0.0

    def check(self) -> None:
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise BudgetExhausted(f"model call budget of {self.max_calls} spent")
        if self.max_cost_usd is not None and self.cost_usd >= self.max_cost_usd:
            raise BudgetExhausted(f"model cost budget of ${self.max_cost_usd} spent")


@dataclass(frozen=True)
class Reply:
    text: str
    profile: str
    provider: str
    model: str
    source: Literal["live", "cassette"]
    latency_s: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    attempts: int
    failover: bool


@dataclass
class ModelRouter:
    config: ModelConfig
    cassette: Cassette
    meter: Meter = field(default_factory=Meter)
    providers: dict[str, Provider] = field(default_factory=dict)
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    factory: Callable[[ProviderName], Provider] | None = None
    _last_call: dict[str, float] = field(default_factory=dict)
    _exhausted: set[str] = field(default_factory=set)

    def _provider(self, name: ProviderName) -> Provider:
        if name not in self.providers:
            build = self.factory or (lambda n: build_provider(n, self.config.retry))
            self.providers[name] = build(name)
        return self.providers[name]

    def profile_order(self) -> list[str]:
        names = [self.config.primary, self.config.backup]
        return [n for n in names if n is not None and n not in self._exhausted]

    def generate(self, system: str, prompt: str, schema: Mapping[str, Any]) -> Reply:
        """Replays spend the budget and repeat recorded outages, so a rerun takes the same path."""
        self.meter.check()
        errors: list[str] = []
        first_key: str | None = None
        for index, name in enumerate(self.profile_order()):
            profile = self.config.profiles[name]
            request = Request(
                system,
                prompt,
                dict(schema),
                profile.temperature,
                profile.max_output_tokens,
                dict(profile.options),
            )
            key = Cassette.key(profile.provider, profile.model, request)
            first_key = first_key or key
            if saved := self.cassette.lookup(key):
                if "unavailable" in saved:
                    raise ModelUnavailable(saved["unavailable"])
                self.meter.calls += 1
                self.meter.cost_usd += saved["cost_usd"]
                payload: dict[str, Any] = {**saved, "source": "cassette", "failover": index > 0}
                return Reply(**payload)
            if self.cassette.mode == "replay":
                continue
            try:
                completion, attempts, latency = self._call(profile, request)
            except QuotaExhausted as exc:
                self._exhausted.add(name)
                errors.append(str(exc))
                continue
            except (ProviderError, ProviderRejected) as exc:
                errors.append(str(exc))
                continue
            cost = (
                completion.input_tokens * profile.usd_per_m_input
                + completion.output_tokens * profile.usd_per_m_output
            ) / 1e6
            self.meter.calls += 1
            self.meter.cost_usd += cost
            reply = Reply(
                text=completion.text,
                profile=name,
                provider=profile.provider,
                model=profile.model,
                source="live",
                latency_s=round(latency, 3),
                input_tokens=completion.input_tokens,
                output_tokens=completion.output_tokens,
                cost_usd=cost,
                attempts=attempts,
                failover=index > 0,
            )
            self.cassette.store(key, {k: v for k, v in reply.__dict__.items() if k != "source"})
            return reply
        if self.cassette.mode == "replay":
            raise CassetteMiss("no recorded response for this request; re-record the cassette")
        message = "; ".join(errors) or "no model profile available"
        if first_key is not None:
            self.cassette.store(first_key, {"unavailable": message})
        raise ModelUnavailable(message)

    def _call(self, profile: ModelProfile, request: Request) -> tuple[Completion, int, float]:
        policy = self.config.retry
        provider = self._provider(profile.provider)
        for attempt in range(1, policy.max_attempts + 1):
            self._pace(profile.provider)
            started = self.clock()
            try:
                return provider.complete(profile.model, request), attempt, self.clock() - started
            except ProviderError as exc:
                if attempt == policy.max_attempts:
                    raise
                backoff = min(policy.max_delay_s, policy.base_delay_s * 2 ** (attempt - 1))
                wait = exc.retry_after if isinstance(exc, RateLimited) else None
                self.sleep(min(policy.max_delay_s, wait or backoff * (0.5 + random.random() / 2)))
        raise AssertionError("unreachable")

    def _pace(self, provider: ProviderName) -> None:
        interval = self.config.min_interval_s.get(provider, 0.0)
        if provider in self._last_call:
            wait = self._last_call[provider] + interval - self.clock()
            if wait > 0:
                self.sleep(wait)
        self._last_call[provider] = self.clock()


def build_router(config: ModelConfig, cassette_dir: Path | None, mode: Mode) -> ModelRouter:
    return ModelRouter(config, Cassette(cassette_dir, mode))
