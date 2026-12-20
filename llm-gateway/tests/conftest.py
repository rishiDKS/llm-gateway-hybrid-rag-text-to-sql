from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any, AsyncIterator, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import httpx
import pytest

from gateway.app import create_app
from gateway.budgets import InMemoryBudgetBackend
from gateway.cache import GatewayCache
from gateway.config import (
    ApiKeyConfig,
    CacheConfig,
    CircuitBreakerConfig,
    GatewayConfig,
    ProviderConfig,
    RetryConfig,
    RoutingConfig,
    SemanticCacheConfig,
    StorageConfig,
)
from gateway.core import GatewayService
from gateway.metrics import GatewayMetrics
from gateway.providers import BaseProvider, CompletionResult, ProviderError, StreamEvent
from gateway.storage import NullStore, RequestLog


class FakeProvider(BaseProvider):
    """Scripted provider for deterministic unit tests."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        content: str | Callable[[dict[str, Any]], str] | None = None,
        behaviors: list[Any] | None = None,
        default: str = "ok",
        stream_chunk_delay_s: float = 0.0,
    ) -> None:
        self.config = config
        self.name = config.name
        self.model = config.model
        self.content = content if content is not None else f"answer-from-{config.name}"
        self.behaviors = list(behaviors or [])
        self.default = default
        self.calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self.closed = False
        self.stream_chunk_delay_s = stream_chunk_delay_s

    def _next_behavior(self) -> Any:
        if self.behaviors:
            behavior = self.behaviors.pop(0)
            if behavior == "always_fail":
                self.behaviors.insert(0, behavior)
                return "503"
            return behavior
        return self.default

    def _error(self, behavior: str) -> ProviderError:
        if behavior == "503":
            return ProviderError(f"{self.name} 503", status_code=503, error_type="upstream_5xx", retryable=True, provider=self.name)
        if behavior == "500":
            return ProviderError(f"{self.name} 500", status_code=500, error_type="upstream_5xx", retryable=True, provider=self.name)
        if behavior == "429":
            return ProviderError(
                f"{self.name} 429",
                status_code=429,
                error_type="rate_limit",
                retryable=True,
                retry_after_s=0.0,
                provider=self.name,
            )
        if behavior == "timeout":
            return ProviderError(f"{self.name} timeout", error_type="timeout", retryable=True, provider=self.name)
        if behavior == "400":
            return ProviderError(f"{self.name} 400", status_code=400, error_type="invalid_request", retryable=False, provider=self.name)
        if behavior == "401":
            return ProviderError(f"{self.name} 401", status_code=401, error_type="upstream_auth", retryable=False, provider=self.name)
        raise AssertionError(f"unknown behavior {behavior!r}")

    def _render(self, payload: dict[str, Any]) -> str:
        if callable(self.content):
            return self.content(payload)
        return self.content

    async def chat(self, payload: dict[str, Any], *, timeout_s: float) -> CompletionResult:
        self.calls.append({"payload": payload, "timeout_s": timeout_s})
        behavior = self._next_behavior()
        if behavior != "ok":
            raise self._error(behavior)
        text = self._render(payload)
        return CompletionResult(
            content=text,
            model=self.model,
            provider=self.name,
            prompt_tokens=11,
            completion_tokens=7,
            finish_reason="stop",
            latency_ms=1.5,
        )

    async def stream_chat(self, payload: dict[str, Any], *, timeout_s: float) -> AsyncIterator[StreamEvent]:
        self.stream_calls.append({"payload": payload, "timeout_s": timeout_s})
        behavior = self._next_behavior()
        if behavior in {"503", "429", "500", "400", "401", "429", "timeout"}:
            raise self._error(behavior)
        if behavior == "stream_error_before":
            raise ProviderError(f"{self.name} broke before first token", error_type="upstream_stream_error", retryable=True, provider=self.name)
        text = self._render(payload)
        yield StreamEvent(role="assistant", content="")
        pieces = [text[i : i + 4] for i in range(0, len(text), 4)] or [""]
        for i, piece in enumerate(pieces):
            if self.stream_chunk_delay_s:
                await asyncio.sleep(self.stream_chunk_delay_s)
            if behavior == "stream_error_after" and i == 2:
                raise ProviderError(f"{self.name} broke mid-stream", error_type="upstream_stream_error", retryable=False, provider=self.name)
            yield StreamEvent(content=piece)
        yield StreamEvent(finish_reason="stop")
        yield StreamEvent(usage={"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18})

    async def aclose(self) -> None:
        self.closed = True


def provider_cfg(name: str, *, tier: str, inp: float, outp: float) -> ProviderConfig:
    return ProviderConfig(
        name=name,
        base_url=f"http://fake-{name}/v1",
        model=f"fake-{name}-model",
        tier=tier,
        input_cost_per_1m=inp,
        output_cost_per_1m=outp,
        timeout_s=5.0,
    )


def make_config(
    *,
    policy: str = "routed",
    cache_enabled: bool = False,
    semantic_enabled: bool = False,
    retry_attempts: int = 3,
    failure_threshold: int = 3,
    cooldown_s: float = 10.0,
    rpm: int = 600,
    budget: float = 25.0,
    strong_keywords: list[str] | None = None,
    strong_if_tokens: int = 90,
    escalate_json: bool = True,
    api_keys: list[ApiKeyConfig] | None = None,
) -> GatewayConfig:
    cfg = GatewayConfig(
        routing=RoutingConfig(
            policy=policy,
            strong_provider="strong",
            cheap_provider="cheap",
            strong_if_prompt_tokens_gte=strong_if_tokens,
            strong_keywords=strong_keywords
            if strong_keywords is not None
            else [r"\b(calculate|compute|solve)\b", r"\bhow (many|much|far|long|old)\b", r"\baltogether\b"],
            classification_keywords=[r"\bclassify\b", r"\bsentiment\b", r"\btopic\b"],
            escalate_on_invalid_json=escalate_json,
        ),
        fallback_order=["strong", "cheap"],
        providers=[
            provider_cfg("strong", tier="strong", inp=2.0, outp=8.0),
            provider_cfg("cheap", tier="cheap", inp=0.15, outp=0.60),
        ],
        retry=RetryConfig(max_attempts=retry_attempts, base_delay_s=0.001, max_delay_s=0.004),
        circuit_breaker=CircuitBreakerConfig(failure_threshold=failure_threshold, cooldown_s=cooldown_s, half_open_max_calls=1),
        cache=CacheConfig(
            enabled=cache_enabled,
            backend="memory",
            ttl_s=3600,
            max_entries=100,
            only_temperature_zero=True,
            semantic=SemanticCacheConfig(enabled=semantic_enabled, threshold=0.9, max_entries=100),
        ),
        storage=StorageConfig(backend="null"),
        api_keys=api_keys or [ApiKeyConfig(key="sk-test", id="test-key", rpm=rpm, daily_budget_usd=budget)],
    )
    return cfg


AUTH = {"Authorization": "Bearer sk-test"}


class Harness:
    def __init__(
        self,
        *,
        strong: FakeProvider | None = None,
        cheap: FakeProvider | None = None,
        cache: GatewayCache | None = None,
        budgets: InMemoryBudgetBackend | None = None,
        config: GatewayConfig | None = None,
        store=None,
    ) -> None:
        self.config = config or make_config()
        self.strong = strong or FakeProvider(self.config.provider("strong"), default="ok")
        self.cheap = cheap or FakeProvider(self.config.provider("cheap"), default="ok")
        # Reset content helpers: default content includes provider name.
        if strong is None:
            self.strong.content = "answer-from-strong"
        if cheap is None:
            self.cheap.content = "answer-from-cheap"
        self.store = store if store is not None else NullStore()
        self.metrics = GatewayMetrics()
        self.service = GatewayService(
            self.config,
            providers={"strong": self.strong, "cheap": self.cheap},
            store=self.store,
            cache=cache,
            metrics=self.metrics,
        )
        self.budgets = budgets or InMemoryBudgetBackend()
        self.app = create_app(self.config, service=self.service, budgets_backend=self.budgets)

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://gateway")

    async def aclose(self) -> None:
        await self.service.aclose()


def chat_body(content: str = "Classify the sentiment of: I liked it.", **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "auto",
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": 32,
    }
    body.update(extra)
    return body


@pytest.fixture
async def harness():
    h = Harness()
    try:
        yield h
    finally:
        await h.aclose()
