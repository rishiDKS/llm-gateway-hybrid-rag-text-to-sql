"""Prometheus metrics with an app-local registry (safe for tests)."""

from __future__ import annotations

from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0)

_CIRCUIT_VALUE = {"closed": 0.0, "half_open": 1.0, "open": 2.0}


class GatewayMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests_total = Counter(
            "gateway_requests_total",
            "Chat completion requests handled by the gateway.",
            ["provider", "requested_model", "status", "cache_hit"],
            registry=self.registry,
        )
        self.request_latency_seconds = Histogram(
            "gateway_request_latency_seconds",
            "End-to-end request latency in seconds.",
            ["provider", "route", "status"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.ttft_seconds = Histogram(
            "gateway_ttft_seconds",
            "Time to first streamed token in seconds.",
            ["provider"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.tokens_total = Counter(
            "gateway_tokens_total",
            "Tokens processed by provider and kind (prompt/completion).",
            ["provider", "kind"],
            registry=self.registry,
        )
        self.cost_usd_total = Counter(
            "gateway_cost_usd_total",
            "Shadow/actual cost in USD accumulated by provider.",
            ["provider"],
            registry=self.registry,
        )
        self.fallbacks_total = Counter(
            "gateway_fallbacks_total",
            "Times a request fell back from one provider to another.",
            ["from_provider", "to_provider"],
            registry=self.registry,
        )
        self.cache_lookups_total = Counter(
            "gateway_cache_lookups_total",
            "Cache outcomes (exact_hit, semantic_hit, miss, skipped).",
            ["result"],
            registry=self.registry,
        )
        self.budget_rejections_total = Counter(
            "gateway_budget_rejections_total",
            "Requests rejected before reaching a provider.",
            ["reason"],
            registry=self.registry,
        )
        self.circuit_state = Gauge(
            "gateway_circuit_state",
            "Circuit breaker state: 0 closed, 1 half_open, 2 open.",
            ["provider"],
            registry=self.registry,
        )
        self.inflight = Gauge(
            "gateway_inflight_requests",
            "Chat completion requests currently in flight.",
            registry=self.registry,
        )
        for provider in ("strong", "cheap"):
            self.circuit_state.labels(provider=provider).set(0.0)

    def observe_request(
        self,
        *,
        provider: str,
        requested_model: str,
        status: str,
        cache_hit: bool,
        latency_s: float,
        route: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
        ttft_s: float | None = None,
    ) -> None:
        provider = provider or "none"
        self.requests_total.labels(
            provider=provider, requested_model=requested_model or "auto", status=status, cache_hit=str(cache_hit).lower()
        ).inc()
        self.request_latency_seconds.labels(provider=provider, route=route or "unknown", status=status).observe(
            max(0.0, latency_s)
        )
        if prompt_tokens:
            self.tokens_total.labels(provider=provider, kind="prompt").inc(prompt_tokens)
        if completion_tokens:
            self.tokens_total.labels(provider=provider, kind="completion").inc(completion_tokens)
        if cost_usd:
            self.cost_usd_total.labels(provider=provider).inc(max(0.0, cost_usd))
        if ttft_s is not None:
            self.ttft_seconds.labels(provider=provider).observe(max(0.0, ttft_s))

    def record_fallback(self, from_provider: str, to_provider: str) -> None:
        self.fallbacks_total.labels(from_provider=from_provider or "none", to_provider=to_provider or "none").inc()

    def record_cache(self, result: str) -> None:
        self.cache_lookups_total.labels(result=result).inc()

    def record_budget_rejection(self, reason: str) -> None:
        self.budget_rejections_total.labels(reason=reason).inc()

    def set_circuit_states(self, snapshots: dict[str, Any]) -> None:
        for name, snap in snapshots.items():
            state = snap["state"] if isinstance(snap, dict) else snap.state
            self.circuit_state.labels(provider=name).set(_CIRCUIT_VALUE.get(state, 0.0))

    def render(self) -> bytes:
        return generate_latest(self.registry)
