"""Gateway core: routing, retries, circuit breaking, fallback, caching, logging.

This module is transport-agnostic (no FastAPI imports). The API layer handles
auth, budgets and HTTP/SSE formatting; everything else is testable directly.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable

from .cache import CachedCompletion, GatewayCache, cache_key
from .config import GatewayConfig, ProviderConfig
from .metrics import GatewayMetrics
from .providers import BaseProvider, CompletionResult, OpenAICompatProvider, ProviderError, StreamEvent
from .reliability import CircuitBreaker, compute_backoff
from .routing import RouteDecision, RuleRouter, extracted_json_valid, request_wants_json, route_from_request
from .schemas import (
    ChatCompletionRequest,
    completion_response,
    error_body,
    new_completion_id,
    stream_chunk,
    unix_now,
)
from .storage import NullStore, RequestLog, RequestStore, create_store
from .tokens import count_message_tokens, count_text_tokens

ROUTE_ALIASES = {"auto", "gateway-auto", "router", "default"}


class GatewayError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        error_type: str = "gateway_error",
        code: str | None = None,
        retry_after_s: float | None = None,
        attempts: int = 0,
        trace: list[dict[str, Any]] | None = None,
        provider: str | None = None,
        decision: RouteDecision | None = None,
        requested_model: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.code = code
        self.retry_after_s = retry_after_s
        self.attempts = attempts
        self.trace = trace or []
        self.provider = provider
        self.decision = decision
        self.requested_model = requested_model

    def body(self) -> dict[str, Any]:
        return error_body(self.message, err_type=self.error_type, code=self.code)


@dataclass
class ExecutionResult:
    result: CompletionResult
    provider: str
    attempts: int
    trace: list[dict[str, Any]]
    fallback_used: bool


@dataclass
class CompletionOutcome:
    body: dict[str, Any]
    headers: dict[str, str]
    provider: str
    requested_model: str
    route_reason: str
    cache_hit: bool
    cache_match: str | None
    fallback_used: bool
    attempts: int
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    status: str
    request_id: str
    stream: bool = False


@dataclass
class StreamSummary:
    status: str
    provider: str | None
    requested_model: str
    route_reason: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: float
    ttft_ms: float | None
    fallback_used: bool
    attempts: int
    error_type: str | None = None
    request_id: str = ""
    stream: bool = True


@dataclass
class OpenedStream:
    headers: dict[str, str]
    events: AsyncIterator[str]
    summary_getter: Callable[[], StreamSummary | None] = lambda: None


@dataclass
class _StreamHandle:
    provider: str
    decision: RouteDecision
    candidates: list[str]
    breaker: CircuitBreaker
    ticket: str
    iterator: AsyncIterator[StreamEvent]
    prefetched: list[StreamEvent]
    trace: list[dict[str, Any]]
    attempts: int
    fallback_used: bool
    started: float
    ttft_ms: float
    initial_usage: dict[str, int] = field(default_factory=dict)


def _ascii_header(value: str) -> str:
    return value.encode("ascii", errors="replace").decode("ascii").replace("\r", " ").replace("\n", " ")


class GatewayService:
    def __init__(
        self,
        config: GatewayConfig,
        *,
        providers: dict[str, BaseProvider] | None = None,
        store: RequestStore | None = None,
        cache: GatewayCache | None = None,
        metrics: GatewayMetrics | None = None,
    ) -> None:
        self.config = config
        self.provider_configs: dict[str, ProviderConfig] = {p.name: p for p in config.providers}
        if providers is not None:
            self.providers: dict[str, BaseProvider] = dict(providers)
        else:
            self.providers = {p.name: OpenAICompatProvider(p) for p in config.providers}
        missing = [p for p in self.provider_configs if p not in self.providers]
        if missing:
            raise ValueError(f"providers missing implementations: {missing}")
        for name, provider in self.providers.items():
            if name not in self.provider_configs:
                cfg = getattr(provider, "config", None)
                if cfg is None:
                    raise ValueError(f"injected provider {name!r} has no config")
                self.provider_configs[name] = cfg
        self.router = RuleRouter(config.routing, self.provider_configs)
        self.breakers: dict[str, CircuitBreaker] = {
            name: CircuitBreaker(
                name,
                failure_threshold=config.circuit_breaker.failure_threshold,
                cooldown_s=config.circuit_breaker.cooldown_s,
                half_open_max_calls=config.circuit_breaker.half_open_max_calls,
            )
            for name in self.providers
        }
        self.store: RequestStore = store if store is not None else create_store(config.storage, config.repo_root)
        self.cache: GatewayCache = cache if cache is not None else GatewayCache(config.cache, redis_url=config.budgets.redis_url)
        self.metrics: GatewayMetrics = metrics if metrics is not None else GatewayMetrics()
        self.started_at = time.time()
        self._update_circuit_metrics_sync()

    # ------------------------------------------------------------------ helpers
    def _update_circuit_metrics_sync(self) -> None:
        # Snapshots are normally refreshed explicitly by the API/metrics endpoint.
        return None

    async def refresh_circuit_metrics(self) -> None:
        snaps = {name: await breaker.snapshot() for name, breaker in self.breakers.items()}
        self.metrics.set_circuit_states(snaps)

    async def circuit_snapshots(self) -> dict[str, dict[str, Any]]:
        snaps = {name: await breaker.snapshot() for name, breaker in self.breakers.items()}
        self.metrics.set_circuit_states(snaps)
        return {name: snap.to_dict() for name, snap in snaps.items()}

    def _resolve(self, request: ChatCompletionRequest) -> tuple[list[str], RouteDecision]:
        requested = (request.model or "auto").strip()
        if requested.lower() in ROUTE_ALIASES:
            decision = route_from_request(self.router, request)
        elif requested in self.providers:
            cfg = self.provider_configs[requested]
            decision = RouteDecision(
                provider=requested,
                tier=cfg.tier,
                policy="explicit_provider",
                reason=f"explicit provider alias: {requested}",
                features={},
            )
        else:
            matched = [
                name
                for name, cfg in self.provider_configs.items()
                if cfg.model == requested
            ]
            if not matched:
                raise GatewayError(
                    f"The model '{requested}' does not exist. Use 'auto' or one of: "
                    + ", ".join(sorted(self.providers)),
                    status_code=404,
                    error_type="invalid_request_error",
                    code="model_not_found",
                    requested_model=requested,
                )
            name = matched[0]
            decision = RouteDecision(
                provider=name,
                tier=self.provider_configs[name].tier,
                policy="explicit_model",
                reason=f"explicit upstream model: {requested}",
                features={},
            )
        candidates = [decision.provider]
        for name in [*self.config.fallback_order, *self.providers.keys()]:
            if name in self.providers and name not in candidates:
                candidates.append(name)
        return candidates, decision

    def _provider_cost(self, provider: str, prompt_tokens: int, completion_tokens: int) -> float:
        return self.provider_configs[provider].cost_usd(prompt_tokens, completion_tokens)

    def estimated_max_cost(self, request: ChatCompletionRequest) -> float:
        """Worst-case cost reserved against the key's budget before a call."""
        try:
            candidates, decision = self._resolve(request)
        except GatewayError:
            candidates, decision = list(self.providers), None
        prompt_tokens = count_message_tokens(request.messages)
        max_out = request.effective_max_tokens()
        costs = [self._provider_cost(p, prompt_tokens, max_out) for p in candidates]
        estimate = max(costs) if costs else 0.0
        if (
            decision is not None
            and decision.policy == "routed"
            and decision.provider == self.config.routing.cheap_provider
            and request_wants_json(request)
            and self.config.routing.escalate_on_invalid_json
        ):
            estimate = max(estimate, self._provider_cost(self.config.routing.strong_provider, prompt_tokens, max_out))
            cheap_cost = self._provider_cost(self.config.routing.cheap_provider, prompt_tokens, max_out)
            # Escalation can pay for both the cheap attempt and the strong attempt.
            estimate = cheap_cost + self._provider_cost(self.config.routing.strong_provider, prompt_tokens, max_out)
        return max(0.0, estimate)

    def _gateway_headers(
        self,
        *,
        provider: str,
        requested_model: str,
        route_reason: str,
        cache_hit: bool,
        cache_match: str | None,
        fallback_used: bool,
        attempts: int,
        cost_usd: float,
        latency_ms: float,
    ) -> dict[str, str]:
        served_by = "cache" if cache_hit else provider
        return {
            "X-Gateway-Provider": _ascii_header(provider),
            "X-Gateway-Served-By": _ascii_header(served_by),
            "X-Gateway-Requested-Model": _ascii_header(requested_model),
            "X-Gateway-Route-Reason": _ascii_header(route_reason)[:240],
            "X-Gateway-Cache": "HIT" if cache_hit else "MISS",
            "X-Gateway-Cache-Hit": "true" if cache_hit else "false",
            "X-Gateway-Cache-Match": cache_match or "none",
            "X-Gateway-Fallback-Used": "true" if fallback_used else "false",
            "X-Gateway-Attempts": str(attempts),
            "X-Gateway-Cost-Usd": f"{cost_usd:.8f}",
            "X-Gateway-Latency-Ms": f"{latency_ms:.2f}",
        }

    def _error_log(
        self,
        *,
        request_id: str,
        api_key_id: str,
        requested_model: str,
        error: GatewayError,
        latency_ms: float,
        stream: bool = False,
    ) -> RequestLog:
        decision = error.decision
        return RequestLog(
            request_id=request_id,
            api_key_id=api_key_id,
            requested_model=requested_model,
            resolved_provider=error.provider or (decision.provider if decision else None),
            upstream_model=None,
            route_reason=decision.reason if decision else "",
            status="error",
            http_status=error.status_code,
            error_type=error.code or error.error_type,
            latency_ms=round(latency_ms, 2),
            fallback_used=len({t.get("provider") for t in error.trace if t.get("outcome") in {"success", "error"}}) > 1,
            attempts=error.attempts,
            stream=stream,
            attempt_trace=error.trace,
        )

    # --------------------------------------------------------------- non-stream
    async def _execute(self, candidates: list[str], payload: dict[str, Any]) -> ExecutionResult:
        trace: list[dict[str, Any]] = []
        attempts = 0
        first_attempted: str | None = None
        for idx, name in enumerate(candidates):
            provider = self.providers[name]
            cfg = self.provider_configs[name]
            breaker = self.breakers[name]
            started_provider = False
            for attempt in range(1, self.config.retry.max_attempts + 1):
                allowed, ticket = await breaker.before_request()
                if not allowed:
                    trace.append({"provider": name, "attempt": None, "outcome": "skipped_circuit_open", "detail": ticket})
                    break
                attempts += 1
                if first_attempted is None:
                    first_attempted = name
                started_provider = True
                t0 = time.perf_counter()
                try:
                    result = await provider.chat(payload, timeout_s=cfg.timeout_s)
                except ProviderError as exc:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if exc.retryable:
                        await breaker.record_failure(ticket)
                    else:
                        # The provider answered; it is healthy even though it rejected the request.
                        await breaker.record_success(ticket)
                    backoff_s = None
                    will_retry = exc.retryable and attempt < self.config.retry.max_attempts
                    if will_retry:
                        backoff_s = compute_backoff(
                            attempt - 1,
                            base_delay_s=self.config.retry.base_delay_s,
                            max_delay_s=self.config.retry.max_delay_s,
                            retry_after_s=exc.retry_after_s,
                        )
                    trace.append(
                        {
                            "provider": name,
                            "attempt": attempt,
                            "outcome": "error",
                            "error_type": exc.error_type,
                            "status_code": exc.status_code,
                            "retryable": exc.retryable,
                            "latency_ms": round(elapsed_ms, 2),
                            "backoff_s": round(backoff_s, 3) if backoff_s is not None else None,
                        }
                    )
                    if not exc.retryable:
                        if exc.status_code in (400, 422):
                            raise GatewayError(
                                f"Upstream rejected the request: {exc.message}",
                                status_code=400,
                                error_type="invalid_request_error",
                                code="upstream_invalid_request",
                                attempts=attempts,
                                trace=trace,
                                provider=name,
                            ) from exc
                        raise GatewayError(
                            f"Upstream provider error: {exc.message}",
                            status_code=502,
                            error_type="upstream_error",
                            code=exc.error_type,
                            attempts=attempts,
                            trace=trace,
                            provider=name,
                        ) from exc
                    if will_retry:
                        await asyncio.sleep(backoff_s or 0.0)
                        continue
                    break
                else:
                    await breaker.record_success(ticket)
                    trace.append(
                        {
                            "provider": name,
                            "attempt": attempt,
                            "outcome": "success",
                            "latency_ms": round(result.latency_ms, 2),
                        }
                    )
                    fallback_used = first_attempted is not None and first_attempted != name or any(
                        t.get("provider") != name and t.get("outcome") in {"error", "skipped_circuit_open"} for t in trace
                    )
                    if fallback_used and first_attempted and first_attempted != name:
                        self.metrics.record_fallback(first_attempted, name)
                    return ExecutionResult(result=result, provider=name, attempts=attempts, trace=trace, fallback_used=fallback_used)
            # exhausted this provider; continue to next candidate
            _ = idx, started_provider
        last_error = next(
            (t for t in reversed(trace) if t.get("outcome") == "error"),
            {"error_type": "circuit_open", "status_code": 503},
        )
        raise GatewayError(
            "All providers are currently unavailable "
            f"(last error: {last_error.get('error_type')} from {last_error.get('provider', 'n/a')}).",
            status_code=503,
            error_type="upstream_unavailable",
            code="all_providers_failed",
            attempts=attempts,
            trace=trace,
            provider=last_error.get("provider"),
        )

    async def complete(
        self,
        request: ChatCompletionRequest,
        *,
        api_key_id: str = "anonymous",
        request_id: str | None = None,
    ) -> CompletionOutcome:
        started = time.perf_counter()
        request_id = request_id or f"req-{uuid.uuid4().hex[:16]}"
        requested_model = request.model or "auto"
        decision: RouteDecision | None = None
        candidates: list[str] = []
        try:
            candidates, decision = self._resolve(request)
            route_key = cache_key(request, requested_model)
            hit = None
            if self.config.cache.enabled:
                hit = await self.cache.lookup(request, route_key)
                if hit is not None:
                    self.metrics.record_cache(hit.match_type + "_hit")
                elif self.cache.is_eligible(request):
                    self.metrics.record_cache("miss")
                else:
                    self.metrics.record_cache("skipped")
            else:
                self.metrics.record_cache("skipped")

            if hit is not None:
                entry = hit.entry
                latency_ms = (time.perf_counter() - started) * 1000.0
                meta = {
                    "provider": entry.provider,
                    "upstream_model": entry.upstream_model,
                    "requested_model": requested_model,
                    "policy": decision.policy,
                    "tier": decision.tier,
                    "route_reason": entry.route_reason or decision.reason,
                    "cache_hit": True,
                    "cache_match": hit.match_type,
                    "cache_similarity": hit.similarity,
                    "cost_usd": 0.0,
                    "latency_ms": round(latency_ms, 2),
                    "fallback_used": False,
                    "attempts": 0,
                    "input_tokens_saved": entry.prompt_tokens,
                    "output_tokens_saved": entry.completion_tokens,
                }
                body = completion_response(
                    completion_id=new_completion_id(),
                    model=entry.upstream_model,
                    content=entry.content,
                    finish_reason=entry.finish_reason,
                    prompt_tokens=entry.prompt_tokens,
                    completion_tokens=entry.completion_tokens,
                    gateway_meta=meta,
                )
                headers = self._gateway_headers(
                    provider=entry.provider,
                    requested_model=requested_model,
                    route_reason=entry.route_reason or decision.reason,
                    cache_hit=True,
                    cache_match=hit.match_type,
                    fallback_used=False,
                    attempts=0,
                    cost_usd=0.0,
                    latency_ms=latency_ms,
                )
                await self._log(
                    RequestLog(
                        request_id=request_id,
                        api_key_id=api_key_id,
                        requested_model=requested_model,
                        resolved_provider=entry.provider,
                        upstream_model=entry.upstream_model,
                        route_reason=entry.route_reason or decision.reason,
                        status="ok",
                        http_status=200,
                        prompt_tokens=0,
                        completion_tokens=0,
                        cost_usd=0.0,
                        latency_ms=round(latency_ms, 2),
                        cache_hit=True,
                        cache_match=hit.match_type,
                        fallback_used=False,
                        attempts=0,
                        stream=False,
                        attempt_trace=[{"cache": hit.match_type, "similarity": hit.similarity}],
                    )
                )
                self.metrics.observe_request(
                    provider=entry.provider,
                    requested_model=requested_model,
                    status="ok",
                    cache_hit=True,
                    latency_s=latency_ms / 1000.0,
                    route=decision.policy,
                )
                return CompletionOutcome(
                    body=body,
                    headers=headers,
                    provider=entry.provider,
                    requested_model=requested_model,
                    route_reason=entry.route_reason or decision.reason,
                    cache_hit=True,
                    cache_match=hit.match_type,
                    fallback_used=False,
                    attempts=0,
                    cost_usd=0.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=latency_ms,
                    status="ok",
                    request_id=request_id,
                )

            payload = request.provider_payload()
            execution = await self._execute(candidates, payload)
            result = execution.result
            actual_provider = execution.provider
            all_trace = list(execution.trace)
            attempts = execution.attempts
            fallback_used = execution.fallback_used
            route_reason = decision.reason
            total_prompt = result.prompt_tokens
            total_completion = result.completion_tokens
            total_cost = self._provider_cost(execution.provider, result.prompt_tokens, result.completion_tokens)

            # "Try cheap, escalate if validation fails" for JSON requests.
            if (
                decision.policy == "routed"
                and execution.provider == self.config.routing.cheap_provider
                and self.config.routing.escalate_on_invalid_json
                and request_wants_json(request)
                and not extracted_json_valid(result.content)
            ):
                strong = self.config.routing.strong_provider
                escalation_candidates = [strong] + [p for p in candidates if p not in (execution.provider, strong)]
                try:
                    esc = await self._execute(escalation_candidates, payload)
                except GatewayError as esc_exc:
                    all_trace.append(
                        {"escalation": "invalid_json", "outcome": "escalation_failed", "detail": esc_exc.message[:200], **{"trace": esc_exc.trace}}
                    )
                    route_reason += "; cheap output invalid JSON; escalation unavailable, kept cheap response"
                else:
                    all_trace.extend({"escalation": "invalid_json", **t} for t in esc.trace)
                    attempts += esc.attempts
                    total_cost += self._provider_cost(esc.provider, esc.result.prompt_tokens, esc.result.completion_tokens)
                    total_prompt += esc.result.prompt_tokens
                    total_completion += esc.result.completion_tokens
                    result = esc.result
                    actual_provider = esc.provider
                    fallback_used = True
                    route_reason += f"; escalated {self.config.routing.cheap_provider}->{esc.provider} because output was not valid JSON"

            latency_ms = (time.perf_counter() - started) * 1000.0
            gateway_meta = {
                "provider": actual_provider,
                "upstream_model": result.model,
                "requested_model": requested_model,
                "policy": decision.policy,
                "tier": decision.tier,
                "route_reason": route_reason,
                "cache_hit": False,
                "cache_match": None,
                "cost_usd": round(total_cost, 8),
                "latency_ms": round(latency_ms, 2),
                "fallback_used": fallback_used,
                "attempts": attempts,
            }
            body = completion_response(
                completion_id=new_completion_id(),
                model=result.model,
                content=result.content,
                finish_reason=result.finish_reason,
                prompt_tokens=total_prompt,
                completion_tokens=total_completion,
                gateway_meta=gateway_meta,
            )
            headers = self._gateway_headers(
                provider=actual_provider,
                requested_model=requested_model,
                route_reason=route_reason,
                cache_hit=False,
                cache_match=None,
                fallback_used=fallback_used,
                attempts=attempts,
                cost_usd=total_cost,
                latency_ms=latency_ms,
            )
            await self._log(
                RequestLog(
                    request_id=request_id,
                    api_key_id=api_key_id,
                    requested_model=requested_model,
                    resolved_provider=actual_provider,
                    upstream_model=result.model,
                    route_reason=route_reason,
                    status="ok",
                    http_status=200,
                    prompt_tokens=total_prompt,
                    completion_tokens=total_completion,
                    cost_usd=round(total_cost, 8),
                    latency_ms=round(latency_ms, 2),
                    cache_hit=False,
                    fallback_used=fallback_used,
                    attempts=attempts,
                    stream=False,
                    attempt_trace=all_trace,
                )
            )
            self.metrics.observe_request(
                provider=actual_provider,
                requested_model=requested_model,
                status="ok",
                cache_hit=False,
                latency_s=latency_ms / 1000.0,
                route=decision.policy,
                prompt_tokens=total_prompt,
                completion_tokens=total_completion,
                cost_usd=total_cost,
            )
            if self.config.cache.enabled and self.cache.is_eligible(request):
                await self.cache.store(
                    request,
                    route_key,
                    CachedCompletion(
                        content=result.content,
                        upstream_model=result.model,
                        finish_reason=result.finish_reason or "stop",
                        prompt_tokens=result.prompt_tokens,
                        completion_tokens=result.completion_tokens,
                        provider=actual_provider,
                        route_reason=route_reason,
                        created_at=time.time(),
                    ),
                )
            return CompletionOutcome(
                body=body,
                headers=headers,
                provider=actual_provider,
                requested_model=requested_model,
                route_reason=route_reason,
                cache_hit=False,
                cache_match=None,
                fallback_used=fallback_used,
                attempts=attempts,
                cost_usd=total_cost,
                prompt_tokens=total_prompt,
                completion_tokens=total_completion,
                latency_ms=latency_ms,
                status="ok",
                request_id=request_id,
            )

        except GatewayError as exc:
            if exc.decision is None:
                exc.decision = decision
            if exc.requested_model is None:
                exc.requested_model = requested_model
            latency_ms = (time.perf_counter() - started) * 1000.0
            record = self._error_log(
                request_id=request_id,
                api_key_id=api_key_id,
                requested_model=requested_model,
                error=exc,
                latency_ms=latency_ms,
            )
            await self._log(record)
            self.metrics.observe_request(
                provider=exc.provider or "none",
                requested_model=requested_model,
                status="error",
                cache_hit=False,
                latency_s=latency_ms / 1000.0,
                route=decision.policy if decision else "unresolved",
            )
            raise
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - started) * 1000.0
            wrapped = GatewayError(
                f"Internal gateway error: {type(exc).__name__}: {exc}",
                status_code=500,
                error_type="gateway_error",
                code="internal_error",
                attempts=0,
                trace=[],
                decision=decision,
                requested_model=requested_model,
            )
            await self._log(
                self._error_log(
                    request_id=request_id,
                    api_key_id=api_key_id,
                    requested_model=requested_model,
                    error=wrapped,
                    latency_ms=latency_ms,
                )
            )
            self.metrics.observe_request(
                provider="none",
                requested_model=requested_model,
                status="error",
                cache_hit=False,
                latency_s=latency_ms / 1000.0,
                route=decision.policy if decision else "unresolved",
            )
            raise wrapped from exc

    def _provider_of_result(self, result: CompletionResult, fallback: str) -> str:
        return result.provider or fallback

    async def _log(self, record: RequestLog) -> None:
        try:
            await self.store.log(record)
        except Exception as exc:  # logging must never take down the data path
            print(f"[gateway] request log write failed: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------ streaming
    async def _open_stream_handle(self, candidates: list[str], payload: dict[str, Any]) -> _StreamHandle:
        trace: list[dict[str, Any]] = []
        attempts = 0
        first_attempted: str | None = None
        started = time.perf_counter()
        for name in candidates:
            provider = self.providers[name]
            cfg = self.provider_configs[name]
            breaker = self.breakers[name]
            for attempt in range(1, self.config.retry.max_attempts + 1):
                allowed, ticket = await breaker.before_request()
                if not allowed:
                    trace.append({"provider": name, "attempt": None, "outcome": "skipped_circuit_open", "detail": ticket})
                    break
                attempts += 1
                if first_attempted is None:
                    first_attempted = name
                t0 = time.perf_counter()
                iterator = provider.stream_chat(payload, timeout_s=cfg.timeout_s)
                prefetched: list[StreamEvent] = []
                initial_usage: dict[str, int] = {}
                committed = False
                try:
                    while True:
                        try:
                            event = await anext(iterator)
                        except StopAsyncIteration:
                            # Empty-but-valid stream (some servers send only role/finish).
                            if not prefetched:
                                raise ProviderError(
                                    f"{name} ended the stream without any events",
                                    error_type="bad_response",
                                    retryable=True,
                                    provider=name,
                                )
                            committed = True
                            break
                        prefetched.append(event)
                        if event.usage:
                            initial_usage.update(event.usage)
                        if event.content:
                            committed = True
                            break
                except ProviderError as exc:
                    try:
                        await iterator.aclose()  # type: ignore[attr-defined]
                    except Exception:
                        pass
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if exc.retryable:
                        await breaker.record_failure(ticket)
                    else:
                        await breaker.record_success(ticket)
                    backoff_s = None
                    will_retry = exc.retryable and attempt < self.config.retry.max_attempts
                    if will_retry:
                        backoff_s = compute_backoff(
                            attempt - 1,
                            base_delay_s=self.config.retry.base_delay_s,
                            max_delay_s=self.config.retry.max_delay_s,
                            retry_after_s=exc.retry_after_s,
                        )
                    trace.append(
                        {
                            "provider": name,
                            "attempt": attempt,
                            "outcome": "error",
                            "error_type": exc.error_type,
                            "status_code": exc.status_code,
                            "retryable": exc.retryable,
                            "latency_ms": round(elapsed_ms, 2),
                            "backoff_s": round(backoff_s, 3) if backoff_s is not None else None,
                        }
                    )
                    if not exc.retryable:
                        if exc.status_code in (400, 422):
                            raise GatewayError(
                                f"Upstream rejected the request: {exc.message}",
                                status_code=400,
                                error_type="invalid_request_error",
                                code="upstream_invalid_request",
                                attempts=attempts,
                                trace=trace,
                                provider=name,
                            ) from exc
                        raise GatewayError(
                            f"Upstream provider error: {exc.message}",
                            status_code=502,
                            error_type="upstream_error",
                            code=exc.error_type,
                            attempts=attempts,
                            trace=trace,
                            provider=name,
                        ) from exc
                    if will_retry:
                        await asyncio.sleep(backoff_s or 0.0)
                        continue
                    break
                except Exception as exc:  # noqa: BLE001
                    try:
                        await iterator.aclose()  # type: ignore[attr-defined]
                    except Exception:
                        pass
                    await breaker.record_failure(ticket)
                    trace.append(
                        {
                            "provider": name,
                            "attempt": attempt,
                            "outcome": "error",
                            "error_type": "stream_open_error",
                            "retryable": True,
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        }
                    )
                    if attempt < self.config.retry.max_attempts:
                        await asyncio.sleep(
                            compute_backoff(
                                attempt - 1,
                                base_delay_s=self.config.retry.base_delay_s,
                                max_delay_s=self.config.retry.max_delay_s,
                            )
                        )
                        continue
                    break
                else:
                    if committed:
                        trace.append(
                            {
                                "provider": name,
                                "attempt": attempt,
                                "outcome": "committed",
                                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                            }
                        )
                        fallback_used = first_attempted is not None and (
                            first_attempted != name
                            or any(
                                t.get("provider") != name and t.get("outcome") in {"error", "skipped_circuit_open"}
                                for t in trace
                            )
                        )
                        if fallback_used and first_attempted and first_attempted != name:
                            self.metrics.record_fallback(first_attempted, name)
                        # decision is attached by caller
                        placeholder = RouteDecision(provider=name, tier="", policy="", reason="")
                        return _StreamHandle(
                            provider=name,
                            decision=placeholder,
                            candidates=candidates,
                            breaker=breaker,
                            ticket=ticket,
                            iterator=iterator,
                            prefetched=prefetched,
                            trace=trace,
                            attempts=attempts,
                            fallback_used=fallback_used,
                            started=started,
                            ttft_ms=(time.perf_counter() - started) * 1000.0,
                            initial_usage=initial_usage,
                        )
        last_error = next(
            (t for t in reversed(trace) if t.get("outcome") == "error"),
            {"error_type": "circuit_open", "status_code": 503},
        )
        raise GatewayError(
            "All providers are currently unavailable "
            f"(last error: {last_error.get('error_type')} from {last_error.get('provider', 'n/a')}).",
            status_code=503,
            error_type="upstream_unavailable",
            code="all_providers_failed",
            attempts=attempts,
            trace=trace,
            provider=last_error.get("provider"),
        )

    async def open_stream(
        self,
        request: ChatCompletionRequest,
        *,
        api_key_id: str = "anonymous",
        request_id: str | None = None,
        on_complete: Callable[[StreamSummary], Awaitable[None]] | None = None,
    ) -> OpenedStream:
        started = time.perf_counter()
        request_id = request_id or f"req-{uuid.uuid4().hex[:16]}"
        requested_model = request.model or "auto"
        decision: RouteDecision | None = None
        try:
            candidates, decision = self._resolve(request)
            payload = request.provider_payload()
            handle = await self._open_stream_handle(candidates, payload)
            handle.decision = decision
        except GatewayError as exc:
            if exc.decision is None:
                exc.decision = decision
            if exc.requested_model is None:
                exc.requested_model = requested_model
            latency_ms = (time.perf_counter() - started) * 1000.0
            await self._log(
                self._error_log(
                    request_id=request_id,
                    api_key_id=api_key_id,
                    requested_model=requested_model,
                    error=exc,
                    latency_ms=latency_ms,
                    stream=True,
                )
            )
            self.metrics.observe_request(
                provider=exc.provider or "none",
                requested_model=requested_model,
                status="error",
                cache_hit=False,
                latency_s=latency_ms / 1000.0,
                route=decision.policy if decision else "unresolved",
            )
            raise

        mode = request.stream_options.get("include_usage") if request.stream_options else False
        include_usage = bool(mode)
        completion_id = new_completion_id()
        completion_text_parts: list[str] = []
        usage: dict[str, int] = dict(handle.initial_usage)
        finish_reason_sent: str | None = None
        role_sent = False
        usage_forwarded = False
        final_summary: dict[str, StreamSummary | None] = {"summary": None}
        prompt_estimate = count_message_tokens(request.messages)
        breaker = handle.breaker
        provider_name = handle.provider
        provider_cfg = self.provider_configs[provider_name]
        ttft_ms = handle.ttft_ms

        async def consume() -> AsyncIterator[StreamEvent]:
            nonlocal finish_reason_sent, role_sent
            for event in handle.prefetched:
                yield event
            while True:
                try:
                    event = await anext(handle.iterator)
                except StopAsyncIteration:
                    break
                yield event

        def usage_dict() -> dict[str, int]:
            pt = int(usage.get("prompt_tokens") or prompt_estimate)
            ct = int(usage.get("completion_tokens") or count_text_tokens("".join(completion_text_parts)))
            return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}

        async def sse() -> AsyncIterator[str]:
            nonlocal finish_reason_sent, role_sent, usage_forwarded
            status = "ok"
            error_type: str | None = None
            summary: StreamSummary | None = None
            finished = False
            breaker_resolved = False
            try:
                async for event in consume():
                    if event.role and not role_sent:
                        role_sent = True
                        chunk = stream_chunk(
                            completion_id=completion_id, model=provider_cfg.model, delta={"role": event.role, "content": ""}
                        )
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    if event.content:
                        if not role_sent:
                            role_sent = True
                            first = stream_chunk(
                                completion_id=completion_id,
                                model=provider_cfg.model,
                                delta={"role": "assistant", "content": ""},
                            )
                            yield f"data: {json.dumps(first, ensure_ascii=False)}\n\n"
                        completion_text_parts.append(event.content)
                        chunk = stream_chunk(
                            completion_id=completion_id, model=provider_cfg.model, delta={"content": event.content}
                        )
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    if event.finish_reason:
                        finish_reason_sent = event.finish_reason
                        chunk = stream_chunk(
                            completion_id=completion_id,
                            model=provider_cfg.model,
                            delta={},
                            finish_reason=event.finish_reason,
                        )
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    if event.usage:
                        usage.update(event.usage)
                        if include_usage:
                            usage_forwarded = True
                            usage_chunk = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": unix_now(),
                                "model": provider_cfg.model,
                                "choices": [],
                                "usage": usage_dict(),
                            }
                            yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"
                if finish_reason_sent is None:
                    finish_reason_sent = "stop"
                    chunk = stream_chunk(
                        completion_id=completion_id, model=provider_cfg.model, delta={}, finish_reason="stop"
                    )
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                final_usage = usage_dict()
                if include_usage and not usage_forwarded:
                    # If the upstream did not supply a usage event, emit one we estimated.
                    usage_forwarded = True
                    usage_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": unix_now(),
                        "model": provider_cfg.model,
                        "choices": [],
                        "usage": final_usage,
                    }
                    yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"
                await breaker.record_success(handle.ticket)
                breaker_resolved = True
                finished = True
                latency_ms = (time.perf_counter() - handle.started) * 1000.0
                cost = self._provider_cost(provider_name, final_usage["prompt_tokens"], final_usage["completion_tokens"])
                route_reason = handle.decision.reason
                summary = StreamSummary(
                    status="ok",
                    provider=provider_name,
                    requested_model=requested_model,
                    route_reason=route_reason,
                    prompt_tokens=final_usage["prompt_tokens"],
                    completion_tokens=final_usage["completion_tokens"],
                    cost_usd=cost,
                    latency_ms=latency_ms,
                    ttft_ms=ttft_ms,
                    fallback_used=handle.fallback_used,
                    attempts=handle.attempts,
                    request_id=request_id,
                )
                yield "data: [DONE]\n\n"
            except (asyncio.CancelledError, GeneratorExit):
                if not breaker_resolved:
                    await breaker.record_neutral(handle.ticket)
                    breaker_resolved = True
                status = "partial"
                error_type = "client_disconnected"
                raise
            except Exception as exc:  # noqa: BLE001
                error_type = getattr(exc, "error_type", type(exc).__name__)
                if not breaker_resolved:
                    await breaker.record_failure(handle.ticket)
                    breaker_resolved = True
                status = "partial"
                err_payload = error_body(
                    "Streaming failed after the first token was sent; fallback is not safe at this point.",
                    err_type="upstream_stream_error",
                    code="stream_interrupted",
                )
                yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                if not finished and not breaker_resolved:
                    await breaker.record_neutral(handle.ticket)
                    breaker_resolved = True
                if summary is None:
                    latency_ms = (time.perf_counter() - handle.started) * 1000.0
                    fu = usage_dict()
                    cost = self._provider_cost(provider_name, fu["prompt_tokens"], fu["completion_tokens"])
                    summary = StreamSummary(
                        status=status,
                        provider=provider_name,
                        requested_model=requested_model,
                        route_reason=handle.decision.reason,
                        prompt_tokens=fu["prompt_tokens"],
                        completion_tokens=fu["completion_tokens"],
                        cost_usd=cost if status != "partial" or completion_text_parts else 0.0,
                        latency_ms=latency_ms,
                        ttft_ms=ttft_ms,
                        fallback_used=handle.fallback_used,
                        attempts=handle.attempts,
                        error_type=error_type,
                        request_id=request_id,
                    )
                final_summary["summary"] = summary
                await self._log(
                    RequestLog(
                        request_id=request_id,
                        api_key_id=api_key_id,
                        requested_model=requested_model,
                        resolved_provider=provider_name,
                        upstream_model=provider_cfg.model,
                        route_reason=handle.decision.reason,
                        status=summary.status,
                        http_status=200,
                        error_type=summary.error_type,
                        prompt_tokens=summary.prompt_tokens,
                        completion_tokens=summary.completion_tokens,
                        cost_usd=round(summary.cost_usd, 8),
                        latency_ms=round(summary.latency_ms, 2),
                        ttft_ms=round(summary.ttft_ms, 2) if summary.ttft_ms is not None else None,
                        cache_hit=False,
                        fallback_used=summary.fallback_used,
                        attempts=summary.attempts,
                        stream=True,
                        attempt_trace=handle.trace,
                    )
                )
                self.metrics.observe_request(
                    provider=provider_name,
                    requested_model=requested_model,
                    status=summary.status,
                    cache_hit=False,
                    latency_s=summary.latency_ms / 1000.0,
                    route=handle.decision.policy,
                    prompt_tokens=summary.prompt_tokens,
                    completion_tokens=summary.completion_tokens,
                    cost_usd=summary.cost_usd,
                    ttft_s=(summary.ttft_ms / 1000.0) if summary.ttft_ms is not None else None,
                )
                if on_complete is not None:
                    try:
                        await on_complete(summary)
                    except Exception as exc:  # budget settlement must not crash the stream
                        print(f"[gateway] on_complete callback failed: {type(exc).__name__}: {exc}")

        headers = self._gateway_headers(
            provider=provider_name,
            requested_model=requested_model,
            route_reason=decision.reason,
            cache_hit=False,
            cache_match=None,
            fallback_used=handle.fallback_used,
            attempts=handle.attempts,
            cost_usd=0.0,
            latency_ms=ttft_ms,
        )
        headers["X-Gateway-Cache"] = "BYPASS"
        headers["X-Gateway-Cache-Hit"] = "false"
        headers["X-Gateway-Cache-Match"] = "none"
        headers["Cache-Control"] = "no-cache"
        headers["X-Accel-Buffering"] = "no"
        return OpenedStream(headers=headers, events=sse(), summary_getter=lambda: final_summary["summary"])

    async def aclose(self) -> None:
        for provider in self.providers.values():
            try:
                await provider.aclose()
            except Exception:
                pass
        try:
            await self.store.aclose()
        except Exception:
            pass
        try:
            await self.cache.aclose()
        except Exception:
            pass
