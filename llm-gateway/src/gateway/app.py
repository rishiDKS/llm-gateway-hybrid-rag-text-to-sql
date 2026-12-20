"""FastAPI application: OpenAI-compatible endpoint + auth + budgets + metrics."""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST

from .budgets import BudgetBackend, BudgetDecision, InMemoryBudgetBackend, RedisBudgetBackend
from .config import ApiKeyConfig, GatewayConfig
from .core import GatewayError, GatewayService, StreamSummary
from .schemas import ChatCompletionRequest, error_body
from .storage import RequestLog, create_store


def _error_response(
    status_code: int,
    message: str,
    *,
    err_type: str,
    code: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=error_body(message, err_type=err_type, code=code),
        headers=headers or {},
    )


def _merge_headers(*parts: dict[str, str] | None) -> dict[str, str]:
    merged: dict[str, str] = {}
    for part in parts:
        if part:
            merged.update({k: str(v) for k, v in part.items()})
    return merged


def _post_settle_budget_headers(decision: BudgetDecision, snapshot: dict[str, Any]) -> dict[str, str]:
    return {
        "x-ratelimit-limit-requests": str(decision.limit_requests),
        "x-ratelimit-remaining-requests": str(max(0, decision.remaining_requests)),
        "x-budget-limit-usd": f"{decision.limit_budget_usd:.6f}",
        "x-budget-remaining-usd": f"{float(snapshot.get('remaining_budget_usd', 0.0)):.6f}",
    }


def create_app(
    config: GatewayConfig | None = None,
    *,
    service: GatewayService | None = None,
    budgets_backend: BudgetBackend | None = None,
) -> FastAPI:
    cfg = config or (service.config if service is not None else GatewayConfig.from_yaml())
    svc = service or GatewayService(cfg)
    if budgets_backend is None:
        if (cfg.budgets.backend or "memory").lower() == "redis":
            budgets_backend = RedisBudgetBackend(cfg.budgets.redis_url)
        else:
            budgets_backend = InMemoryBudgetBackend()
    keys_by_value: dict[str, ApiKeyConfig] = {k.key: k for k in cfg.api_keys}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await svc.aclose()
            await budgets_backend.aclose()

    app = FastAPI(
        title="LLM Gateway",
        version="0.1.0",
        description="OpenAI-compatible gateway with cost-aware routing, retries, fallback and circuit breaking.",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.service = svc
    app.state.budgets = budgets_backend
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(x) for x in first.get("loc", []) if x != "body")
        msg = first.get("msg", "Invalid request")
        return _error_response(
            400,
            f"Invalid request{(' at ' + loc) if loc else ''}: {msg}",
            err_type="invalid_request_error",
            code="invalid_request",
        )

    def _authenticate(authorization: str | None) -> tuple[ApiKeyConfig | None, JSONResponse | None]:
        if not authorization:
            return None, _error_response(
                401,
                "Missing Authorization header. Use 'Authorization: Bearer <gateway-key>'.",
                err_type="authentication_error",
                code="missing_api_key",
                headers={"WWW-Authenticate": "Bearer"},
            )
        parts = authorization.split(None, 1)
        token = parts[1].strip() if len(parts) == 2 and parts[0].lower() in {"bearer", "api-key"} else authorization.strip()
        key_cfg = keys_by_value.get(token)
        if key_cfg is None:
            return None, _error_response(
                401,
                "Invalid gateway API key.",
                err_type="authentication_error",
                code="invalid_api_key",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return key_cfg, None

    async def _log_rejection(
        *,
        request_id: str,
        api_key_id: str,
        requested_model: str,
        status: str,
        http_status: int,
        error_type: str,
        latency_ms: float,
    ) -> None:
        await svc._log(
            RequestLog(
                request_id=request_id,
                api_key_id=api_key_id,
                requested_model=requested_model,
                status=status,
                http_status=http_status,
                error_type=error_type,
                latency_ms=round(latency_ms, 2),
            )
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "llm-gateway",
            "policy": cfg.routing.policy,
            "providers": sorted(svc.providers.keys()),
            "cache": {
                "enabled": cfg.cache.enabled,
                "backend": cfg.cache.backend,
                "semantic_enabled": bool(cfg.cache.semantic.enabled),
                "stats": dict(svc.cache.stats),
            },
            "storage_backend": cfg.storage.backend,
            "budgets_backend": cfg.budgets.backend,
            "uptime_s": round(time.time() - svc.started_at, 2),
        }

    @app.get("/v1/models")
    async def list_models(authorization: str | None = Header(default=None)) -> JSONResponse:
        _, err = _authenticate(authorization)
        if err is not None:
            return err
        data = [{"id": "auto", "object": "model", "created": 0, "owned_by": "gateway"}]
        for name, pcfg in svc.provider_configs.items():
            data.append({"id": name, "object": "model", "created": 0, "owned_by": "gateway"})
            data.append({"id": pcfg.model, "object": "model", "created": 0, "owned_by": name})
        return JSONResponse({"object": "list", "data": data})

    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        html = (Path(__file__).resolve().parent / "static" / "dashboard.html").read_text(encoding="utf-8")
        return HTMLResponse(content=html)

    @app.get("/metrics")
    async def metrics() -> Response:
        await svc.refresh_circuit_metrics()
        return Response(content=svc.metrics.render(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/admin/circuits")
    async def circuits() -> dict[str, Any]:
        return await svc.circuit_snapshots()

    @app.get("/admin/logs")
    async def logs(limit: int = 50) -> dict[str, Any]:
        limit = max(1, min(500, limit))
        return {"logs": svc.store.recent(limit=limit), "summary": svc.store.summary()}

    @app.get("/admin/cache")
    async def cache_stats() -> dict[str, Any]:
        return {"stats": dict(svc.cache.stats), "enabled": cfg.cache.enabled}

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: ChatCompletionRequest,
        authorization: str | None = Header(default=None),
        x_request_id: str | None = Header(default=None),
    ) -> Response:
        started = time.perf_counter()
        key_cfg, auth_error = _authenticate(authorization)
        if auth_error is not None:
            return auth_error
        assert key_cfg is not None
        request_id = x_request_id or f"req-{uuid.uuid4().hex[:16]}"
        requested_model = request.model or "auto"

        estimate = svc.estimated_max_cost(request)
        decision = await budgets_backend.reserve(key_cfg, estimate)
        if not decision.allowed:
            if decision.reason == "budget_backend_unavailable":
                status_code, err_type, code = 503, "gateway_error", "budget_backend_unavailable"
            elif decision.reason == "budget_exceeded":
                status_code, err_type, code = 429, "insufficient_quota", "budget_exceeded"
            else:
                status_code, err_type, code = 429, "rate_limit_error", "rate_limit_exceeded"
            svc.metrics.record_budget_rejection(decision.reason)
            await _log_rejection(
                request_id=request_id,
                api_key_id=key_cfg.id,
                requested_model=requested_model,
                status=decision.reason,
                http_status=status_code,
                error_type=code,
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
            headers = _merge_headers(
                decision.headers(),
                {"Retry-After": f"{max(1, int(round(decision.retry_after_s)))}"} if decision.retry_after_s else None,
            )
            message = {
                "rate_limit": f"Rate limit exceeded ({key_cfg.rpm} requests/minute).",
                "budget_exceeded": f"Daily budget (${key_cfg.daily_budget_usd:.4f}) exceeded for this API key.",
                "budget_backend_unavailable": "Budget backend is unavailable; request rejected to avoid unbounded spend.",
            }.get(decision.reason, "Request rejected.")
            return _error_response(status_code, message, err_type=err_type, code=code, headers=headers)

        reservation_id = decision.reservation_id or ""
        if request.stream:
            settled = {"done": False}

            async def on_complete(summary: StreamSummary) -> None:
                if settled["done"]:
                    return
                settled["done"] = True
                if summary.cost_usd > 0:
                    await budgets_backend.settle(reservation_id, summary.cost_usd)
                else:
                    await budgets_backend.refund(reservation_id)

            try:
                opened = await svc.open_stream(
                    request,
                    api_key_id=key_cfg.id,
                    request_id=request_id,
                    on_complete=on_complete,
                )
            except GatewayError as exc:
                await budgets_backend.refund(reservation_id)
                snap = await budgets_backend.snapshot(key_cfg)
                headers = _merge_headers(
                    _post_settle_budget_headers(decision, snap),
                    exc_gateway_headers(exc),
                    exc_retry_header(exc),
                    {"X-Request-Id": request_id},
                )
                return JSONResponse(status_code=exc.status_code, content=exc.body(), headers=headers)
            headers = _merge_headers(
                {"X-Request-Id": request_id},
                opened.headers,
                decision.headers(),
            )
            return StreamingResponse(opened.events, media_type="text/event-stream", headers=headers)

        try:
            outcome = await svc.complete(request, api_key_id=key_cfg.id, request_id=request_id)
        except GatewayError as exc:
            await budgets_backend.refund(reservation_id)
            snap = await budgets_backend.snapshot(key_cfg)
            headers = _merge_headers(
                _post_settle_budget_headers(decision, snap),
                exc_gateway_headers(exc),
                exc_retry_header(exc),
                {"X-Request-Id": request_id},
            )
            return JSONResponse(status_code=exc.status_code, content=exc.body(), headers=headers)

        await budgets_backend.settle(reservation_id, outcome.cost_usd)
        snapshot = await budgets_backend.snapshot(key_cfg)
        headers = _merge_headers(
            {"X-Request-Id": request_id},
            outcome.headers,
            _post_settle_budget_headers(decision, snapshot),
        )
        return JSONResponse(status_code=200, content=outcome.body, headers=headers)

    return app


def exc_retry_header(exc: GatewayError) -> dict[str, str] | None:
    if exc.retry_after_s is not None:
        return {"Retry-After": str(max(1, int(round(exc.retry_after_s))))}
    return None


def _safe_header(value: str) -> str:
    return value.encode("ascii", errors="replace").decode("ascii").replace("\r", " ").replace("\n", " ")


def exc_gateway_headers(exc: GatewayError) -> dict[str, str]:
    """Gateway diagnostics attached to error responses, mirroring success headers."""
    providers_contacted = {
        t.get("provider") for t in exc.trace if t.get("outcome") in {"error", "skipped_circuit_open"}
    }
    fallback_used = len(providers_contacted) > 1 or any(t.get("outcome") == "skipped_circuit_open" for t in exc.trace)
    return {
        "X-Gateway-Provider": _safe_header(exc.provider or "none"),
        "X-Gateway-Served-By": "none",
        "X-Gateway-Cache": "MISS",
        "X-Gateway-Cache-Hit": "false",
        "X-Gateway-Fallback-Used": "true" if fallback_used else "false",
        "X-Gateway-Attempts": str(exc.attempts),
    }


def main() -> None:  # pragma: no cover - exercised via uvicorn CLI
    import uvicorn

    host = os.environ.get("GATEWAY_HOST", "127.0.0.1")
    port = int(os.environ.get("GATEWAY_PORT", "8001"))
    uvicorn.run(create_app(), host=host, port=port, log_level=os.environ.get("GATEWAY_LOG_LEVEL", "info"))


if __name__ == "__main__":  # pragma: no cover
    main()
