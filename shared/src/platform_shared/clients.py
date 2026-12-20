"""Synchronous HTTP clients used by the RAG and analyst projects.

The platform intentionally talks over HTTP rather than importing another
project's internals. That keeps each folder independently deployable and makes
the composition visible in traces, logs and architecture diagrams.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

import httpx

DEFAULT_GATEWAY_URL = os.environ.get("GATEWAY_BASE_URL", "http://127.0.0.1:8001/v1")
DEFAULT_RAG_URL = os.environ.get("RAG_BASE_URL", "http://127.0.0.1:8002")
DEFAULT_API_KEY = os.environ.get("GATEWAY_API_KEY", "sk-local-dev")


class LLMClientError(RuntimeError):
    """Raised when the gateway (or a direct OpenAI-compatible endpoint) fails."""

    def __init__(self, message: str, *, status_code: int | None = None, body: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


@dataclass
class LLMResponse:
    content: str
    model: str
    provider: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    latency_ms: float = 0.0
    cache_hit: bool = False
    raw: dict[str, Any] = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)
    cost_usd: float = 0.0
    served_by: str | None = None
    route_reason: str | None = None
    fallback_used: bool = False
    attempts: int = 0

    @property
    def prompt_tokens(self) -> int:
        return int(self.usage.get("prompt_tokens", 0))

    @property
    def completion_tokens(self) -> int:
        return int(self.usage.get("completion_tokens", 0))


class GatewayClient:
    """Minimal OpenAI-compatible client for the Project 1 gateway.

    Works against any OpenAI-compatible server as well (pass `model` and a
    different base URL); RAG/analyst always use it through the gateway.
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        *,
        timeout_s: float = 180.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = (base_url or DEFAULT_GATEWAY_URL).rstrip("/")
        self.api_key = api_key or DEFAULT_API_KEY
        self.timeout_s = timeout_s
        self._transport = transport

    def _client(self) -> httpx.Client:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=self.timeout_s,
            transport=self._transport,
        )

    def chat(
        self,
        messages: Iterable[dict[str, Any]],
        *,
        model: str = "auto",
        temperature: float = 0.0,
        max_tokens: int = 512,
        stop: list[str] | None = None,
        extra: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if stop:
            payload["stop"] = stop
        if extra:
            payload.update(extra)

        started = time.perf_counter()
        try:
            with self._client() as client:
                resp = client.post(
                    "/chat/completions",
                    json=payload,
                    timeout=timeout_s or self.timeout_s,
                )
        except httpx.TimeoutException as exc:
            raise LLMClientError(f"Request timed out after {timeout_s or self.timeout_s}s: {exc}") from exc
        except httpx.HTTPError as exc:
            raise LLMClientError(f"Gateway connection failed: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        if resp.status_code >= 400:
            raise LLMClientError(
                f"Gateway returned HTTP {resp.status_code}: {resp.text[:500]}",
                status_code=resp.status_code,
                body=resp.text,
            )
        try:
            data = resp.json()
            content = data["choices"][0]["message"].get("content") or ""
        except Exception as exc:  # noqa: BLE001
            raise LLMClientError(f"Malformed completion response: {resp.text[:500]}") from exc

        headers = {k.lower(): v for k, v in resp.headers.items()}
        try:
            cost_usd = float(headers.get("x-gateway-cost-usd") or 0.0)
        except ValueError:
            cost_usd = 0.0
        return LLMResponse(
            content=content,
            model=str(data.get("model", model)),
            provider=headers.get("x-gateway-provider"),
            usage={k: int(v) for k, v in (data.get("usage") or {}).items() if isinstance(v, (int, float))},
            latency_ms=latency_ms,
            cache_hit=headers.get("x-gateway-cache-hit", "").lower() == "true",
            raw=data,
            headers=headers,
            cost_usd=cost_usd,
            served_by=headers.get("x-gateway-served-by"),
            route_reason=headers.get("x-gateway-route-reason"),
            fallback_used=headers.get("x-gateway-fallback-used", "").lower() == "true",
            attempts=int(headers.get("x-gateway-attempts") or 0),
        )

    def health(self) -> dict[str, Any]:
        with self._client() as client:
            # /health lives at the server root, one level above /v1
            root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
            resp = client.get(f"{root}/health")
            resp.raise_for_status()
            return resp.json()


class RetrieverError(RuntimeError):
    pass


class RetrieverClient:
    """HTTP client for Project 2's retrieval API."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout_s: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = (base_url or DEFAULT_RAG_URL).rstrip("/")
        self.timeout_s = timeout_s
        self._transport = transport

    def _client(self) -> httpx.Client:
        return httpx.Client(base_url=self.base_url, timeout=self.timeout_s, transport=self._transport)

    def health(self) -> dict[str, Any]:
        try:
            with self._client() as client:
                r = client.get("/health")
                r.raise_for_status()
                return r.json()
        except httpx.HTTPError as exc:
            raise RetrieverError(f"RAG service unreachable at {self.base_url}: {exc}") from exc

    def collections(self) -> list[str]:
        with self._client() as client:
            r = client.get("/v1/collections")
            r.raise_for_status()
            return list(r.json().get("collections", []))

    def retrieve(
        self,
        query: str,
        *,
        collection: str = "k8s_docs",
        mode: str = "hybrid_rerank",
        top_k: int = 5,
        candidate_k: int = 30,
        rerank_k: int = 20,
        rewrite: bool | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": query,
            "collection": collection,
            "mode": mode,
            "top_k": top_k,
            "candidate_k": candidate_k,
            "rerank_k": rerank_k,
        }
        if rewrite is not None:
            payload["rewrite"] = rewrite
        if extra:
            payload.update(extra)
        try:
            with self._client() as client:
                r = client.post("/v1/retrieve", json=payload)
        except httpx.HTTPError as exc:
            raise RetrieverError(f"RAG retrieve failed: {exc}") from exc
        if r.status_code >= 400:
            raise RetrieverError(f"RAG retrieve HTTP {r.status_code}: {r.text[:400]}")
        return r.json()

    def answer(
        self,
        query: str,
        *,
        collection: str = "k8s_docs",
        mode: str = "hybrid_rerank",
        top_k: int = 5,
        rewrite: bool = False,
        model: str = "strong",
    ) -> dict[str, Any]:
        payload = {
            "query": query,
            "collection": collection,
            "mode": mode,
            "top_k": top_k,
            "rewrite": rewrite,
            "model": model,
        }
        try:
            with self._client() as client:
                r = client.post("/v1/answer", json=payload, timeout=240.0)
        except httpx.HTTPError as exc:
            raise RetrieverError(f"RAG answer failed: {exc}") from exc
        if r.status_code >= 400:
            raise RetrieverError(f"RAG answer HTTP {r.status_code}: {r.text[:400]}")
        return r.json()
