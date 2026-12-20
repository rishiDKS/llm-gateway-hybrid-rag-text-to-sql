"""OpenAI-compatible provider adapter (hosted APIs, Ollama, llama.cpp, vLLM...)."""

from __future__ import annotations

import json
import time
from typing import Any, AsyncIterator

import httpx

from ..config import ProviderConfig
from ..tokens import count_message_tokens, count_text_tokens
from .base import BaseProvider, CompletionResult, ProviderError, StreamEvent


def _estimate_prompt_tokens(payload: dict[str, Any]) -> int:
    messages = payload.get("messages") or []
    total = count_message_tokens(messages)
    for key in ("tools", "functions"):
        if payload.get(key):
            total += count_text_tokens(json.dumps(payload[key], ensure_ascii=False))
    return total


def _parse_retry_after(headers: httpx.Headers) -> float | None:
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


class OpenAICompatProvider(BaseProvider):
    def __init__(self, config: ProviderConfig, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.config = config
        self.name = config.name
        self.model = config.model
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                transport=self._transport,
                limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
                follow_redirects=False,
            )
        return self._client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        headers.update(self.config.extra_headers)
        return headers

    def _url(self) -> str:
        return self.config.base_url.rstrip("/") + "/chat/completions"

    def _upstream_payload(self, payload: dict[str, Any], *, stream: bool) -> dict[str, Any]:
        body = dict(payload)
        body["model"] = self.config.model
        body["stream"] = stream
        if not stream:
            body.pop("stream_options", None)
        return body

    def _error_from_response(self, resp: httpx.Response, body_text: str) -> ProviderError:
        status = resp.status_code
        detail = body_text[:600]
        try:
            parsed = resp.json()
            if isinstance(parsed, dict):
                err = parsed.get("error")
                if isinstance(err, dict):
                    detail = str(err.get("message") or detail)
                elif isinstance(err, str):
                    detail = err
        except Exception:
            pass
        retry_after = _parse_retry_after(resp.headers)
        if status == 429:
            err_type, retryable = "rate_limit", True
        elif status >= 500:
            err_type, retryable = "upstream_5xx", True
        elif status in (408, 409, 425):
            err_type, retryable = "upstream_retryable", True
        elif status in (401, 403):
            err_type, retryable = "upstream_auth", False
        elif status == 404:
            err_type, retryable = "upstream_not_found", False
        else:
            err_type, retryable = "invalid_request", False
        return ProviderError(
            f"{self.name} returned HTTP {status}: {detail}",
            status_code=status,
            error_type=err_type,
            retryable=retryable,
            retry_after_s=retry_after,
            provider=self.name,
        )

    @staticmethod
    def _network_error(exc: Exception, provider: str) -> ProviderError:
        if isinstance(exc, httpx.TimeoutException):
            return ProviderError(f"{provider} timed out: {exc}", error_type="timeout", retryable=True, provider=provider)
        return ProviderError(f"{provider} connection error: {exc}", error_type="network", retryable=True, provider=provider)

    async def chat(self, payload: dict[str, Any], *, timeout_s: float) -> CompletionResult:
        body = self._upstream_payload(payload, stream=False)
        started = time.perf_counter()
        try:
            resp = await self._get_client().post(
                self._url(),
                json=body,
                headers=self._headers(),
                timeout=httpx.Timeout(timeout_s, connect=min(10.0, timeout_s)),
            )
        except httpx.HTTPError as exc:
            raise self._network_error(exc, self.name) from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        if resp.status_code >= 400:
            raise self._error_from_response(resp, resp.text)
        try:
            data = resp.json()
            choice = data["choices"][0]
            message = choice.get("message") or {}
            content = message.get("content")
            if content is None:
                content = ""
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(
                f"{self.name} returned a malformed completion: {exc}",
                error_type="bad_response",
                retryable=True,
                provider=self.name,
            ) from exc

        usage = data.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        prompt_tokens = int(prompt_tokens) if isinstance(prompt_tokens, (int, float)) else _estimate_prompt_tokens(body)
        completion_tokens = (
            int(completion_tokens) if isinstance(completion_tokens, (int, float)) else count_text_tokens(content)
        )
        return CompletionResult(
            content=content,
            model=str(data.get("model") or self.config.model),
            provider=self.name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=choice.get("finish_reason") or "stop",
            latency_ms=latency_ms,
            raw=data,
        )

    async def stream_chat(self, payload: dict[str, Any], *, timeout_s: float) -> AsyncIterator[StreamEvent]:
        body = self._upstream_payload(payload, stream=True)
        body.setdefault("stream_options", {"include_usage": True})
        headers = self._headers()
        headers["Accept"] = "text/event-stream"
        timeout = httpx.Timeout(timeout_s, connect=min(10.0, timeout_s), read=timeout_s)
        try:
            async with self._get_client().stream(
                "POST", self._url(), json=body, headers=headers, timeout=timeout
            ) as resp:
                if resp.status_code >= 400:
                    raw = (await resp.aread()).decode("utf-8", errors="replace")
                    raise self._error_from_response(resp, raw)
                try:
                    async for line in resp.aiter_lines():
                        line = line.strip()
                        if not line or line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            # Some servers prepend "event:" lines; ignore non-data fields.
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(data, dict) and data.get("error"):
                            err = data["error"]
                            msg = err.get("message") if isinstance(err, dict) else str(err)
                            raise ProviderError(
                                f"{self.name} stream error: {msg}",
                                error_type="upstream_stream_error",
                                retryable=False,
                                provider=self.name,
                            )
                        usage = data.get("usage")
                        norm_usage = None
                        if isinstance(usage, dict) and usage:
                            norm_usage = {
                                k: int(v)
                                for k, v in usage.items()
                                if isinstance(v, (int, float)) and k in ("prompt_tokens", "completion_tokens", "total_tokens")
                            }
                        choices = data.get("choices") or []
                        if not choices:
                            if norm_usage:
                                yield StreamEvent(usage=norm_usage, raw=data)
                            continue
                        choice = choices[0]
                        delta = choice.get("delta") or {}
                        content = delta.get("content")
                        role = delta.get("role")
                        finish = choice.get("finish_reason")
                        if content is not None or role is not None or finish is not None or norm_usage:
                            yield StreamEvent(
                                content=content if isinstance(content, str) else (str(content) if content else None),
                                role=role,
                                finish_reason=finish,
                                usage=norm_usage,
                                raw=data,
                            )
                except httpx.HTTPError as exc:
                    raise self._network_error(exc, self.name) from exc
        except httpx.HTTPError as exc:
            raise self._network_error(exc, self.name) from exc

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
