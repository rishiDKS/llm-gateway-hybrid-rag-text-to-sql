from __future__ import annotations

import json

import httpx
import pytest

from gateway.config import ProviderConfig
from gateway.providers.openai_compat import OpenAICompatProvider
from gateway.providers.base import ProviderError


def sse_response(lines: list[str], status: int = 200) -> httpx.Response:
    body = "".join(f"{line}\n\n" for line in lines).encode("utf-8")
    return httpx.Response(status, headers={"content-type": "text/event-stream"}, content=body)


def provider_with(handler, **kwargs) -> OpenAICompatProvider:
    cfg = ProviderConfig(
        name="strong",
        base_url="http://upstream.test/v1/",
        model="upstream-model",
        api_key="sk-upstream",
        input_cost_per_1m=2.0,
        output_cost_per_1m=8.0,
        extra_headers={"X-Custom": "yes"},
        **kwargs,
    )
    transport = httpx.MockTransport(handler)
    return OpenAICompatProvider(cfg, transport=transport)


async def test_chat_sends_model_auth_and_parses_usage():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["custom"] = request.headers.get("x-custom")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "upstream-model-2026",
                "choices": [{"message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
            },
        )

    p = provider_with(handler)
    result = await p.chat({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "stream_options": {"include_usage": True}}, timeout_s=5)
    await p.aclose()
    assert seen["url"] == "http://upstream.test/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-upstream"
    assert seen["custom"] == "yes"
    assert seen["body"]["model"] == "upstream-model"
    assert seen["body"]["stream"] is False
    assert "stream_options" not in seen["body"]
    assert result.content == "hello"
    assert result.model == "upstream-model-2026"
    assert result.provider == "strong"
    assert (result.prompt_tokens, result.completion_tokens) == (12, 3)
    assert result.finish_reason == "stop"


async def test_chat_estimates_usage_when_upstream_omits_it():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "abcdefgh"}}]})

    p = provider_with(handler)
    result = await p.chat({"messages": [{"role": "user", "content": "hello world " * 10}], "max_tokens": 5}, timeout_s=5)
    await p.aclose()
    assert result.prompt_tokens > 10
    assert result.completion_tokens >= 1
    assert result.finish_reason == "stop"
    assert result.model == "upstream-model"


@pytest.mark.parametrize(
    "status,err_type,retryable",
    [(503, "upstream_5xx", True), (500, "upstream_5xx", True), (429, "rate_limit", True), (400, "invalid_request", False), (401, "upstream_auth", False), (404, "upstream_not_found", False)],
)
async def test_error_classification(status, err_type, retryable):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": f"boom {status}"}}, headers={"Retry-After": "1.5"})

    p = provider_with(handler)
    with pytest.raises(ProviderError) as info:
        await p.chat({"messages": [{"role": "user", "content": "hi"}]}, timeout_s=5)
    await p.aclose()
    err = info.value
    assert err.status_code == status
    assert err.error_type == err_type
    assert err.retryable is retryable
    assert f"boom {status}" in err.message
    if status == 429:
        assert err.retry_after_s == 1.5


async def test_timeout_maps_to_retryable_timeout_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    p = provider_with(handler)
    with pytest.raises(ProviderError) as info:
        await p.chat({"messages": [{"role": "user", "content": "hi"}]}, timeout_s=0.1)
    await p.aclose()
    assert info.value.error_type == "timeout" and info.value.retryable is True


async def test_malformed_response_is_retryable_bad_response():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    p = provider_with(handler)
    with pytest.raises(ProviderError) as info:
        await p.chat({"messages": [{"role": "user", "content": "hi"}]}, timeout_s=5)
    await p.aclose()
    assert info.value.error_type == "bad_response" and info.value.retryable is True


async def test_stream_chat_normalizes_deltas_usage_and_done():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is True and body["model"] == "upstream-model"
        return sse_response(
            [
                'data: {"choices":[{"delta":{"role":"assistant","content":""},"finish_reason":null}]}',
                ": keep-alive comment",
                'data: {"choices":[{"delta":{"content":"Hel"},"finish_reason":null}]}',
                'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":null}]}',
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
                'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}',
                "data: [DONE]",
            ]
        )

    p = provider_with(handler)
    events = [e async for e in p.stream_chat({"messages": [{"role": "user", "content": "hi"}], "stream": True}, timeout_s=5)]
    await p.aclose()
    assert "".join(e.content or "" for e in events) == "Hello"
    assert events[0].role == "assistant"
    assert [e.finish_reason for e in events if e.finish_reason] == ["stop"]
    assert [e.usage for e in events if e.usage] == [{"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}]


async def test_stream_chat_surfaces_http_error_before_any_event():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "down"}})

    p = provider_with(handler)
    with pytest.raises(ProviderError) as info:
        async for _ in p.stream_chat({"messages": [{"role": "user", "content": "hi"}], "stream": True}, timeout_s=5):
            pass
    await p.aclose()
    assert info.value.status_code == 503 and info.value.retryable is True


async def test_stream_chat_surfaces_in_stream_error_event():
    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(['data: {"error":{"message":"engine crashed"}}'])

    p = provider_with(handler)
    with pytest.raises(ProviderError) as info:
        async for _ in p.stream_chat({"messages": [{"role": "user", "content": "hi"}], "stream": True}, timeout_s=5):
            pass
    await p.aclose()
    assert info.value.error_type == "upstream_stream_error"
