from __future__ import annotations

import hashlib
import json
from typing import Any

import httpx
import pytest

from conftest import AUTH, FakeProvider, Harness, chat_body, make_config
from gateway.budgets import InMemoryBudgetBackend
from gateway.cache import GatewayCache
from gateway.config import ApiKeyConfig
from gateway.core import GatewayService
from gateway.storage import RequestLog, SQLiteStore

CHEAP_PROMPT_COST = 11 * 0.15 / 1_000_000
CHEAP_COMPLETION_COST = 7 * 0.60 / 1_000_000
CHEAP_COST = CHEAP_PROMPT_COST + CHEAP_COMPLETION_COST
STRONG_COST = 11 * 2.0 / 1_000_000 + 7 * 8.0 / 1_000_000


def parse_sse(text: str) -> tuple[list[dict[str, Any]], bool]:
    events: list[dict[str, Any]] = []
    done = False
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            continue
        events.append(json.loads(data))
    return events, done


def stream_text(events: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for e in events:
        for choice in e.get("choices") or []:
            piece = (choice.get("delta") or {}).get("content")
            if piece:
                parts.append(piece)
    return "".join(parts)


class RecordingStore:
    def __init__(self) -> None:
        self.records: list[RequestLog] = []

    async def log(self, record: RequestLog) -> None:
        self.records.append(record)

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        return [r.to_row() for r in self.records[-limit:]]

    def summary(self) -> dict[str, Any]:
        return {"total_requests": len(self.records)}

    async def aclose(self) -> None:
        return None


class FakeEmbedder:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors

    async def embed(self, text: str) -> list[float]:
        return self.vectors[text]


# --------------------------------------------------------------------- auth


async def test_auth_required_and_invalid_keys(harness: Harness):
    async with harness.client() as c:
        r = await c.post("/v1/chat/completions", json=chat_body())
        assert r.status_code == 401
        assert r.json()["error"]["type"] == "authentication_error"
        assert r.json()["error"]["code"] == "missing_api_key"
        assert r.headers["www-authenticate"] == "Bearer"
        r = await c.post("/v1/chat/completions", json=chat_body(), headers={"Authorization": "Bearer sk-wrong"})
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "invalid_api_key"
        r = await c.get("/v1/models")
        assert r.status_code == 401
        r = await c.get("/v1/models", headers=AUTH)
        assert r.status_code == 200
        ids = [m["id"] for m in r.json()["data"]]
        assert {"auto", "strong", "cheap", "fake-strong-model", "fake-cheap-model"} <= set(ids)
        r = await c.get("/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"
        assert harness.strong.calls == [] and harness.cheap.calls == []


# --------------------------------------------------------------- basic calls


async def test_routed_classification_uses_cheap_provider(harness: Harness):
    async with harness.client() as c:
        r = await c.post("/v1/chat/completions", json=chat_body("Classify the sentiment: I loved it."), headers=AUTH)
        assert r.status_code == 200
        data = r.json()
        assert data["object"] == "chat.completion"
        assert data["choices"][0]["message"]["content"] == "answer-from-cheap"
        assert data["choices"][0]["finish_reason"] == "stop"
        assert data["usage"] == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
        assert len(harness.cheap.calls) == 1 and harness.strong.calls == []
        # upstream payload normalized (adapter injects provider model + stream flag)
        upstream = harness.cheap.calls[0]["payload"]
        assert upstream["max_tokens"] == 32
        assert upstream["temperature"] == 0.0
        assert "stream" not in upstream or upstream["stream"] is False
        # gateway headers
        assert r.headers["x-gateway-provider"] == "cheap"
        assert r.headers["x-gateway-served-by"] == "cheap"
        assert r.headers["x-gateway-cache"] == "MISS"
        assert r.headers["x-gateway-fallback-used"] == "false"
        assert r.headers["x-gateway-attempts"] == "1"
        assert float(r.headers["x-gateway-cost-usd"]) == pytest.approx(CHEAP_COST, rel=1e-3)
        assert r.headers["x-gateway-route-reason"]
        assert r.headers["x-request-id"].startswith("req-")
        meta = data["gateway"]
        assert meta["policy"] == "routed" and meta["provider"] == "cheap"
        assert meta["cost_usd"] == pytest.approx(CHEAP_COST, rel=1e-4)
        # budget headers after settle
        assert float(r.headers["x-ratelimit-remaining-requests"]) == 599.0
        assert r.headers["x-budget-limit-usd"] == "25.000000"


async def test_math_prompt_routes_to_strong(harness: Harness):
    async with harness.client() as c:
        r = await c.post(
            "/v1/chat/completions",
            json=chat_body("If Ana has 3 apples and buys 4 more, how many apples does she have in total?"),
            headers=AUTH,
        )
        assert r.status_code == 200
        assert r.headers["x-gateway-provider"] == "strong"
        assert "how many" in r.json()["gateway"]["route_reason"]
        assert len(harness.strong.calls) == 1 and harness.cheap.calls == []


async def test_policies_change_routing(harness: Harness):
    async with harness.client() as c:
        for policy, expected in (("always_strong", "strong"), ("always_cheap", "cheap")):
            harness.config.routing.policy = policy
            harness.service.router.config.policy = policy
            r = await c.post("/v1/chat/completions", json=chat_body("How many?"), headers=AUTH)
            assert r.headers["x-gateway-provider"] == expected
            assert r.json()["gateway"]["policy"] == policy


async def test_explicit_model_and_unknown_model(harness: Harness):
    async with harness.client() as c:
        r = await c.post("/v1/chat/completions", json=chat_body("hello", model="strong"), headers=AUTH)
        assert r.status_code == 200 and r.headers["x-gateway-provider"] == "strong"
        r = await c.post("/v1/chat/completions", json=chat_body("hello", model="fake-cheap-model"), headers=AUTH)
        assert r.status_code == 200 and r.headers["x-gateway-provider"] == "cheap"
        r = await c.post("/v1/chat/completions", json=chat_body("hello", model="gpt-9000"), headers=AUTH)
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "model_not_found"
        assert r.json()["error"]["type"] == "invalid_request_error"


async def test_validation_errors_are_openai_shaped(harness: Harness):
    async with harness.client() as c:
        r = await c.post("/v1/chat/completions", json={"model": "auto", "messages": []}, headers=AUTH)
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "invalid_request"
        r = await c.post("/v1/chat/completions", json=chat_body(n=2), headers=AUTH)
        assert r.status_code == 400
        r = await c.post("/v1/chat/completions", json=chat_body(temperature=3.0), headers=AUTH)
        assert r.status_code == 400
        r = await c.post("/v1/chat/completions", json={"messages": "hi"}, headers=AUTH)
        assert r.status_code == 400
        assert harness.cheap.calls == [] and harness.strong.calls == []


# ----------------------------------------------------- retries and fallback


async def test_retries_then_fallback_to_cheap():
    store = RecordingStore()
    h = Harness(store=store)
    h.strong.behaviors = ["always_fail"]
    try:
        async with h.client() as c:
            r = await c.post("/v1/chat/completions", json=chat_body("How many apples altogether?"), headers=AUTH)
            assert r.status_code == 200
            assert r.headers["x-gateway-provider"] == "cheap"
            assert r.headers["x-gateway-served-by"] == "cheap"
            assert r.headers["x-gateway-fallback-used"] == "true"
            assert r.headers["x-gateway-attempts"] == "4"
            assert len(h.strong.calls) == 3
            assert len(h.cheap.calls) == 1
            rec = store.records[-1]
            assert rec.status == "ok" and rec.fallback_used is True and rec.attempts == 4
            trace = rec.attempt_trace
            assert [t["outcome"] for t in trace] == ["error", "error", "error", "success"]
            assert all(t["provider"] == "strong" for t in trace[:3])
            assert trace[-1]["provider"] == "cheap"
            assert all(t["backoff_s"] is not None for t in trace[:2])
            assert trace[2]["backoff_s"] is None  # exhausted provider, no sleep before fallback
    finally:
        await h.aclose()


async def test_retry_then_success_same_provider():
    h = Harness()
    h.cheap.behaviors = ["503", "429", "ok"]
    try:
        async with h.client() as c:
            r = await c.post("/v1/chat/completions", json=chat_body("Classify sentiment: nice"), headers=AUTH)
            assert r.status_code == 200
            assert r.headers["x-gateway-provider"] == "cheap"
            assert r.headers["x-gateway-fallback-used"] == "false"
            assert r.headers["x-gateway-attempts"] == "3"
            assert len(h.cheap.calls) == 3 and h.strong.calls == []
    finally:
        await h.aclose()


async def test_non_retryable_400_is_returned_without_fallback():
    store = RecordingStore()
    h = Harness(store=store)
    h.strong.behaviors = ["400"]
    try:
        async with h.client() as c:
            r = await c.post("/v1/chat/completions", json=chat_body("hello", model="strong"), headers=AUTH)
            assert r.status_code == 400
            assert r.json()["error"]["code"] == "upstream_invalid_request"
            assert len(h.strong.calls) == 1 and h.cheap.calls == []
            assert store.records[-1].status == "error" and store.records[-1].http_status == 400
    finally:
        await h.aclose()


async def test_non_retryable_401_becomes_502_without_fallback():
    h = Harness()
    h.strong.behaviors = ["401"]
    try:
        async with h.client() as c:
            r = await c.post("/v1/chat/completions", json=chat_body("hello", model="strong"), headers=AUTH)
            assert r.status_code == 502
            assert r.json()["error"]["code"] == "upstream_auth"
            assert len(h.strong.calls) == 1 and h.cheap.calls == []
    finally:
        await h.aclose()


async def test_all_providers_fail_returns_503_and_refunds_budget():
    store = RecordingStore()
    h = Harness(store=store)
    h.strong.behaviors = ["always_fail"]
    h.cheap.behaviors = ["always_fail"]
    try:
        async with h.client() as c:
            r = await c.post("/v1/chat/completions", json=chat_body("calculate 2+2"), headers=AUTH)
            assert r.status_code == 503
            body = r.json()
            assert body["error"]["code"] == "all_providers_failed"
            assert len(h.strong.calls) == 3 and len(h.cheap.calls) == 3
            assert r.headers["x-gateway-attempts"] == "6"
            rec = store.records[-1]
            assert rec.status == "error" and rec.attempts == 6 and rec.fallback_used is True
            snap = await h.budgets.snapshot(h.config.api_keys[0])
            assert snap["spent_usd"] == 0.0 and snap["reserved_usd"] == 0.0
            assert r.headers["x-budget-remaining-usd"] == "25.000000"
    finally:
        await h.aclose()


async def test_circuit_breaker_opens_and_skips_failing_provider():
    cfg = make_config(retry_attempts=1, failure_threshold=3)
    store = RecordingStore()
    h = Harness(config=cfg, store=store)
    h.strong.behaviors = ["always_fail"]
    try:
        async with h.client() as c:
            for i in range(5):
                r = await c.post("/v1/chat/completions", json=chat_body("How many apples altogether?"), headers=AUTH)
                assert r.status_code == 200
                assert r.headers["x-gateway-provider"] == "cheap"
                assert r.headers["x-gateway-fallback-used"] == "true"
            # 3 failures open the circuit; the last 2 requests never call strong.
            assert len(h.strong.calls) == 3
            assert len(h.cheap.calls) == 5
            circuits = (await c.get("/admin/circuits")).json()
            assert circuits["strong"]["state"] == "open"
            assert circuits["strong"]["failures"] == 3
            assert circuits["strong"]["cooldown_remaining_s"] > 0
            assert circuits["cheap"]["state"] == "closed"
            trace_after_open = store.records[-1].attempt_trace
            assert trace_after_open[0]["outcome"] == "skipped_circuit_open"
            assert store.records[-1].attempts == 1
            # metrics reflect open circuit
            metrics = (await c.get("/metrics")).text
            assert 'gateway_circuit_state{provider="strong"} 2.0' in metrics
            assert 'gateway_fallbacks_total{from_provider="strong",to_provider="cheap"}' in metrics
    finally:
        await h.aclose()


async def test_circuit_half_open_recovery(harness: Harness):
    # Force strong open, then move its clock forward beyond cooldown.
    breaker = harness.service.breakers["strong"]
    await breaker.force_state("open")
    real_clock = breaker._clock
    breaker._clock = lambda: real_clock() + 100.0
    harness.strong.default = "ok"
    try:
        async with harness.client() as c:
            r = await c.post("/v1/chat/completions", json=chat_body("calculate 3*3"), headers=AUTH)
            assert r.status_code == 200
            assert r.headers["x-gateway-provider"] == "strong"
            assert r.headers["x-gateway-fallback-used"] == "false"
            snap = (await c.get("/admin/circuits")).json()["strong"]
            assert snap["state"] == "closed" and snap["failures"] == 0
    finally:
        await harness.aclose()


# --------------------------------------------------------------------- cache


async def test_exact_cache_hits_only_for_temperature_zero():
    cfg = make_config(cache_enabled=True)
    h = Harness(config=cfg)
    try:
        async with h.client() as c:
            body = chat_body("Classify sentiment: I really enjoyed this movie.", max_tokens=16)
            r1 = await c.post("/v1/chat/completions", json=body, headers=AUTH)
            assert r1.status_code == 200 and r1.headers["x-gateway-cache"] == "MISS"
            assert len(h.cheap.calls) == 1
            r2 = await c.post("/v1/chat/completions", json=body, headers=AUTH)
            assert r2.status_code == 200
            assert r2.headers["x-gateway-cache"] == "HIT"
            assert r2.headers["x-gateway-cache-match"] == "exact"
            assert r2.headers["x-gateway-served-by"] == "cache"
            assert r2.headers["x-gateway-provider"] == "cheap"
            assert float(r2.headers["x-gateway-cost-usd"]) == 0.0
            assert r2.headers["x-gateway-attempts"] == "0"
            assert r2.json()["choices"][0]["message"]["content"] == "answer-from-cheap"
            assert r2.json()["gateway"]["cache_hit"] is True
            assert r2.json()["gateway"]["input_tokens_saved"] == 11
            assert r2.json()["gateway"]["output_tokens_saved"] == 7
            assert len(h.cheap.calls) == 1  # no new upstream call

            # non-zero temperature bypasses cache
            hot = dict(body, temperature=0.7)
            r3 = await c.post("/v1/chat/completions", json=hot, headers=AUTH)
            r4 = await c.post("/v1/chat/completions", json=hot, headers=AUTH)
            assert r3.headers["x-gateway-cache"] == "MISS" and r4.headers["x-gateway-cache"] == "MISS"
            assert len(h.cheap.calls) == 3
            # default temperature (unset) is treated as non-deterministic
            r5 = await c.post("/v1/chat/completions", json={"model": "auto", "messages": [{"role": "user", "content": "Classify sentiment: fine"}]}, headers=AUTH)
            assert r5.headers["x-gateway-cache"] == "MISS"
            # max_tokens is part of the key
            r6 = await c.post("/v1/chat/completions", json=dict(body, max_tokens=17), headers=AUTH)
            assert r6.headers["x-gateway-cache"] == "MISS"

            stats = (await c.get("/admin/cache")).json()["stats"]
            assert stats["exact_hits"] == 1
            assert stats["stores"] == 2  # only deterministic (temperature=0) requests are stored
            assert stats["skipped"] == 3  # r3, r4 (temperature=0.7) and r5 (default temperature)
            health = (await c.get("/health")).json()
            assert health["cache"]["enabled"] is True and health["cache"]["stats"]["exact_hits"] == 1
    finally:
        await h.aclose()


async def test_failed_requests_are_not_cached():
    cfg = make_config(cache_enabled=True, retry_attempts=1)
    h = Harness(config=cfg)
    h.cheap.behaviors = ["503"]
    try:
        async with h.client() as c:
            body = chat_body("Classify sentiment: hmm")
            r = await c.post("/v1/chat/completions", json=body, headers=AUTH)
            assert r.status_code == 200
            # routed to cheap; cheap failed; fell back to strong and cached strong's answer
            assert r.headers["x-gateway-provider"] == "strong"
            r2 = await c.post("/v1/chat/completions", json=body, headers=AUTH)
            assert r2.headers["x-gateway-cache"] == "HIT"
            assert r2.headers["x-gateway-provider"] == "strong"
            assert r2.json()["choices"][0]["message"]["content"] == "answer-from-strong"
    finally:
        await h.aclose()


async def test_cache_does_not_cache_errors():
    cfg = make_config(cache_enabled=True, retry_attempts=1)
    h = Harness(config=cfg)
    h.cheap.behaviors = ["always_fail"]
    h.strong.behaviors = ["always_fail"]
    try:
        async with h.client() as c:
            body = chat_body("Classify sentiment: nope")
            r = await c.post("/v1/chat/completions", json=body, headers=AUTH)
            assert r.status_code == 503
            r2 = await c.post("/v1/chat/completions", json=body, headers=AUTH)
            assert r2.status_code == 503
            assert r2.headers["x-gateway-cache"] == "MISS"
            assert len(h.cheap.calls) == 2
    finally:
        await h.aclose()


async def test_semantic_cache_opt_in_with_threshold():
    cfg = make_config(cache_enabled=True, semantic_enabled=True)
    # vectors: A=(1,0), B≈A (similarity ~0.995), C orthogonal (0,1)
    embedder = FakeEmbedder(
        {
            "What is the refund policy for damaged items?": [1.0, 0.0],
            "Whats the refund policy for damaged items?": [0.995, 0.1],
            "Write a haiku about autumn leaves.": [0.0, 1.0],
        }
    )
    cache = GatewayCache(cfg.cache, embedder=embedder)
    h = Harness(config=cfg, cache=cache)
    try:
        async with h.client() as c:
            a = await c.post(
                "/v1/chat/completions",
                json=chat_body("What is the refund policy for damaged items?"),
                headers=AUTH,
            )
            assert a.headers["x-gateway-cache"] == "MISS"
            assert len(h.cheap.calls) == 1

            b = await c.post(
                "/v1/chat/completions",
                json=chat_body("Whats the refund policy for damaged items?"),
                headers=AUTH,
            )
            assert b.status_code == 200
            assert b.headers["x-gateway-cache"] == "HIT"
            assert b.headers["x-gateway-cache-match"] == "semantic"
            assert b.json()["gateway"]["cache_similarity"] >= 0.93 or b.json()["gateway"]["cache_similarity"] >= 0.9
            assert b.json()["gateway"]["cache_match"] == "semantic"
            assert float(b.headers["x-gateway-cost-usd"]) == 0.0
            assert len(h.cheap.calls) == 1

            d = await c.post(
                "/v1/chat/completions",
                json=chat_body("Write a haiku about autumn leaves."),
                headers=AUTH,
            )
            assert d.headers["x-gateway-cache"] == "MISS"
            assert len(h.cheap.calls) == 2
            stats = (await c.get("/admin/cache")).json()["stats"]
            assert stats["semantic_hits"] == 1 and stats["exact_hits"] == 0
    finally:
        await h.aclose()


async def test_semantic_cache_disabled_by_default():
    cfg = make_config(cache_enabled=True)
    cache = GatewayCache(cfg.cache)
    assert cache.semantic is None and cache.embedder is None
    assert cache.config.semantic.enabled is False


# -------------------------------------------------------- JSON escalation


async def test_invalid_json_on_cheap_escalates_to_strong():
    store = RecordingStore()
    cfg = make_config()
    h = Harness(config=cfg, store=store)

    def strong_json(payload: dict[str, Any]) -> str:
        return json.dumps({"sentiment": "positive"})

    h.strong.content = strong_json
    h.cheap.content = "This is definitely not JSON"
    try:
        async with h.client() as c:
            body = chat_body("hello there, respond in json", response_format={"type": "json_object"})
            # No classification/reasoning keyword -> initially routed to cheap.
            r = await c.post("/v1/chat/completions", json=body, headers=AUTH)
            assert r.status_code == 200
            assert r.headers["x-gateway-provider"] == "strong"
            assert r.headers["x-gateway-fallback-used"] == "true"
            assert r.headers["x-gateway-attempts"] == "2"
            assert "escalated cheap->strong" in r.json()["gateway"]["route_reason"]
            content = r.json()["choices"][0]["message"]["content"]
            assert json.loads(content) == {"sentiment": "positive"}
            # cost includes both the cheap attempt and the strong retry
            assert r.json()["gateway"]["cost_usd"] == pytest.approx(CHEAP_COST + STRONG_COST, rel=1e-4)
            assert len(h.cheap.calls) == 1 and len(h.strong.calls) == 1
            rec = store.records[-1]
            assert rec.attempts == 2 and rec.fallback_used is True
            assert any(t.get("escalation") == "invalid_json" for t in rec.attempt_trace)
    finally:
        await h.aclose()


async def test_valid_json_on_cheap_does_not_escalate():
    h = Harness()
    h.cheap.content = json.dumps({"ok": True})
    h.strong.content = json.dumps({"ok": False})
    try:
        async with h.client() as c:
            body = chat_body("hello there, respond in json", response_format={"type": "json_object"})
            r = await c.post("/v1/chat/completions", json=body, headers=AUTH)
            assert r.headers["x-gateway-provider"] == "cheap"
            assert r.headers["x-gateway-fallback-used"] == "false"
            assert len(h.cheap.calls) == 1 and h.strong.calls == []
    finally:
        await h.aclose()


async def test_json_escalation_keeps_cheap_when_strong_unavailable():
    cfg = make_config(retry_attempts=1)
    h = Harness(config=cfg)
    h.cheap.content = "not json"
    h.strong.behaviors = ["always_fail"]
    try:
        async with h.client() as c:
            body = chat_body("hello there, respond in json", response_format={"type": "json_object"})
            r = await c.post("/v1/chat/completions", json=body, headers=AUTH)
            assert r.status_code == 200
            assert r.headers["x-gateway-provider"] == "cheap"
            assert "escalation unavailable" in r.json()["gateway"]["route_reason"]
            assert r.json()["choices"][0]["message"]["content"] == "not json"
            assert len(h.cheap.calls) == 1 and len(h.strong.calls) == 1
    finally:
        await h.aclose()


# ----------------------------------------------------------------- streaming


async def test_streaming_success_with_usage(harness: Harness):
    async with harness.client() as c:
        body = chat_body("hello streaming world", model="cheap", stream=True, stream_options={"include_usage": True})
        async with c.stream("POST", "/v1/chat/completions", json=body, headers=AUTH) as r:
            assert r.status_code == 200
            assert r.headers["content-type"].startswith("text/event-stream")
            assert r.headers["x-gateway-provider"] == "cheap"
            assert r.headers["x-gateway-cache"] == "BYPASS"
            assert r.headers["cache-control"] == "no-cache"
            text = "".join([chunk async for chunk in r.aiter_text()])
        events, done = parse_sse(text)
        assert done is True
        assert stream_text(events) == "answer-from-cheap"
        roles = [e["choices"][0]["delta"].get("role") for e in events if e.get("choices") and e["choices"][0]["delta"].get("role")]
        assert roles == ["assistant"]
        finishes = [e["choices"][0]["finish_reason"] for e in events if e.get("choices") and e["choices"][0].get("finish_reason")]
        assert finishes == ["stop"]
        usage_events = [e for e in events if e.get("usage")]
        assert len(usage_events) == 1
        assert usage_events[0]["usage"] == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
        assert all(e["object"] == "chat.completion.chunk" for e in events)
        assert harness.cheap.stream_calls[0]["payload"]["stream"] is True
        # budget settled via on_complete callback
        snap = await harness.budgets.snapshot(harness.config.api_keys[0])
        assert snap["spent_usd"] == pytest.approx(CHEAP_COST, abs=1e-6)
        assert snap["reserved_usd"] == 0.0


async def test_streaming_without_usage_option_omits_usage_chunk(harness: Harness):
    async with harness.client() as c:
        body = chat_body("hello stream no usage", model="cheap", stream=True)
        async with c.stream("POST", "/v1/chat/completions", json=body, headers=AUTH) as r:
            text = "".join([chunk async for chunk in r.aiter_text()])
        events, done = parse_sse(text)
        assert done
        assert stream_text(events) == "answer-from-cheap"
        assert not any(e.get("usage") for e in events)


async def test_streaming_falls_back_before_first_token():
    store = RecordingStore()
    cfg = make_config(retry_attempts=2)
    h = Harness(config=cfg, store=store)
    h.strong.behaviors = ["always_fail"]
    try:
        async with h.client() as c:
            body = chat_body("How many apples altogether?", stream=True, stream_options={"include_usage": True})
            async with c.stream("POST", "/v1/chat/completions", json=body, headers=AUTH) as r:
                assert r.status_code == 200
                assert r.headers["x-gateway-provider"] == "cheap"
                assert r.headers["x-gateway-fallback-used"] == "true"
                assert r.headers["x-gateway-attempts"] == "3"
                text = "".join([chunk async for chunk in r.aiter_text()])
            events, done = parse_sse(text)
            assert done and stream_text(events) == "answer-from-cheap"
            assert len(h.strong.stream_calls) == 2 and len(h.cheap.stream_calls) == 1
            rec = store.records[-1]
            assert rec.status == "ok" and rec.stream is True and rec.fallback_used is True
            assert rec.ttft_ms is not None
            assert [t["outcome"] for t in rec.attempt_trace] == ["error", "error", "committed"]
            snap = await h.budgets.snapshot(cfg.api_keys[0])
            assert snap["spent_usd"] == pytest.approx(CHEAP_COST, abs=1e-6)
    finally:
        await h.aclose()


async def test_streaming_retry_same_provider_before_first_token():
    h = Harness()
    h.cheap.behaviors = ["stream_error_before", "ok"]
    try:
        async with h.client() as c:
            body = chat_body("hello stream", model="cheap", stream=True)
            async with c.stream("POST", "/v1/chat/completions", json=body, headers=AUTH) as r:
                assert r.status_code == 200
                assert r.headers["x-gateway-provider"] == "cheap"
                assert r.headers["x-gateway-attempts"] == "2"
                assert r.headers["x-gateway-fallback-used"] == "false"
                text = "".join([chunk async for chunk in r.aiter_text()])
            events, done = parse_sse(text)
            assert done and stream_text(events) == "answer-from-cheap"
    finally:
        await h.aclose()


async def test_streaming_all_providers_fail_returns_json_503():
    store = RecordingStore()
    cfg = make_config(retry_attempts=1)
    h = Harness(config=cfg, store=store)
    h.strong.behaviors = ["always_fail"]
    h.cheap.behaviors = ["always_fail"]
    try:
        async with h.client() as c:
            body = chat_body("calculate 2+2", stream=True)
            r = await c.post("/v1/chat/completions", json=body, headers=AUTH)
            assert r.status_code == 503
            assert r.json()["error"]["code"] == "all_providers_failed"
            assert r.headers["content-type"].startswith("application/json")
            assert store.records[-1].stream is True and store.records[-1].status == "error"
            snap = await h.budgets.snapshot(cfg.api_keys[0])
            assert snap["spent_usd"] == 0.0 and snap["reserved_usd"] == 0.0
    finally:
        await h.aclose()


async def test_streaming_error_after_commit_is_partial_and_not_retried():
    store = RecordingStore()
    cfg = make_config(retry_attempts=3)
    h = Harness(config=cfg, store=store)
    h.cheap.content = "abcdefghijklmnopqrstuvwxyz"  # enough chunks for mid-stream error
    h.cheap.behaviors = ["stream_error_after"]
    try:
        async with h.client() as c:
            body = chat_body("hello stream", model="cheap", stream=True)
            async with c.stream("POST", "/v1/chat/completions", json=body, headers=AUTH) as r:
                assert r.status_code == 200
                text = "".join([chunk async for chunk in r.aiter_text()])
            events, done = parse_sse(text)
            assert done is True
            assert stream_text(events) == "abcdefgh"  # chunks 0 and 1 emitted before failure
            error_events = [e for e in events if "error" in e]
            assert len(error_events) == 1
            assert error_events[0]["error"]["code"] == "stream_interrupted"
            assert len(h.cheap.stream_calls) == 1  # no retry after commit
            assert h.strong.stream_calls == []
            rec = store.records[-1]
            assert rec.status == "partial" and rec.error_type == "upstream_stream_error"
            assert rec.fallback_used is False
    finally:
        await h.aclose()


async def test_streaming_400_is_not_retried_or_fallbacked():
    h = Harness()
    h.strong.behaviors = ["400"]
    try:
        async with h.client() as c:
            body = chat_body("hello", model="strong", stream=True)
            r = await c.post("/v1/chat/completions", json=body, headers=AUTH)
            assert r.status_code == 400
            assert r.json()["error"]["code"] == "upstream_invalid_request"
            assert len(h.strong.stream_calls) == 1 and h.cheap.stream_calls == []
    finally:
        await h.aclose()


# -------------------------------------------------------- budgets / limits


async def test_rate_limit_per_key():
    clock = [1020.0]
    cfg = make_config(rpm=2, budget=100.0)
    budgets = InMemoryBudgetBackend(clock=lambda: clock[0])
    store = RecordingStore()
    h = Harness(config=cfg, budgets=budgets, store=store)
    try:
        async with h.client() as c:
            for _ in range(2):
                r = await c.post("/v1/chat/completions", json=chat_body("Classify sentiment: fine"), headers=AUTH)
                assert r.status_code == 200
            r = await c.post("/v1/chat/completions", json=chat_body("Classify sentiment: fine"), headers=AUTH)
            assert r.status_code == 429
            assert r.json()["error"]["code"] == "rate_limit_exceeded"
            assert r.json()["error"]["type"] == "rate_limit_error"
            assert r.headers["retry-after"] == "60"
            assert r.headers["x-ratelimit-remaining-requests"] == "0"
            assert len(h.cheap.calls) == 2
            assert store.records[-1].status == "rate_limit" and store.records[-1].http_status == 429
            # next minute window resets
            clock[0] += 60.0
            r = await c.post("/v1/chat/completions", json=chat_body("Classify sentiment: fine"), headers=AUTH)
            assert r.status_code == 200
            assert r.headers["x-ratelimit-remaining-requests"] == "1"
    finally:
        await h.aclose()


async def test_daily_budget_rejects_before_calling_provider():
    cfg = make_config(budget=0.00001)
    store = RecordingStore()
    h = Harness(config=cfg, store=store)
    try:
        async with h.client() as c:
            r = await c.post("/v1/chat/completions", json=chat_body("calculate 1+1"), headers=AUTH)
            assert r.status_code == 429
            assert r.json()["error"]["code"] == "budget_exceeded"
            assert r.json()["error"]["type"] == "insufficient_quota"
            assert float(r.headers["x-budget-remaining-usd"]) == pytest.approx(0.00001)
            assert h.strong.calls == [] and h.cheap.calls == []
            assert store.records[-1].status == "budget_exceeded"
    finally:
        await h.aclose()


async def test_budget_settles_actual_cost_not_reservation():
    clock = [1000.0]
    cfg = make_config(budget=1.0)
    budgets = InMemoryBudgetBackend(clock=lambda: clock[0])
    h = Harness(config=cfg, budgets=budgets)
    try:
        async with h.client() as c:
            for _ in range(3):
                r = await c.post("/v1/chat/completions", json=chat_body("calculate how many"), headers=AUTH)
                assert r.status_code == 200
            snap = await budgets.snapshot(cfg.api_keys[0])
            assert snap["spent_usd"] == pytest.approx(3 * STRONG_COST, abs=1e-7)
            assert snap["reserved_usd"] == 0.0
            assert snap["requests_this_minute"] == 3
    finally:
        await h.aclose()


async def test_separate_keys_have_separate_limits():
    keys = [
        ApiKeyConfig(key="sk-a", id="a", rpm=1, daily_budget_usd=1.0),
        ApiKeyConfig(key="sk-b", id="b", rpm=1, daily_budget_usd=1.0),
    ]
    cfg = make_config(api_keys=keys)
    h = Harness(config=cfg)
    try:
        async with h.client() as c:
            ra = await c.post("/v1/chat/completions", json=chat_body("Classify: good"), headers={"Authorization": "Bearer sk-a"})
            rb = await c.post("/v1/chat/completions", json=chat_body("Classify: good"), headers={"Authorization": "Bearer sk-b"})
            ra2 = await c.post("/v1/chat/completions", json=chat_body("Classify: good"), headers={"Authorization": "Bearer sk-a"})
            assert ra.status_code == 200 and rb.status_code == 200 and ra2.status_code == 429
    finally:
        await h.aclose()


# ------------------------------------------------------- logging / metrics


async def test_sqlite_request_logging(tmp_path):
    store = SQLiteStore(tmp_path / "gw.sqlite")
    cfg = make_config(cache_enabled=True)
    h = Harness(config=cfg, store=store)
    try:
        async with h.client() as c:
            body = chat_body("Classify sentiment: very good")
            await c.post("/v1/chat/completions", json=body, headers=AUTH)
            await c.post("/v1/chat/completions", json=body, headers=AUTH)  # cache hit
            h.cheap.behaviors = ["always_fail"]
            h.strong.behaviors = ["always_fail"]
            # use explicit strong with 400-free failure
            await c.post("/v1/chat/completions", json=chat_body("hello", model="expensive"), headers=AUTH)  # 404
            logs = (await c.get("/admin/logs?limit=10")).json()
            assert len(logs["logs"]) == 3
            statuses = [row["status"] for row in logs["logs"]]
            assert statuses == ["error", "ok", "ok"]
            hit = logs["logs"][1]
            assert hit["cache_hit"] is True and hit["cache_match"] == "exact"
            assert hit["prompt_tokens"] == 0 and hit["cost_usd"] == 0.0
            miss = logs["logs"][2]
            assert miss["resolved_provider"] == "cheap"
            assert miss["cache_hit"] is False and miss["cost_usd"] == pytest.approx(CHEAP_COST)
            assert miss["latency_ms"] > 0
            summary = logs["summary"]
            assert summary["total_requests"] == 3
            assert summary["ok_requests"] == 2
            assert summary["cache_hits"] == 1
        # persisted across store instances
        store2 = SQLiteStore(tmp_path / "gw.sqlite")
        assert len(store2.recent(limit=10)) == 3
        await store2.aclose()
    finally:
        await h.aclose()
        await store.aclose()


async def test_metrics_endpoint_exposes_expected_series(harness: Harness):
    async with harness.client() as c:
        await c.post("/v1/chat/completions", json=chat_body("Classify sentiment: great"), headers=AUTH)
        await c.post("/v1/chat/completions", json=chat_body("Calculate how many altogether?"), headers=AUTH)
        await c.post("/v1/chat/completions", json=chat_body("hello"), headers={"Authorization": "Bearer bad"})
        r = await c.get("/metrics")
        assert r.status_code == 200
        assert "text/plain" in r.headers["content-type"]
        text = r.text
    for metric in (
        "gateway_requests_total",
        "gateway_request_latency_seconds_bucket",
        "gateway_tokens_total",
        "gateway_cost_usd_total",
        "gateway_cache_lookups_total",
        "gateway_circuit_state",
        "gateway_inflight_requests",
    ):
        assert metric in text
    assert 'gateway_requests_total{cache_hit="false",provider="cheap",requested_model="auto",status="ok"} 1.0' in text
    assert 'gateway_requests_total{cache_hit="false",provider="strong",requested_model="auto",status="ok"} 1.0' in text
    assert 'gateway_tokens_total{kind="prompt",provider="strong"} 11.0' in text
    assert 'gateway_cost_usd_total{provider="strong"}' in text


async def test_metrics_available_without_auth_but_admin_has_no_spend_side_effects(harness: Harness):
    async with harness.client() as c:
        r = await c.get("/metrics")
        assert r.status_code == 200
        r = await c.get("/admin/logs")
        assert r.status_code == 200 and r.json()["summary"]["total_requests"] == 0
        r = await c.get("/openapi.json")
        assert r.status_code == 200
        assert "/v1/chat/completions" in r.json()["paths"]


async def test_dashboard_serves_self_contained_monitoring_page(harness: Harness):
    async with harness.client() as c:
        r = await c.get("/dashboard")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    body = r.text
    assert "LLM Gateway - Dashboard" in body
    # The page must work offline: it polls the gateway's own admin endpoints.
    for endpoint in ("/health", "/admin/logs?limit=100", "/admin/circuits", "/admin/cache", "/metrics"):
        assert endpoint in body
    assert "http://" not in body and "https://" not in body  # no CDN / external assets


async def test_gateway_service_requires_all_configured_providers():
    cfg = make_config()
    with pytest.raises(ValueError, match="providers missing implementations"):
        GatewayService(cfg, providers={"strong": FakeProvider(cfg.provider("strong"))}, store=None)
