"""Deterministic OpenAI-compatible mock upstream with fault injection.

Used by:
  - reliability eval: run two mocks (strong + cheap), inject failures, measure
    success rate and fallback behavior through the real gateway HTTP surface;
  - load test (Locust): synthetic low-latency upstream so concurrency numbers
    measure the gateway, not CPU-bound 3B generation;
  - manual demos: `python -m mock_server.server --port 11437 --model mock`.

Endpoints:
  GET  /health
  POST /v1/chat/completions     OpenAI-compatible (streaming + non-streaming)
  POST /admin/config            {"fail_rate": 0.2, "fail_status": 503, "latency_ms": 50, "seed": 7}
  POST /admin/reset
  GET  /admin/stats
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import threading
import time
import uuid
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(b.get("text", "")) if isinstance(b, dict) else str(b) for b in content)
    return "" if content is None else str(content)


class MockState:
    def __init__(self, model: str, latency_ms: float = 20.0) -> None:
        self.model = model
        self.latency_ms = latency_ms
        self.fail_rate = 0.0
        self.fail_status = 503
        self.seed = 0
        self._lock = threading.Lock()
        self._rng = random.Random(0)
        self.total = 0
        self.failed = 0
        self.success = 0
        self.fail_statuses: dict[str, int] = {}
        self.failure_pattern: list[bool] = []

    def reset(self, *, seed: int = 0, fail_rate: float = 0.0, fail_status: int = 503, latency_ms: float | None = None) -> None:
        with self._lock:
            self._rng = random.Random(seed)
            self.seed = seed
            self.fail_rate = max(0.0, min(1.0, float(fail_rate)))
            self.fail_status = int(fail_status)
            if latency_ms is not None:
                self.latency_ms = max(0.0, float(latency_ms))
            self.total = 0
            self.failed = 0
            self.success = 0
            self.fail_statuses = {}
            self.failure_pattern = []

    def next_outcome(self) -> bool:
        """Returns True if this call should fail."""
        with self._lock:
            self.total += 1
            fail = self._rng.random() < self.fail_rate
            self.failure_pattern.append(fail)
            if fail:
                self.failed += 1
                key = str(self.fail_status)
                self.fail_statuses[key] = self.fail_statuses.get(key, 0) + 1
            return fail

    def record_success(self) -> None:
        with self._lock:
            self.success += 1

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "model": self.model,
                "latency_ms": self.latency_ms,
                "fail_rate": self.fail_rate,
                "fail_status": self.fail_status,
                "seed": self.seed,
                "total_calls": self.total,
                "failed_calls": self.failed,
                "success_calls": self.success,
                "fail_statuses": dict(self.fail_statuses),
                "failure_pattern": list(self.failure_pattern),
            }


def _answer_for(messages: list[dict[str, Any]], model: str) -> str:
    user = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            user = _content_text(m.get("content"))
            break
    lowered = user.lower()
    response_format = None  # filled by caller when present
    _ = response_format
    # Deterministic classification answers make routing evals possible with mocks.
    if "positive or negative" in " ".join(_content_text(m.get("content")).lower() for m in messages):
        positive = any(w in lowered for w in ("loved", "great", "excellent", "wonderful", "best", "enjoyed", "amazing"))
        return "positive" if positive else "negative"
    if "reply with only the topic word" in " ".join(_content_text(m.get("content")).lower() for m in messages):
        if any(w in lowered for w in ("football", "basketball", "nba", "soccer", "tennis", "olympic", "coach", "cup")):
            return "Sports"
        if any(w in lowered for w in ("stock", "market", "economy", "company", "profit", "shares", "oil", "bank")):
            return "Business"
        if any(w in lowered for w in ("software", "internet", "computer", "technology", "google", "microsoft", "chip", "pc", "web")):
            return "Technology"
        return "World"
    # Echo a compact deterministic answer that includes the upstream model name,
    # which lets tests assert which upstream actually served a fallback.
    if "json" in lowered:
        return json.dumps({"answer": "ok", "model": model, "echo": user[:80]})
    return f"[{model}] answer to: {user[:120]}"


def create_mock_app(model: str = "mock", latency_ms: float = 20.0) -> FastAPI:
    state = MockState(model=model, latency_ms=latency_ms)
    app = FastAPI(title=f"Mock upstream ({model})")
    app.state.state = state

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "model": model, **state.stats()}

    @app.post("/admin/config")
    async def admin_config(request: Request) -> dict[str, Any]:
        body = await request.json()
        state.reset(
            seed=int(body.get("seed", state.seed)),
            fail_rate=float(body.get("fail_rate", state.fail_rate)),
            fail_status=int(body.get("fail_status", state.fail_status)),
            latency_ms=body.get("latency_ms"),
        )
        return state.stats()

    @app.post("/admin/reset")
    async def admin_reset() -> dict[str, Any]:
        state.reset(seed=0, fail_rate=0.0, fail_status=503)
        return state.stats()

    @app.get("/admin/stats")
    async def admin_stats() -> dict[str, Any]:
        return state.stats()

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        auth = request.headers.get("authorization", "")
        # Optional API-key guard so adapter header forwarding can be tested.
        required_key = getattr(app.state, "required_key", "")
        if required_key and auth != f"Bearer {required_key}":
            return JSONResponse(
                status_code=401,
                content={"error": {"message": "invalid upstream key", "type": "authentication_error"}},
            )
        fail = state.next_outcome()
        if fail:
            await asyncio.sleep(state.latency_ms / 1000.0)
            status = state.fail_status
            err = {"error": {"message": f"injected upstream failure ({status})", "type": "mock_failure"}}
            headers = {}
            if status == 429:
                err["error"]["type"] = "rate_limit_error"
                headers["Retry-After"] = "0"
            return JSONResponse(status_code=status, content=err, headers=headers)

        messages = body.get("messages") or []
        content = _answer_for(messages, model)
        if body.get("response_format", {}).get("type") == "json_object":
            content = json.dumps({"answer": "ok", "model": model})
        prompt_tokens = sum(max(1, len(_content_text(m.get("content"))) // 4) for m in messages)
        completion_tokens = max(1, len(content) // 4)
        cid = f"chatcmpl-mock-{uuid.uuid4().hex[:12]}"

        if body.get("stream"):
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))

            async def gen() -> AsyncIterator[str]:
                await asyncio.sleep(state.latency_ms / 1000.0)
                first = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(first)}\n\n"
                step = 8
                for i in range(0, len(content), step):
                    piece = content[i : i + step]
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model,
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                    await asyncio.sleep(0.002)
                final = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(final)}\n\n"
                if include_usage:
                    usage_chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        },
                    }
                    yield f"data: {json.dumps(usage_chunk)}\n\n"
                yield "data: [DONE]\n\n"
                state.record_success()

            return StreamingResponse(gen(), media_type="text/event-stream")

        await asyncio.sleep(state.latency_ms / 1000.0)
        state.record_success()
        return {
            "id": cid,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    return app


app = create_mock_app()


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Mock OpenAI-compatible upstream")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11437)
    parser.add_argument("--model", default="mock")
    parser.add_argument("--latency-ms", type=float, default=20.0)
    parser.add_argument("--required-key", default="")
    args = parser.parse_args()
    mock_app = create_mock_app(model=args.model, latency_ms=args.latency_ms)
    mock_app.state.required_key = args.required_key
    uvicorn.run(mock_app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
