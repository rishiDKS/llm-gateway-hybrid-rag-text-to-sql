"""OpenAI-compatible request/response shapes and error helpers."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: Any = ""
    name: str | None = None
    tool_call_id: str | None = None


class ChatCompletionRequest(BaseModel):
    """Subset of the OpenAI chat completions request used by clients.

    Extra fields are passed through to the provider so newer parameters do not
    require a gateway release.
    """

    model_config = ConfigDict(extra="allow")

    model: str = "auto"
    messages: list[ChatMessage]
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stream: bool = False
    stop: str | list[str] | None = None
    n: int = 1
    seed: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    response_format: dict[str, Any] | None = None
    stream_options: dict[str, Any] | None = None
    user: str | None = None

    @field_validator("messages")
    @classmethod
    def _non_empty(cls, v: list[ChatMessage]) -> list[ChatMessage]:
        if not v:
            raise ValueError("messages must contain at least one message")
        return v

    @field_validator("temperature")
    @classmethod
    def _temperature_range(cls, v: float | None) -> float | None:
        if v is not None and not (0.0 <= v <= 2.0):
            raise ValueError("temperature must be between 0 and 2")
        return v

    @field_validator("n")
    @classmethod
    def _single_choice(cls, v: int) -> int:
        if v != 1:
            raise ValueError("only n=1 is supported")
        return v

    def effective_max_tokens(self, default: int = 512) -> int:
        if self.max_completion_tokens is not None:
            return int(self.max_completion_tokens)
        if self.max_tokens is not None:
            return int(self.max_tokens)
        return default

    def provider_payload(self) -> dict[str, Any]:
        """Payload forwarded upstream, normalized for OpenAI-compatible servers."""
        payload: dict[str, Any] = {"messages": [m.model_dump(exclude_none=True) for m in self.messages]}
        max_tokens = self.effective_max_tokens()
        payload["max_tokens"] = max_tokens
        for field_name in (
            "temperature",
            "top_p",
            "stop",
            "seed",
            "presence_penalty",
            "frequency_penalty",
            "response_format",
            "stream_options",
        ):
            value = getattr(self, field_name)
            if value is not None:
                payload[field_name] = value
        if self.stream:
            payload["stream"] = True
            opts = dict(payload.get("stream_options") or {})
            opts.setdefault("include_usage", True)
            payload["stream_options"] = opts
        # Pass through any extra client parameters except gateway-only ones.
        for key, value in (self.model_extra or {}).items():
            if key.startswith("x_gateway") or key in payload:
                continue
            if value is not None:
                payload[key] = value
        return payload


def new_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def unix_now() -> int:
    return int(time.time())


def completion_response(
    *,
    completion_id: str,
    model: str,
    content: str,
    finish_reason: str | None,
    prompt_tokens: int,
    completion_tokens: int,
    gateway_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion",
        "created": unix_now(),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason or "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    if gateway_meta:
        body["gateway"] = gateway_meta
    return body


def error_body(
    message: str,
    *,
    err_type: str = "gateway_error",
    code: str | None = None,
    param: str | None = None,
) -> dict[str, Any]:
    return {"error": {"message": message, "type": err_type, "param": param, "code": code}}


def stream_chunk(
    *,
    completion_id: str,
    model: str,
    delta: dict[str, Any],
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    chunk: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": unix_now(),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        chunk["usage"] = usage
        # OpenAI sends an empty choices array on the usage-only final chunk, but
        # most clients accept the usage attached to the final choice chunk too.
    return chunk


class ErrorResponse(BaseModel):
    error: dict[str, Any] = Field(default_factory=dict)
