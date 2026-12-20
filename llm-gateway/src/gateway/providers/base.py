"""Provider adapter contract.

Every upstream (hosted OpenAI-compatible API, local llama.cpp server, mock
server) implements the same tiny async interface. Adding a provider with a
different wire format means adding one adapter, not touching the gateway core.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, AsyncIterator


class ProviderError(Exception):
    """Normalized upstream error used by the retry/fallback layer."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str = "upstream_error",
        retryable: bool = True,
        retry_after_s: float | None = None,
        provider: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.retryable = retryable
        self.retry_after_s = retry_after_s
        self.provider = provider

    def to_dict(self) -> dict[str, Any]:
        return {
            "message": self.message,
            "status_code": self.status_code,
            "error_type": self.error_type,
            "retryable": self.retryable,
            "provider": self.provider,
        }


@dataclass
class CompletionResult:
    content: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str | None = "stop"
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class StreamEvent:
    """One normalized streaming event.

    `content` is a text delta (may be empty for role/usage-only events).
    """

    content: str | None = None
    role: str | None = None
    finish_reason: str | None = None
    usage: dict[str, int] | None = None
    raw: dict[str, Any] | None = None


class BaseProvider(abc.ABC):
    name: str
    model: str

    @abc.abstractmethod
    async def chat(self, payload: dict[str, Any], *, timeout_s: float) -> CompletionResult:
        raise NotImplementedError

    @abc.abstractmethod
    def stream_chat(self, payload: dict[str, Any], *, timeout_s: float) -> AsyncIterator[StreamEvent]:
        """Return an async iterator of normalized stream events.

        Implementations are async generators, so upstream errors surface while
        iterating (including before the first content token).
        """
        raise NotImplementedError

    async def aclose(self) -> None:  # pragma: no cover - trivial default
        return None
