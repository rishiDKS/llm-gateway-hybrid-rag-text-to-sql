"""Retry backoff and the per-provider circuit breaker.

Circuit breaker states:
  closed     normal traffic; consecutive retryable failures are counted
  open       provider is skipped for `cooldown_s`
  half_open  one (or `half_open_max_calls`) probe request is allowed;
             success closes the circuit, failure re-opens it
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass
from typing import Any, Callable


def compute_backoff(
    retry_index: int,
    *,
    base_delay_s: float,
    max_delay_s: float,
    retry_after_s: float | None = None,
    rng: Callable[[], float] | None = None,
) -> float:
    """Exponential backoff with full jitter.

    retry_index=0 is the delay after the first failed attempt. If the provider
    sent Retry-After, that value sets the cap instead of the exponential term.
    """
    uniform = rng or random.random
    exp = base_delay_s * (2 ** retry_index)
    if retry_after_s is not None:
        exp = max(exp, retry_after_s)
    ceiling = max(0.0, min(max_delay_s, exp))
    if retry_after_s is not None:
        ceiling = max(ceiling, min(retry_after_s, max_delay_s))
    return uniform() * ceiling


@dataclass
class CircuitSnapshot:
    name: str
    state: str
    failures: int
    opened_at: float | None
    cooldown_remaining_s: float
    half_open_in_flight: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "state": self.state,
            "failures": self.failures,
            "opened_at": self.opened_at,
            "cooldown_remaining_s": round(self.cooldown_remaining_s, 3),
            "half_open_in_flight": self.half_open_in_flight,
        }


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 5,
        cooldown_s: float = 10.0,
        half_open_max_calls: int = 1,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if cooldown_s <= 0:
            raise ValueError("cooldown_s must be > 0")
        if half_open_max_calls < 1:
            raise ValueError("half_open_max_calls must be >= 1")
        self.name = name
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self.half_open_max_calls = half_open_max_calls
        self._clock = clock or time.monotonic
        self._lock = asyncio.Lock()
        self._state = "closed"
        self._failures = 0
        self._opened_at: float | None = None
        self._half_open_in_flight = 0
        self._transitions: list[dict[str, Any]] = []

    async def before_request(self) -> tuple[bool, str]:
        """Return (allowed, ticket). ticket is 'closed', 'probe', or 'rejected:*'."""
        async with self._lock:
            now = self._clock()
            if self._state == "open":
                if self._opened_at is not None and now - self._opened_at >= self.cooldown_s:
                    self._state = "half_open"
                    self._half_open_in_flight = 0
                    self._transitions.append({"at": now, "from": "open", "to": "half_open"})
                else:
                    return False, "rejected:open"
            if self._state == "half_open":
                if self._half_open_in_flight >= self.half_open_max_calls:
                    return False, "rejected:half_open_busy"
                self._half_open_in_flight += 1
                return True, "probe"
            return True, "closed"

    async def record_success(self, ticket: str) -> None:
        async with self._lock:
            if self._state == "half_open" and ticket == "probe":
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
                self._transitions.append({"at": self._clock(), "from": "half_open", "to": "closed"})
            elif ticket == "probe":
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
            self._state = "closed"
            self._failures = 0
            self._opened_at = None
            self._half_open_in_flight = 0

    async def record_failure(self, ticket: str) -> None:
        async with self._lock:
            now = self._clock()
            if ticket == "probe":
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
            if self._state == "half_open" and ticket == "probe":
                self._state = "open"
                self._opened_at = now
                self._failures = self.failure_threshold
                self._half_open_in_flight = 0
                self._transitions.append({"at": now, "from": "half_open", "to": "open"})
            elif self._state == "closed":
                self._failures += 1
                if self._failures >= self.failure_threshold:
                    self._state = "open"
                    self._opened_at = now
                    self._transitions.append({"at": now, "from": "closed", "to": "open"})
            # If open and a closed-ticket call fails late, nothing new to open.

    async def record_neutral(self, ticket: str) -> None:
        """Release a half-open probe slot without judging provider health."""
        async with self._lock:
            if ticket == "probe":
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)

    async def snapshot(self) -> CircuitSnapshot:
        async with self._lock:
            remaining = 0.0
            if self._state == "open" and self._opened_at is not None:
                remaining = max(0.0, self.cooldown_s - (self._clock() - self._opened_at))
            return CircuitSnapshot(
                name=self.name,
                state=self._state,
                failures=self._failures,
                opened_at=self._opened_at,
                cooldown_remaining_s=remaining,
                half_open_in_flight=self._half_open_in_flight,
            )

    async def force_state(self, state: str) -> None:  # test helper
        if state not in {"closed", "open", "half_open"}:
            raise ValueError("invalid breaker state")
        async with self._lock:
            self._state = state
            self._failures = self.failure_threshold if state == "open" else 0
            self._opened_at = self._clock() if state == "open" else None
            self._half_open_in_flight = 0

    def transitions(self) -> list[dict[str, Any]]:
        return list(self._transitions)
