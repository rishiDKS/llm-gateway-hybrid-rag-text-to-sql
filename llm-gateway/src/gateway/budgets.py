"""Per-API-key rate limits and daily budgets.

Flow:
  1. `reserve` checks the per-minute request counter and checks
     `spent + reserved + estimated_max_cost <= daily_budget`.
     On success it increments the counter and reserves the worst-case cost.
  2. `settle` replaces the reservation with the actual cost when the request finishes.
  3. `refund` releases the reservation when the request fails before completion.

The in-memory backend is the zero-dependency local default. The Redis backend
uses atomic Lua scripts so concurrent gateway replicas share limits and budgets.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from .config import ApiKeyConfig, BudgetsConfig


def _utc_day(now: float) -> str:
    return datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%d")


@dataclass
class BudgetDecision:
    allowed: bool
    reason: str = "ok"  # ok | rate_limit | budget_exceeded
    reservation_id: str | None = None
    retry_after_s: float = 0.0
    limit_requests: int = 0
    remaining_requests: int = 0
    limit_budget_usd: float = 0.0
    remaining_budget_usd: float = 0.0

    def headers(self) -> dict[str, str]:
        return {
            "x-ratelimit-limit-requests": str(self.limit_requests),
            "x-ratelimit-remaining-requests": str(max(0, self.remaining_requests)),
            "x-budget-limit-usd": f"{self.limit_budget_usd:.6f}",
            "x-budget-remaining-usd": f"{max(0.0, self.remaining_budget_usd):.6f}",
        }


class BudgetBackend(Protocol):
    async def reserve(self, key: ApiKeyConfig, estimated_cost_usd: float, now: float | None = None) -> BudgetDecision: ...
    async def settle(self, reservation_id: str, actual_cost_usd: float) -> None: ...
    async def refund(self, reservation_id: str) -> None: ...
    async def snapshot(self, key: ApiKeyConfig, now: float | None = None) -> dict[str, Any]: ...
    async def aclose(self) -> None: ...


@dataclass
class _KeyUsage:
    minute_epoch: int = 0
    window_count: int = 0
    day: str = ""
    spent_usd: float = 0.0
    reserved_usd: float = 0.0


@dataclass
class _Reservation:
    key_id: str
    amount_usd: float
    day: str


class InMemoryBudgetBackend:
    def __init__(self, *, clock=time.time) -> None:
        self._clock = clock
        self._lock = asyncio.Lock()
        self._usage: dict[str, _KeyUsage] = {}
        self._reservations: dict[str, _Reservation] = {}

    def _roll(self, usage: _KeyUsage, now: float) -> None:
        minute = int(now // 60)
        if usage.minute_epoch != minute:
            usage.minute_epoch = minute
            usage.window_count = 0
        day = _utc_day(now)
        if usage.day != day:
            usage.day = day
            usage.spent_usd = 0.0
            # Reservations are very short-lived. If a request crosses midnight,
            # release stale reservations defensively rather than carrying them.
            usage.reserved_usd = 0.0

    async def reserve(self, key: ApiKeyConfig, estimated_cost_usd: float, now: float | None = None) -> BudgetDecision:
        now = self._clock() if now is None else now
        est = max(0.0, float(estimated_cost_usd))
        async with self._lock:
            usage = self._usage.setdefault(key.id, _KeyUsage())
            self._roll(usage, now)
            retry_after = max(0.0, 60.0 - (now % 60.0))
            limit_requests = key.rpm
            if key.rpm <= 0 or usage.window_count >= key.rpm:
                return BudgetDecision(
                    allowed=False,
                    reason="rate_limit",
                    retry_after_s=retry_after,
                    limit_requests=limit_requests,
                    remaining_requests=0,
                    limit_budget_usd=key.daily_budget_usd,
                    remaining_budget_usd=max(0.0, key.daily_budget_usd - usage.spent_usd - usage.reserved_usd),
                )
            remaining_budget = key.daily_budget_usd - usage.spent_usd - usage.reserved_usd
            if est > remaining_budget + 1e-12:
                return BudgetDecision(
                    allowed=False,
                    reason="budget_exceeded",
                    retry_after_s=retry_after,
                    limit_requests=limit_requests,
                    remaining_requests=max(0, key.rpm - usage.window_count),
                    limit_budget_usd=key.daily_budget_usd,
                    remaining_budget_usd=max(0.0, remaining_budget),
                )
            usage.window_count += 1
            usage.reserved_usd += est
            reservation_id = uuid.uuid4().hex
            self._reservations[reservation_id] = _Reservation(key.id, est, usage.day)
            return BudgetDecision(
                allowed=True,
                reservation_id=reservation_id,
                limit_requests=limit_requests,
                remaining_requests=max(0, key.rpm - usage.window_count),
                limit_budget_usd=key.daily_budget_usd,
                remaining_budget_usd=max(0.0, key.daily_budget_usd - usage.spent_usd - usage.reserved_usd),
            )

    async def settle(self, reservation_id: str, actual_cost_usd: float) -> None:
        async with self._lock:
            res = self._reservations.pop(reservation_id, None)
            if res is None:
                return
            usage = self._usage.get(res.key_id)
            if usage is None:
                return
            usage.reserved_usd = max(0.0, usage.reserved_usd - res.amount_usd)
            if usage.day == res.day:
                usage.spent_usd += max(0.0, float(actual_cost_usd))

    async def refund(self, reservation_id: str) -> None:
        async with self._lock:
            res = self._reservations.pop(reservation_id, None)
            if res is None:
                return
            usage = self._usage.get(res.key_id)
            if usage is None:
                return
            usage.reserved_usd = max(0.0, usage.reserved_usd - res.amount_usd)

    async def snapshot(self, key: ApiKeyConfig, now: float | None = None) -> dict[str, Any]:
        now = self._clock() if now is None else now
        async with self._lock:
            usage = self._usage.setdefault(key.id, _KeyUsage())
            self._roll(usage, now)
            return {
                "key_id": key.id,
                "minute_epoch": usage.minute_epoch,
                "requests_this_minute": usage.window_count,
                "rpm": key.rpm,
                "day": usage.day,
                "spent_usd": round(usage.spent_usd, 6),
                "reserved_usd": round(usage.reserved_usd, 6),
                "daily_budget_usd": key.daily_budget_usd,
                "remaining_budget_usd": round(max(0.0, key.daily_budget_usd - usage.spent_usd - usage.reserved_usd), 6),
            }

    async def aclose(self) -> None:
        return None


_RESERVE_LUA = """
-- KEYS[1] = rate key, KEYS[2] = budget hash, KEYS[3] = reservation hash
-- ARGV[1] = rpm, ARGV[2] = rate ttl, ARGV[3] = estimated micro-usd,
-- ARGV[4] = budget micro-usd, ARGV[5] = budget ttl, ARGV[6] = reservation ttl
local rpm = tonumber(ARGV[1])
local current = tonumber(redis.call('GET', KEYS[1]) or '0')
local rate_left = rpm - current
if rpm <= 0 or current >= rpm then
  return {0, 0, 0, rate_left}
end
local spent = tonumber(redis.call('HGET', KEYS[2], 'spent') or '0')
local reserved = tonumber(redis.call('HGET', KEYS[2], 'reserved') or '0')
local est = tonumber(ARGV[3])
local budget = tonumber(ARGV[4])
if spent + reserved + est > budget then
  return {2, rate_left, budget - spent - reserved, 0}
end
local new_count = redis.call('INCR', KEYS[1])
if new_count == 1 then redis.call('EXPIRE', KEYS[1], ARGV[2]) end
redis.call('HINCRBY', KEYS[2], 'reserved', est)
redis.call('EXPIRE', KEYS[2], ARGV[5])
redis.call('HSET', KEYS[3], 'amount', est, 'budget_key', KEYS[2])
redis.call('EXPIRE', KEYS[3], ARGV[6])
return {1, rate_left - 1, budget - spent - reserved - est, 0}
"""

_SETTLE_LUA = """
-- KEYS[1] = reservation hash; ARGV[1] = actual micro-usd
local amount = redis.call('HGET', KEYS[1], 'amount')
if not amount then return 0 end
local budget_key = redis.call('HGET', KEYS[1], 'budget_key')
local reserved = tonumber(redis.call('HGET', budget_key, 'reserved') or '0')
local new_reserved = reserved - tonumber(amount)
if new_reserved < 0 then new_reserved = 0 end
redis.call('HSET', budget_key, 'reserved', new_reserved)
redis.call('HINCRBY', budget_key, 'spent', tonumber(ARGV[1]))
redis.call('DEL', KEYS[1])
return 1
"""

_REFUND_LUA = """
-- KEYS[1] = reservation hash
local amount = redis.call('HGET', KEYS[1], 'amount')
if not amount then return 0 end
local budget_key = redis.call('HGET', KEYS[1], 'budget_key')
local reserved = tonumber(redis.call('HGET', budget_key, 'reserved') or '0')
local new_reserved = reserved - tonumber(amount)
if new_reserved < 0 then new_reserved = 0 end
redis.call('HSET', budget_key, 'reserved', new_reserved)
redis.call('DEL', KEYS[1])
return 1
"""


class RedisBudgetBackend:
    """Atomic rate-limit + budget backend for multi-replica deployments."""

    def __init__(self, redis_url: str, *, clock=time.time, client=None) -> None:
        self.redis_url = redis_url
        self._clock = clock
        self._client = client
        self._reserve_script = None
        self._settle_script = None
        self._refund_script = None

    def _get_client(self):
        if self._client is None:
            import redis.asyncio as aioredis

            self._client = aioredis.from_url(self.redis_url, decode_responses=True)
        return self._client

    async def _scripts(self):
        if self._reserve_script is None:
            client = self._get_client()
            self._reserve_script = client.register_script(_RESERVE_LUA)
            self._settle_script = client.register_script(_SETTLE_LUA)
            self._refund_script = client.register_script(_REFUND_LUA)
        return self._reserve_script, self._settle_script, self._refund_script

    @staticmethod
    def _keys(key_id: str, now: float, reservation_id: str) -> tuple[str, str, str, str]:
        minute = int(now // 60)
        day = _utc_day(now)
        return (
            f"gw:rl:{key_id}:{minute}",
            f"gw:budget:{key_id}:{day}",
            f"gw:res:{reservation_id}",
            day,
        )

    async def reserve(self, key: ApiKeyConfig, estimated_cost_usd: float, now: float | None = None) -> BudgetDecision:
        now = self._clock() if now is None else now
        reservation_id = uuid.uuid4().hex
        rate_key, budget_key, res_key, _ = self._keys(key.id, now, reservation_id)
        est_micro = max(0, int(round(max(0.0, estimated_cost_usd) * 1_000_000)))
        budget_micro = int(round(key.daily_budget_usd * 1_000_000))
        reserve_script, _, _ = await self._scripts()
        try:
            raw = await reserve_script(
                keys=[rate_key, budget_key, res_key],
                args=[key.rpm, 120, est_micro, budget_micro, 2 * 86400, 3600],
            )
        except Exception:
            # Fail closed: if budget state is unavailable we cannot prove the key
            # is within its budget, so reject rather than spend without limit.
            return BudgetDecision(
                allowed=False,
                reason="budget_backend_unavailable",
                retry_after_s=1.0,
                limit_requests=key.rpm,
                remaining_requests=0,
                limit_budget_usd=key.daily_budget_usd,
                remaining_budget_usd=0.0,
            )
        code = int(raw[0])
        rate_left = max(0, int(raw[1]))
        budget_left_micro = max(0, int(raw[2]))
        retry_after = max(0.0, 60.0 - (now % 60.0))
        if code == 1:
            return BudgetDecision(
                allowed=True,
                reservation_id=reservation_id,
                limit_requests=key.rpm,
                remaining_requests=rate_left,
                limit_budget_usd=key.daily_budget_usd,
                remaining_budget_usd=max(0.0, budget_left_micro / 1_000_000),
            )
        return BudgetDecision(
            allowed=False,
            reason="rate_limit" if code == 0 else "budget_exceeded",
            retry_after_s=retry_after,
            limit_requests=key.rpm,
            remaining_requests=rate_left,
            limit_budget_usd=key.daily_budget_usd,
            remaining_budget_usd=max(0.0, budget_left_micro / 1_000_000),
        )

    async def settle(self, reservation_id: str, actual_cost_usd: float) -> None:
        _, settle_script, _ = await self._scripts()
        micro = max(0, int(round(max(0.0, actual_cost_usd) * 1_000_000)))
        try:
            await settle_script(keys=[f"gw:res:{reservation_id}"], args=[micro])
        except Exception:
            return None

    async def refund(self, reservation_id: str) -> None:
        _, _, refund_script = await self._scripts()
        try:
            await refund_script(keys=[f"gw:res:{reservation_id}"], args=[])
        except Exception:
            return None

    async def snapshot(self, key: ApiKeyConfig, now: float | None = None) -> dict[str, Any]:
        now = self._clock() if now is None else now
        rate_key, budget_key, _, day = self._keys(key.id, now, "none")
        client = self._get_client()
        count = int(await client.get(rate_key) or 0)
        spent = int(await client.hget(budget_key, "spent") or 0)
        reserved = int(await client.hget(budget_key, "reserved") or 0)
        return {
            "key_id": key.id,
            "requests_this_minute": count,
            "rpm": key.rpm,
            "day": day,
            "spent_usd": round(spent / 1_000_000, 6),
            "reserved_usd": round(reserved / 1_000_000, 6),
            "daily_budget_usd": key.daily_budget_usd,
            "remaining_budget_usd": round(max(0.0, key.daily_budget_usd - (spent + reserved) / 1_000_000), 6),
        }

    async def aclose(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                pass
            self._client = None
