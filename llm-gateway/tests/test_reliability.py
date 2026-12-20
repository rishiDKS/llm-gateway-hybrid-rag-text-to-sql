from __future__ import annotations

import pytest

from gateway.reliability import CircuitBreaker, compute_backoff


class Clock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def test_backoff_is_exponential_bounded_and_jittered():
    # rng=0.999 -> full-jitter upper bound
    hi = lambda: 0.999999
    assert compute_backoff(0, base_delay_s=0.25, max_delay_s=2.0, rng=hi) == pytest.approx(0.25, abs=1e-5)
    assert compute_backoff(1, base_delay_s=0.25, max_delay_s=2.0, rng=hi) == pytest.approx(0.5, abs=1e-5)
    assert compute_backoff(2, base_delay_s=0.25, max_delay_s=2.0, rng=hi) == pytest.approx(1.0, abs=1e-5)
    assert compute_backoff(3, base_delay_s=0.25, max_delay_s=2.0, rng=hi) == pytest.approx(2.0, abs=1e-5)
    assert compute_backoff(10, base_delay_s=0.25, max_delay_s=2.0, rng=hi) == pytest.approx(2.0, abs=1e-5)
    # rng=0 -> no delay
    assert compute_backoff(3, base_delay_s=0.25, max_delay_s=2.0, rng=lambda: 0.0) == 0.0


def test_backoff_honors_retry_after_up_to_cap():
    hi = lambda: 0.999999
    # Retry-After larger than exponential term raises ceiling (capped at max_delay)
    assert compute_backoff(0, base_delay_s=0.1, max_delay_s=2.0, retry_after_s=1.0, rng=hi) == pytest.approx(1.0, abs=1e-5)
    assert compute_backoff(0, base_delay_s=0.1, max_delay_s=0.5, retry_after_s=5.0, rng=hi) == pytest.approx(0.5, abs=1e-5)
    # jitter still scales the ceiling
    assert compute_backoff(0, base_delay_s=0.1, max_delay_s=2.0, retry_after_s=1.0, rng=lambda: 0.5) == pytest.approx(0.5)


async def test_circuit_opens_after_threshold_and_recovers_after_cooldown():
    clock = Clock(100.0)
    cb = CircuitBreaker("strong", failure_threshold=3, cooldown_s=10.0, half_open_max_calls=1, clock=clock)
    for _ in range(3):
        allowed, ticket = await cb.before_request()
        assert allowed and ticket == "closed"
        await cb.record_failure(ticket)
    snap = await cb.snapshot()
    assert snap.state == "open"
    assert snap.failures == 3
    assert snap.cooldown_remaining_s == pytest.approx(10.0)

    allowed, ticket = await cb.before_request()
    assert not allowed and ticket == "rejected:open"

    clock.advance(10.0)
    allowed, ticket = await cb.before_request()
    assert allowed and ticket == "probe"
    assert (await cb.snapshot()).state == "half_open"
    # only one probe in flight
    allowed2, ticket2 = await cb.before_request()
    assert not allowed2 and ticket2 == "rejected:half_open_busy"

    await cb.record_success(ticket)
    snap = await cb.snapshot()
    assert snap.state == "closed"
    assert snap.failures == 0


async def test_half_open_failed_probe_reopens_and_resets_cooldown():
    clock = Clock(0.0)
    cb = CircuitBreaker("cheap", failure_threshold=1, cooldown_s=5.0, clock=clock)
    allowed, ticket = await cb.before_request()
    assert allowed
    await cb.record_failure(ticket)
    assert (await cb.snapshot()).state == "open"
    clock.advance(5.0)
    allowed, probe = await cb.before_request()
    assert allowed and probe == "probe"
    await cb.record_failure(probe)
    snap = await cb.snapshot()
    assert snap.state == "open"
    assert snap.cooldown_remaining_s == pytest.approx(5.0)
    # changes state list has closed->open, open->half_open, half_open->open
    assert [t["to"] for t in cb.transitions()] == ["open", "half_open", "open"]


async def test_success_resets_failure_count_and_neutral_releases_probe():
    clock = Clock(0.0)
    cb = CircuitBreaker("x", failure_threshold=2, cooldown_s=5.0, clock=clock)
    _, t1 = await cb.before_request()
    _, t2 = await cb.before_request()
    await cb.record_failure(t1)
    await cb.record_failure(t2)
    await cb.record_success(t1)
    snap = await cb.snapshot()
    assert snap.state == "closed" and snap.failures == 0

    await cb.force_state("open")
    clock.advance(5.0)
    allowed, probe = await cb.before_request()
    assert allowed
    await cb.record_neutral(probe)
    assert (await cb.snapshot()).half_open_in_flight == 0
    allowed2, probe2 = await cb.before_request()
    assert allowed2 and probe2 == "probe"
