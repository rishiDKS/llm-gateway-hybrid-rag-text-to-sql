"""Locust load test for the LLM gateway.

Run through `evals/run_load_eval.py` (which starts mock upstreams + a gateway and
sweeps concurrency levels). To run interactively against any gateway:

    locust -f llm-gateway/loadtest/locustfile.py --host http://127.0.0.1:8030

The workload mirrors the routing evaluation mix: ~80% short classification
prompts (routed to the cheap tier) and ~20% reasoning prompts (routed to the
strong tier). Every payload is temperature 0 so the optional response cache can
serve repeats when enabled.
"""
from __future__ import annotations

import os
import random

from locust import HttpUser, between, task

API_KEY = os.environ.get("GATEWAY_API_KEY", "sk-load-eval")

CHEAP_PROMPTS = [
    "Classify the sentiment of this review as positive or negative: 'The package arrived on time and worked perfectly.' Reply with one word.",
    "Classify the sentiment of this review as positive or negative: 'The setup instructions were confusing and the device failed within a day.' Reply with one word.",
    "Classify the sentiment of this review as positive or negative: 'Great value for the price, would happily buy again.' Reply with one word.",
    "Classify the sentiment of this review as positive or negative: 'Support never answered my emails and the return process was slow.' Reply with one word.",
]
STRONG_PROMPTS = [
    "Calculate 128 * 37 step by step and give the final number.",
    "A shop sells 14 boxes with 12 items each; if 35 items are sold, how many items remain? Show your reasoning.",
]


class GatewayUser(HttpUser):
    wait_time = between(0, 0.005)
    abstract = False

    def on_start(self) -> None:
        self.client.headers.update({"Authorization": f"Bearer {API_KEY}"})
        self._cheap = [dict(model="auto", messages=[{"role": "user", "content": p}], max_tokens=8, temperature=0) for p in CHEAP_PROMPTS]
        self._strong = [dict(model="auto", messages=[{"role": "user", "content": p}], max_tokens=32, temperature=0) for p in STRONG_PROMPTS]

    def _send(self, payload: dict, name: str) -> None:
        with self.client.post("/v1/chat/completions", json=payload, name=name, catch_response=True) as resp:
            if resp.status_code == 200:
                data = resp.json()
                if not data.get("choices"):
                    resp.failure("missing choices")
            else:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:120]}")

    @task(8)
    def cheap_route(self) -> None:
        self._send(random.choice(self._cheap), "routed:cheap-classify")

    @task(2)
    def strong_route(self) -> None:
        self._send(random.choice(self._strong), "routed:strong-reasoning")
