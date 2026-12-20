# Load test - measured results

- Tool: Locust 2.48.0 (headless, HTTP keep-alive). Gateway: real `python -m gateway.cli serve` process; upstreams: two mock OpenAI-compatible servers with 20 ms simulated latency each and no failures, so numbers isolate gateway overhead rather than CPU LLM generation.
- Workload: ~80% cheap-routed classification prompts (max_tokens=8) + ~20% strong-routed reasoning prompts (max_tokens=32), all temperature 0. Policy `routed`, SQLite request logging on, retries max_attempts=2 (not triggered). Each level runs 15 s at the stated concurrency.
- Cache disabled for the concurrency sweep; the last row re-enables the exact cache on the same prompt pool.

## Concurrency sweep (cache off)

| Concurrency | Requests | Throughput (req/s) | Failures | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 288 | 20.5 | 0 | 38.9 | 36.0 | 46.0 | 54.0 | 369.0 |
| 5 | 1378 | 95.0 | 0 | 46.6 | 44.0 | 62.0 | 66.0 | 330.0 |
| 10 | 3293 | 225.7 | 0 | 38.7 | 38.0 | 53.0 | 64.0 | 85.0 |
| 20 | 6316 | 429.3 | 0 | 43.1 | 41.0 | 62.0 | 77.0 | 130.0 |
| 40 | 2849 | 192.3 | 0 | 203.6 | 120.0 | 580.0 | 940.0 | 1582.0 |

## Per-route latency (cache off)

| Concurrency | Route | Requests | req/s | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---|---|---|---|---|---|
| 1 | cheap-classify | 226 | 16.1 | 38.0 | 36.0 | 46.0 | 52.0 |
| 1 | strong-reasoning | 62 | 4.4 | 42.2 | 37.0 | 41.0 | 369.0 |
| 5 | cheap-classify | 1113 | 76.8 | 46.0 | 44.0 | 61.0 | 65.0 |
| 5 | strong-reasoning | 265 | 18.3 | 48.9 | 48.0 | 63.0 | 69.0 |
| 10 | cheap-classify | 2656 | 182.0 | 38.5 | 37.0 | 53.0 | 63.0 |
| 10 | strong-reasoning | 637 | 43.7 | 39.9 | 39.0 | 57.0 | 65.0 |
| 20 | cheap-classify | 5053 | 343.5 | 43.2 | 41.0 | 63.0 | 79.0 |
| 20 | strong-reasoning | 1263 | 85.9 | 42.6 | 41.0 | 57.0 | 64.0 |
| 40 | cheap-classify | 2273 | 153.4 | 233.7 | 170.0 | 630.0 | 1000.0 |
| 40 | strong-reasoning | 576 | 38.9 | 85.0 | 82.0 | 110.0 | 180.0 |

## Same workload with exact cache enabled

| Concurrency | Requests | Throughput (req/s) | Failures | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Requests served by cache |
|---|---|---|---|---|---|---|---|---|
| 20 | 6218 | 563.8 | 0 | 30.4 | 28.0 | 36.0 | 51.0 | 6198 / 6218 (99.7%) |

- Gateway cache stats after the run: `{"exact_hits": 6198, "lookups": 6228, "misses": 30, "semantic_hits": 0, "skipped": 0, "stores": 30}`.
- Logged request summary after the run: `{"avg_latency_ms": 1.0260228002569043, "cache_hits": 6198, "fallbacks": 0, "ok_requests": 6228, "total_cost_usd": 0.0008491999999999999, "total_requests": 6228}`.

## Reading the results

- With the cache off, throughput rises from 20.5 req/s at concurrency 1 to a measured peak of 429.3 req/s at concurrency 20; remaining latencies reflect queueing behind the single-process asyncio gateway, the per-request SQLite log write, and the mock upstreams' 20 ms sleep.
- At concurrency 40 the single gateway process is saturated: throughput falls to 192.3 req/s, mean latency rises to 203.6 ms and p95 to 580.0 ms (max 1582.0 ms).
- At concurrency 1 each request takes about 38.9 ms end-to-end against a 20 ms upstream, i.e. roughly 18.9 ms of gateway + HTTP + logging overhead per request; p99 grows with concurrency as expected.
- With the exact cache on, 6198 of the 6218 Locust requests (99.7%) were served from cache (`lookups=6228, misses=30, stores=30`, including warm-up calls), lifting throughput to 563.8 req/s and cutting p50 to 28.0 ms because hits skip the upstream call. This is the expected payoff for repeated prompts (temperature 0 only).
- Caveats: single gateway process, SQLite logging in the request path, mocks on the same machine (localhost); these are relative scaling numbers on a 16-vCPU laptop, not a production capacity claim.

## Reproducing

```powershell
.\.venv\Scripts\python.exe llm-gateway\evals\run_load_eval.py
```

Per-level Locust CSVs are copied to `llm-gateway/results/loadtest_stats_*.csv`; summary JSON: `loadtest_summary.json`.
