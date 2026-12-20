# Reliability evaluation - measured results

- Setup: two fault-injecting OpenAI-compatible mock upstreams (`strong` on :11501, `cheap` on :11502, 30 ms simulated latency, 503 failures injected with a seeded RNG) and one real gateway process (`python -m gateway.cli serve`) configured with retry max_attempts=3, exponential backoff with full jitter (base 0.05 s, cap 0.2 s), fallback `strong -> cheap`, and a per-provider circuit breaker (failure_threshold=5, cooldown=2.0 s, one half-open probe).
- Workload: 100 sequential requests per system per scenario. The prompt contains a math keyword so the routed policy selects `strong` first; the direct baseline is a single HTTP call to the strong mock with no retry or fallback.
- Cache disabled; each scenario resets both mocks with fixed seeds so direct and gateway runs are reproducible.

## Success rate under injected failures

| Scenario | Injected failure (strong / cheap) | Direct success | Gateway success | Gateway 95% CI | Avg attempts | Requests using fallback | Served by |
|---|---|---|---|---|---|---|---|
| healthy | 0.0% / 0.0% | 100.0% (100/100) | 100.0% (100/100) | [100.0%, 100.0%] | 1.00 | 0 | strong:100 |
| both_20 | 20.0% / 20.0% | 74.0% (74/100) | 100.0% (100/100) | [100.0%, 100.0%] | 1.30 | 1 | cheap:1, strong:99 |
| both_50 | 50.0% / 50.0% | 56.0% (56/100) | 45.0% (45/100) | [35.0%, 55.0%] | 0.87 | 80 | cheap:25, strong:20 |
| both_100 | 100.0% / 100.0% | 0.0% (0/100) | 0.0% (0/100) | [0.0%, 0.0%] | 0.02 | 100 | - |
| primary_100 | 100.0% / 0.0% | 0.0% (0/100) | 100.0% (100/100) | [100.0%, 100.0%] | 1.03 | 100 | cheap:100 |
| primary_50 | 50.0% / 0.0% | 52.0% (52/100) | 100.0% (100/100) | [100.0%, 100.0%] | 1.03 | 100 | cheap:100 |
| primary_20 | 20.0% / 0.0% | 77.0% (77/100) | 100.0% (100/100) | [100.0%, 100.0%] | 1.27 | 1 | cheap:1, strong:99 |

## Latency (ms) and cost

| Scenario | Direct mean | Direct p95 | Gateway mean | Gateway p50 | Gateway p95 | Gateway p99 | Gateway avg cost (shadow) |
|---|---|---|---|---|---|---|---|
| healthy | 46.8 | 48.7 | 60.6 | 46.7 | 51.3 | 76.8 | $0.00012600 |
| both_20 | 46.7 | 48.0 | 78.6 | 47.2 | 161.8 | 258.1 | $0.00012483 |
| both_50 | 46.8 | 48.5 | 60.4 | 44.4 | 249.8 | 361.0 | $0.00002741 |
| both_100 | 47.0 | 48.6 | 6.9 | 4.3 | 7.6 | 15.6 | $0.00000000 |
| primary_100 | 46.5 | 48.6 | 49.6 | 47.1 | 53.7 | 127.3 | $0.00000885 |
| primary_50 | 46.8 | 48.6 | 50.0 | 46.7 | 59.4 | 130.6 | $0.00000885 |
| primary_20 | 46.7 | 48.6 | 69.9 | 47.5 | 157.4 | 268.1 | $0.00012483 |

## Circuit breaker state at the end of each scenario

| Scenario | strong circuit | strong failures | cheap circuit | cheap failures | Upstream calls (strong / cheap) |
|---|---|---|---|---|---|
| healthy | closed | 0 | closed | 0 | 100 / 0 |
| both_20 | closed | 0 | closed | 0 | 129 / 1 |
| both_50 | open | 5 | open | 5 | 37 / 50 |
| both_100 | open | 5 | open | 5 | 1 / 1 |
| primary_100 | open | 5 | closed | 0 | 3 / 100 |
| primary_50 | open | 5 | closed | 0 | 3 / 100 |
| primary_20 | closed | 0 | closed | 0 | 126 / 1 |

Circuit transitions are visible in the upstream call counts and `served_by`: once a provider's breaker opens, requests skip it without spending an upstream attempt, which is why the `both_100` and `primary_100` gateway latencies are far below the naive `attempts x backoff` cost.

## Recovery after an outage

- Outage phase: both upstreams failing 100%; 0/8 requests succeeded, circuits afterwards: strong=open, cheap=open.
- After upstreams healed and the 2 s cooldown elapsed: 10/10 requests succeeded; first success at request 1; circuits afterwards: strong=closed, cheap=open (the cheap circuit stays open because traffic is served by the recovered primary and never probes it).

## Circuit-breaker tuning: threshold 5 vs 20

The default breaker counts failed upstream *attempts* and opens after 5 consecutive failures for a 2.0 s cooldown. Re-running the partial-failure and primary-outage scenarios with `failure_threshold=20` (only that config value changed; mock seeds 3000+si / 7000+si) separates retry/fallback gains from breaker fast-fail protection:

| Scenario | Injected (strong / cheap) | Default success | Tuned success | Default mean (ms) | Tuned mean (ms) | Default avg cost | Tuned avg cost | Default circuits at end |
|---|---|---|---|---|---|---|---|---|
| both_20 | 20.0% / 20.0% | 100.0% (100/100) | 100.0% (100/100) | 78.6 | 83.2 | $0.00012483 | $0.00012483 | strong=closed, cheap=closed |
| both_50 | 50.0% / 50.0% | 45.0% (45/100) | 98.0% (98/100) | 60.4 | 148.2 | $0.00002741 | $0.00010474 | strong=open, cheap=open |
| primary_100 | 100.0% / 0.0% | 100.0% (100/100) | 100.0% (100/100) | 49.6 | 64.1 | $0.00000885 | $0.00000885 | strong=open, cheap=closed |
| primary_50 | 50.0% / 0.0% | 100.0% (100/100) | 100.0% (100/100) | 50.0 | 130.5 | $0.00000885 | $0.00010608 | strong=open, cheap=closed |

## Reading the results

- Overhead when healthy: 60.6 ms mean through the gateway vs 46.8 ms direct against the 30 ms mock, i.e. about 13.9 ms of gateway + HTTP + SQLite-logging overhead.
- Retries + fallback help when failures are rare: at 20% failure on both upstreams the single-shot baseline succeeds 74.0% (74/100) while the gateway succeeds 100.0% (100/100); mean latency rises from 46.7 ms to 78.6 ms (p95 161.8 ms) because failed attempts pay retry backoff. Only 1 request needed the cheap fallback tier.
- At 50% random failure on both upstreams the default breaker configuration is *worse* than no gateway: direct succeeds 56.0% (56/100) vs gateway 45.0% (45/100). The breaker counts failed attempts, so 5 consecutive failures are reached often at p(fail)=0.5; both breakers open and subsequent requests fail fast for the 2 s cooldown (average upstream attempts per gateway request drops to 0.87; see the circuit table). Raising the breaker threshold from 5 to 20 restores gateway success to 98.0% (98/100), close to the theoretical 1 - 0.5^6 = 98.4% for 3 retries on each of two independent upstreams, at a mean latency of 148.2 ms.
- At 100% failure both systems serve 0.0% successfully, but the gateway fails fast: mean 6.9 ms vs direct 47.0 ms, with only 1 strong / 1 cheap upstream calls across 100 requests instead of hammering dead upstreams. Clients receive a structured 503 `upstream_unavailable` error with the retry/fallback attempts recorded.
- Primary-only outages are fully masked by fallback: primary_100 100.0% (direct 0.0%), primary_50 100.0% (direct 52.0%), primary_20 100.0% (direct 77.0%). At 100% primary failure the strong breaker opens after 5 failed attempts, so 3 upstream calls to strong cover all 100 requests and every request is served by `cheap` at the cheap shadow price ($0.00000885/request average).
- Costs are shadow prices at the configured per-token rates. Failed 503 attempts carry no usage, so they are not billed; requests served by the cheap fallback are priced at the cheap tier, not the strong tier. That is why average cost falls in primary-only outage rows.
- Trade-offs and production tuning: retries add tail latency under partial failure (p95 grows several-fold at 20% failure) and can amplify load on a struggling upstream; the breaker caps that amplification but a threshold tuned for total outages misfires under high random failure rates. Counting failed *requests* (not raw attempts), or using a rolling-window error-rate breaker with a higher threshold, would keep both benefits. This eval measures a closed-loop sequential client, so fast-fail rejections complete quickly and fill the cooldown window; an open-loop Poisson client would see a different mix. Both gateway variants share one process and local mocks, so latency numbers are comparative, not capacity claims.

## Reproducing

```powershell
.\.venv\Scripts\python.exe llm-gateway\evals\run_reliability_eval.py
```

Raw per-request rows: `llm-gateway/results/reliability_runs.jsonl` (1818 rows); summary: `reliability_summary.json`.
