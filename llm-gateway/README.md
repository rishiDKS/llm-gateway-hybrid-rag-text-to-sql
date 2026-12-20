# LLM Gateway

An OpenAI-compatible gateway that sits between applications and one or more LLM providers. It adds **cost-aware routing**, **retries with exponential backoff + jitter**, **ordered fallback**, **per-provider circuit breakers**, **exact / optional semantic caching**, **API keys with RPM limits and daily budgets**, **SQLite request logging**, **Prometheus metrics** and a self-contained **`/dashboard`** page.

The other two projects call this gateway over HTTP: Project 2 (`hybrid-rag`) uses it for query rewriting, cited answers and LLM-as-judge faithfulness grading; Project 3 (`data-analyst`) uses it with an explicit `coder` model for text-to-SQL. In this `shared-workspace/` layout the three projects are folders in one workspace Git repository and import `platform_shared` from the separate installable package at [`../shared/`](../shared/README.md) (distribution `platform-shared`, declared as `platform-shared>=0.1` in this project's `pyproject.toml`); no copy of `platform_shared` lives inside this folder.

Everything in this project is measured on real processes. The local models are CPU `llama.cpp` servers; their prices in the config are **shadow prices** (USD per 1M tokens) so routing and cost numbers use the same arithmetic as a hosted deployment.

---

## Architecture

```mermaid
flowchart LR
    Client["Client / Project 2 / Project 3"] -->|"POST /v1/chat/completions<br/>Bearer key"| API

    subgraph GW["llm-gateway (FastAPI, one process)"]
        API["Auth + RPM limit +<br/>budget reservation"] --> Cache{"Cache lookup<br/>(temp=0 only)"}
        Cache -->|hit| Resp["OpenAI-shaped response<br/>+ x-gateway-* headers"]
        Cache -->|miss| Router["Router<br/>rules + JSON escalation"]
        Router --> Retry["Retry loop<br/>exp backoff + full jitter"]
        Retry --> CB{"Per-provider<br/>circuit breaker"}
        CB -->|closed / half-open| Up["Upstream adapter<br/>(non-stream + SSE)"]
        CB -->|open| Skip["Skip provider"]
        Retry -->|retryable failures exhausted| Fallback["Next fallback provider"]
        Fallback --> CB
        Retry --> Settle["Budget settle + cache store"]
        Settle --> Log["SQLite request log"]
        Settle --> Metrics["Prometheus /metrics"]
        Settle --> Resp
    end

    Up --> Strong["strong :11435<br/>Qwen2.5-3B-Instruct"]
    Up --> Cheap["cheap :11436<br/>Qwen2.5-1.5B-Instruct"]
    Up --> Coder["coder :11438<br/>Qwen2.5-Coder-3B-Instruct"]
    Up -. "in evals / tests" .-> Mocks["mock_server<br/>fault injection + load"]
```

### Request lifecycle

1. **Auth** - `Authorization: Bearer <key>` (or `api-key`). Unknown/missing keys get OpenAI-shaped `401` errors. `GET /health`, `/metrics` and `/dashboard` need no key.
2. **Rate limit & budget** - per-key requests-per-minute limit; a pessimistic cost reservation against the key's daily budget is checked *before* any upstream call. Rejections are `429` with `Retry-After` in whole seconds. After the call, the actual cost is settled and the unused reservation refunded (failed requests cost nothing).
3. **Routing** - `model: "auto"` runs the configured policy; an explicit provider name (`strong`, `cheap`, `coder`) bypasses routing and pins that provider. Unknown model names are rejected if no matching provider exists.
4. **Cache** - exact cache keyed by normalized model/messages/parameters; only `temperature == 0` requests are eligible. Semantic cache is opt-in and off by default.
5. **Execution** - candidate list = routed provider followed by the configured `fallback_order`. Per provider: up to `retry.max_attempts` with exponential backoff and **full jitter** (honours `Retry-After` up to the cap), gated by the provider's circuit breaker. Retryable = timeouts, transport errors, malformed upstream responses, HTTP 408/409/429/5xx; non-retryable 4xx (e.g. 400) are returned directly without retries or fallback (a provider 401/403 is a gateway misconfiguration and becomes `502`).
6. **Response** - OpenAI-compatible JSON (`chatcmpl-...`), streamed SSE when `stream: true`, plus `x-gateway-provider`, `x-gateway-routed`, `x-gateway-cache`, `x-gateway-attempts`, `x-gateway-fallbacks`, `x-gateway-cost-usd` and rate-limit/budget headers. Every request (success or failure) is appended to SQLite and recorded in Prometheus metrics.

Streaming falls back or retries **before the first token is committed**; after the first chunk is sent, an upstream failure terminates the stream with an SSE error event and is logged as a partial stream rather than retried (so clients never see duplicated tokens).

### Routing policies and rules

`routing.policy`:

| Policy | Behaviour |
|---|---|
| `routed` (default) | Runs the rules on the **last user message only** (a long system prompt does not inflate the decision). Math/reasoning keywords or long prompts (`strong_if_prompt_tokens_gte`) go to `strong`; classification-style keywords go to `cheap`; ambiguous goes to `cheap` unless JSON validation escalates. |
| `always_strong` | Every request to `strong` (fallback `cheap` still applies on failure). |
| `always_cheap` | Every request to `cheap` (fallback still applies). |

Additional rule: when the request asks for JSON (`response_format` json_object/json_schema, or the prompt asks for JSON) and the prompt does not look like a reasoning task, the request is routed to `cheap`; if the cheap model returns content that fails JSON parsing, the gateway escalates the same request to `strong` (`escalate_on_invalid_json`). When `strong` is unavailable the original cheap response is kept instead of failing.

### Reliability

- **Retry** - `retry.max_attempts` per provider, exponential backoff with full jitter: `delay = U(0, min(max_delay_s, base_delay_s * 2^retry_index))`, with `Retry-After` respected up to `max_delay_s`.
- **Fallback** - providers are tried in order (`routed provider`, then `fallback_order` minus duplicates). A request succeeds if any provider returns a valid completion.
- **Circuit breaker** (per provider) - `closed` → counts consecutive retryable failed attempts → opens at `failure_threshold` for `cooldown_s`; then `half_open` allows `half_open_max_calls` probe(s): success closes the circuit, failure re-opens it for another cooldown. Open providers are skipped without spending an upstream attempt; if every provider is open the request fails fast with `503 upstream_unavailable`. Streaming gets an `OpenedStream` only after the first byte/chunk, so retries and fallbacks happen before anything is sent to the client.
- **Errors** - OpenAI-shaped envelope: `{"error": {"message", "type", "code", "param"}}`.

### Cache

- **Exact cache** (`memory` default, or `redis`): SHA-256 of the normalized request (model, messages, temperature, top_p, max_tokens, stop, seed, penalties, response_format, tools). Only `temperature == 0` requests are stored/read (`only_temperature_zero: true`), TTL and max-entry eviction are enforced, failed requests are never cached, and streamed requests are not cached.
- **Semantic cache** (`cache.semantic.enabled: false` by default): embeds the last user message (sentence-transformers, lazy import) and serves the nearest entry when cosine similarity ≥ threshold. It is off by default because a false hit silently answers a different question; tests cover both opt-in behaviour and the disabled default.
- Cache hits skip upstream calls, settle at zero cost, and carry `x-gateway-cache: hit`.

### Observability

| Surface | What it gives you |
|---|---|
| `GET /dashboard` | Self-contained HTML page (no CDN): KPI tiles, requests/cost by provider, circuit states, recent logs, auto-refresh. |
| `GET /metrics` | Prometheus series: `gateway_requests_total`, `gateway_request_latency_seconds`, `gateway_ttft_seconds`, `gateway_tokens_total`, `gateway_cost_usd_total`, `gateway_fallbacks_total`, `gateway_cache_lookups_total`, `gateway_budget_rejections_total`, `gateway_circuit_state`, `gateway_inflight_requests`. |
| `GET /admin/circuits`, `/admin/cache`, `/admin/logs?limit=N` | JSON snapshots used by the `gateway status` / `gateway logs` CLI. |
| SQLite (`storage.sqlite_path`) | One row per request: requested/resolved provider, model, status, error code, latency, tokens, cost, cache hit, fallback, attempts, client key id. |
| `python -m gateway.cli status`, `logs` | Operator CLI for the three admin endpoints. |

`storage.backend` and `budgets.backend` also accept `postgres` and `redis` (covered by injected fake clients in tests; Docker was unavailable on the build machine so the Postgres/Redis paths are unit-tested rather than load-tested - see [Limitations](#limitations)).

---

## Quickstart (local)

From the `llm-gateway/` project folder with a Python 3.11+ environment where the shared package and this project are installed editable (`pip install -e ../shared && pip install -e ".[eval]"`; the workspace's `..\.venv` already has both). Local `llama.cpp` servers (strong :11435, cheap :11436) must be running - start them from the workspace root with `..\.venv\Scripts\python.exe ..\scripts\serve_models.py --only strong cheap` - or use a hosted config (see Configuration).

```powershell
# start the gateway on :8001 (default config resolves to <project>/configs/gateway.yaml)
python -m gateway.cli serve --port 8001
```

(From the workspace root: `.\.venv\Scripts\python.exe -m gateway.cli serve --port 8001`.)

Smoke test:

```powershell
curl.exe -s http://127.0.0.1:8001/health
curl.exe -s http://127.0.0.1:8001/v1/chat/completions `
  -H "Authorization: Bearer sk-local-dev" -H "Content-Type: application/json" `
  -d '{\"model\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"Classify the sentiment of: I love this product. Reply positive or negative.\"}],\"temperature\":0,\"max_tokens\":8}'
```

Open <http://127.0.0.1:8001/dashboard> for the live dashboard.

The API key in the default config (`sk-local-dev`) is for local development only; real deployments should pass keys via `GATEWAY_API_KEYS_JSON`.

### Tests

```powershell
python -m pytest tests -q     # 67 passed (platform_shared's 9 tests live in ../shared/tests)
```

Run from the project folder (install test tools with `pip install pytest pytest-asyncio` if not already present). The workspace `.github/workflows/ci.yml` validates the YAML configs, runs `scripts/check_shared_layout.py`, runs all four suites through `scripts/test_all.py` (201 tests: 9 shared + 67 gateway + 45 RAG + 80 analyst), validates the golden set, and runs the combined 7/7 gates plus each project's own `scripts/check_eval_gates.py` (this project passes 3/3 over the committed measured evidence). `platform_shared` is the separate installable package `../shared/` declared in `pyproject.toml` as `platform-shared>=0.1`; it is not vendored here.

Coverage: adapter payload/usage/error classification + SSE normalization, router rules/policies/JSON escalation, backoff/jitter/circuit state machine, API auth/validation, retry→fallback, non-retryable handling, budget reservation/refund, RPM limits, exact/semantic cache, streaming success/fallback/partial, SQLite logging, metrics, dashboard, config env expansion, and config path anchoring. The 9 `platform_shared` tests (HTTP clients, metrics, path discovery) run from `shared/tests/`.

---

## Measured results

All numbers below come from scripts in `evals/` and raw JSONL/JSON in `results/` on this machine (CPU-only 16-thread laptop, 16 GB RAM). Full reports: [`results/RESULTS_routing.md`](results/RESULTS_routing.md), [`results/RESULTS_reliability.md`](results/RESULTS_reliability.md), [`results/RESULTS_loadtest.md`](results/RESULTS_loadtest.md).

### 1. Routing evaluation (real local models)

100 requests = 80 unique tasks (30 SST-2 sentiment, 25 AG News topic, 25 GSM8K math from public validation/test splits) + 20 exact repeats, seed 42, temperature 0. Strong = Qwen2.5-3B-Instruct Q4_K_M; cheap = Qwen2.5-1.5B-Instruct Q4_K_M.

| Policy | Accuracy | Total shadow cost | Avg cost/request | Cost per correct answer | Mean latency | Cache hits | Strong / cheap / cache |
|---|---|---|---|---|---|---|---|
| `always_strong` | 83.0% (83/100) | $0.065380 | $0.000654 | $0.00079 | 3.94 s | 0 | 100 / 0 / 0 |
| `always_cheap` | 69.0% (69/100) | $0.005090 | $0.000051 | $0.00007 | 2.29 s | 0 | 0 / 100 / 0 |
| `routed` | 82.0% (82/100) | $0.053664 | $0.000537 | $0.00065 | 6.53 s | 0 | 33 / 67 / 0 |
| `routed` + exact cache | 80.0% (80/100) | $0.044049 | $0.000440 | $0.00055 | 2.88 s | 20 | 27 / 53 / 20 |

What the table says (and does not say):

- Routing keeps accuracy within the noise band of always-strong (82.0% vs 83.0%; paired 95% CI for the difference [-6.0, +4.0] pp) at **17.9% lower shadow cost**; adding the exact cache cuts cost by **32.6%** and latency by 56% on a workload with 20% exact repeats. Always-cheap saves 92.2% of cost but loses 14.0 pp accuracy - most of the loss is GSM8K math (46.7% vs 86.7% strong).
- **The routed policy sent 33 requests to strong** (29 of 30 math slots and 4 of 30 topic slots; 1 math slot went to cheap). That is why mean latency (6.53 s) is worse than always-strong (3.94 s) even though cost is lower: 29 math requests on the bigger model are slow, and 4 topic requests were escalated unnecessarily. Rules are cheap and explainable, but they are not a classifier; a learned router trained on outcomes would cut both cost and latency further.
- **The cache row is not a pure cache effect.** The 20 exact repeats were served from cache (hits replayed the first answer for the identical key; no cache mismatch within the run), so the honest comparison is unique-task accuracy: 77.5% (62/80) for `routed+cache` vs 80.0% (64/80) for `routed`, with cost 32.6% below always-strong. Two non-cached GSM8K tasks (`gsm8k-1236`, `gsm8k-541`) produced different final numbers on different runs at `temperature=0` (84 vs 36, 50 vs 750); one `always_cheap` exact repeat likewise flipped (no parseable answer vs correct). Temperature 0 on this CPU server is therefore not bit-for-bit deterministic across runs - another reason to read small accuracy deltas against the paired CIs (routed - always-strong: -1.0 pp, 95% CI [-6.0, +4.0] pp; all policy CIs overlap at n=100).

### 2. Reliability evaluation (fault-injected mock upstreams)

Two mock OpenAI servers on :11501/:11502 with 30 ms simulated latency and seeded 503 injection; a real gateway process (`python -m gateway.cli serve`) with retries `max_attempts=3`, backoff base 0.05 s / cap 0.2 s, fallback `strong → cheap`, breaker threshold 5 / cooldown 2 s; 100 sequential requests per scenario; cache off. "Direct" is a single HTTP call to the strong mock with no retry or fallback.

| Scenario (injected failure strong / cheap) | Direct success | Gateway success | Gateway 95% CI | Avg attempts | Served by |
|---|---|---|---|---|---|
| healthy (0% / 0%) | 100.0% | 100.0% | [100.0, 100.0] | 1.00 | strong 100 |
| both_20 (20% / 20%) | 74.0% | 100.0% | [100.0, 100.0] | 1.30 | strong 99, cheap 1 |
| both_50 (50% / 50%) | 56.0% | **45.0%** | [35.0, 55.0] | 0.87 | strong 20, cheap 25 |
| both_100 (100% / 100%) | 0.0% | 0.0% | [0.0, 0.0] | 0.02 | none (fail-fast, 6.9 ms mean) |
| primary_100 (100% / 0%) | 0.0% | 100.0% | [100.0, 100.0] | 1.03 | cheap 100 |
| primary_50 (50% / 0%) | 52.0% | 100.0% | [100.0, 100.0] | 1.03 | cheap 100 |
| primary_20 (20% / 0%) | 77.0% | 100.0% | [100.0, 100.0] | 1.27 | strong 99, cheap 1 |

Recovery: after a 100% outage both breakers open (0/8 requests succeed); once the upstreams heal and the cooldown elapses, 10/10 requests succeed with the first request after the cooldown. Healthy-path gateway overhead: 60.6 ms vs 46.8 ms direct (~13.9 ms including HTTP and SQLite logging).

**Honest finding - default breaker tuning loses at 50% random failure.** Counting failed *attempts*, 5 consecutive failures happen quickly at p(fail)=0.5, so both circuits open and requests fail fast for 2 s: gateway 45.0% vs direct 56.0%. Raising only `failure_threshold` to 20 (same gateway code, separate mock seeds 3000+si / 7000+si):

| Scenario | Default success | Tuned (threshold 20) success | Default mean | Tuned mean |
|---|---|---|---|---|
| both_20 | 100.0% | 100.0% | 78.6 ms | 83.2 ms |
| both_50 | 45.0% | **98.0%** | 60.4 ms | 148.2 ms |
| primary_100 | 100.0% | 100.0% | 49.6 ms | 64.1 ms |
| primary_50 | 100.0% | 100.0% | 50.0 ms | 130.5 ms |

At p=0.5 the theoretical success with 3 tries on each of two independent upstreams is 1 − 0.5⁶ = 98.4%, and the tuned breaker measures 98.0% at 148.2 ms mean. Trade-off: a higher threshold keeps the system available under noisy partial failure but slows fast-fail under total outage and costs more in retries. Count-of-failed-*attempts* is the wrong unit for a breaker when retries multiply attempts; counting failed *requests* or using a rolling error-rate window fixes it (not implemented here - documented as the next change). Because the tuned run uses different mock seeds, compare default vs tuned within each seed, not default mean vs tuned mean as a paired experiment.

### 3. Load test

Locust 2.48.0 (headless, keep-alive) against the real gateway process (`python -m gateway.cli serve`, SQLite request logging on, policy `routed`) and two mock OpenAI-compatible upstreams with 20 ms simulated latency each and no failures. The mocks isolate gateway + HTTP + logging overhead rather than local CPU LLM generation. Workload: ~80% cheap-routed classification prompts (`max_tokens=8`) + ~20% strong-routed reasoning prompts (`max_tokens=32`), temperature 0, 15 s per concurrency level, cache disabled.

| Concurrency | Requests | Throughput (req/s) | Failures | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 288 | 20.5 | 0 | 38.9 | 36.0 | 46.0 | 54.0 | 369.0 |
| 5 | 1,378 | 95.0 | 0 | 46.6 | 44.0 | 62.0 | 66.0 | 330.0 |
| 10 | 3,293 | 225.7 | 0 | 38.7 | 38.0 | 53.0 | 64.0 | 85.0 |
| 20 | 6,316 | 429.3 | 0 | 43.1 | 41.0 | 62.0 | 77.0 | 130.0 |
| 40 | 2,849 | 192.3 | 0 | 203.6 | 120.0 | 580.0 | 940.0 | 1,582.0 |

Same 20-user workload with the exact cache enabled (12 s, 30 distinct temperature-0 prompts):

| Concurrency | Requests | Throughput (req/s) | Failures | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Served by cache |
|---|---|---|---|---|---|---|---|---|
| 20 | 6,218 | 563.8 | 0 | 30.4 | 28.0 | 36.0 | 51.0 | 6,198 / 6,218 (99.7%) |

- At concurrency 1 a request takes 38.9 ms end-to-end against the 20 ms upstreams, i.e. ~18.9 ms of gateway + HTTP + per-request SQLite logging overhead.
- Throughput peaks at **429.3 req/s at concurrency 20**; at concurrency 40 the single gateway process saturates (192.3 req/s, p95 580 ms, max 1,582 ms). The loop is one asyncio process with synchronous SQLite logging in the request path - the obvious scale-out step is a connection pool / batch writer and multiple workers behind a load balancer (not implemented).
- The exact cache lifts throughput at concurrency 20 from 429.3 to **563.8 req/s** and cuts p50 from 41 ms to 28 ms. Cache stats after the run: `lookups=6228, exact_hits=6198, misses=30, stores=30` (the 10 warm-up prompts plus the first Locust call for each of the 20 prompt templates account for the 30 misses). This is only a hit-rate win for *repeated* temperature-0 prompts; the semantic cache was off.
- Caveats: localhost mocks, 20 ms sleep upstreams, single process, one laptop; these are relative scaling numbers on this 16-vCPU machine, not a production capacity claim. Raw data: `results/loadtest_summary.json`, `results/loadtest_stats_*.csv`, `results/RESULTS_loadtest.md`.

---

## Configuration

`configs/gateway.yaml` is the default config, resolved relative to this project folder's root from any working directory. Copy `configs/gateway.hosted.example.yaml` to `configs/gateway.hosted.yaml` (gitignored) to point the gateway at any OpenAI-compatible hosted API; `base_url`, provider `model` IDs, provider `api_key`s (with `${ENV_VAR}` expansion) and the `*_cost_per_1m` prices are the only edits needed. RAG and the analyst keep calling `http://127.0.0.1:8001/v1` unchanged. (From the workspace root the same files are addressed as `llm-gateway/configs/...`.)

Environment overrides (all optional): `GATEWAY_CONFIG`, `GATEWAY_HOST`, `GATEWAY_PORT`, `GATEWAY_POLICY` (`routed|always_strong|always_cheap`), `GATEWAY_CACHE_ENABLED`, `GATEWAY_STORAGE_BACKEND` (`sqlite|postgres|null`), `GATEWAY_SQLITE_PATH`, `GATEWAY_POSTGRES_DSN`, `GATEWAY_BUDGETS_BACKEND` (`memory|redis`), `GATEWAY_REDIS_URL`, `GATEWAY_API_KEYS_JSON` (JSON list of `{key,id,rpm,daily_budget_usd}`).

Provider entries: `name`, `base_url`, `model`, `api_key`, `tier` (`strong|cheap`), `input_cost_per_1m`, `output_cost_per_1m`, `timeout_s`, `max_context_tokens`. The `coder` provider in the default config is deliberately **not** in `fallback_order` or the routed pair; Project 3 selects it explicitly with `"model": "coder"`.

```yaml
routing:  { policy, strong_provider, cheap_provider, rules, classify... }
fallback_order: [strong, cheap]
providers: [ ... ]
retry:    { max_attempts, base_delay_s, max_delay_s }
circuit_breaker: { failure_threshold, cooldown_s, half_open_max_calls }
cache:    { enabled, backend, ttl_s, max_entries, only_temperature_zero, semantic: {...} }
storage:  { backend, sqlite_path, postgres_dsn }
budgets:  { backend, redis_url }
api_keys: [ { key, id, rpm, daily_budget_usd } ]
```

### Docker

```powershell
# build from the shared-workspace root so the context includes shared/
docker build -f llm-gateway/Dockerfile -t llm-gateway .
docker run --rm -p 8001:8001 -v ${PWD}/llm-gateway/configs:/app/configs llm-gateway
```

The image copies `shared/` to `/app/shared` and this project folder to `/app`, installs the shared package editable first (`pip install -e /app/shared`) and then the project (`pip install -e /app`), and sets `PLATFORM_ROOT=/app`, so its default config is `/app/configs/gateway.yaml`. The default config points at `127.0.0.1` upstreams; inside Compose use `gateway.docker.yaml` (selected by the workspace `docker-compose.yml`; host is `host.docker.internal`) or a copy of `gateway.hosted.example.yaml`, because `127.0.0.1` inside a container is the container itself. Docker is syntax-validated only on the build machine (no daemon); see the workspace's `docker-compose.yml` and `docs/DEPLOY.md`.

---

## Design decisions

- **OpenAI-compatible surface, not a custom SDK.** Projects call `/v1/chat/completions` with a bearer key, so swapping the gateway for a direct provider URL or an OpenAI SDK base URL is a one-line change. Errors keep the OpenAI envelope; usage and finish reasons are preserved; extra parameters pass through.
- **Gateway owns reliability, not clients.** Retry, backoff, fallback, and breakers live in one place, so every caller (RAG, analyst, dashboards, humans) gets the same behavior and the same logs.
- **Shadow prices on local models.** Local llama.cpp models have no per-token bill, so config assigns published-API-style prices ($2/$8 strong, $0.15/$0.60 cheap, $0.50/$2.00 coder per 1M tokens). This makes routing and budget decisions measurable now; pointing at a hosted provider only changes YAML.
- **Reserve-then-settle budgets.** A pessimistic reservation is taken atomically before the call and settled against actual usage afterwards, so concurrent requests cannot overspend a daily budget. Failed requests refund the reservation.
- **Circuit breaker per provider, not per request.** One dead provider must not poison the other; the breaker tracks consecutive retryable failed attempts and lets a single half-open probe test recovery.
- **Exact cache only for temperature 0, semantic cache opt-in and off.** Reproducibility first: a cached response must be a response the model would have produced for the identical request. Semantic hits are tuned separately and default off.
- **Full jitter.** Backoff without jitter synchronizes retrying clients; full jitter (`U(0, cap)`) spreads retry storms and also keeps expected delay half the cap, which lowers the mean latency measured here.
- **Streaming is not retried after commit.** Retrying after tokens have been forwarded would duplicate output; failures after commit are surfaced as an SSE error event and logged as partial.
- **SQLite logging in the request path.** Simple and queryable for a single-node deployment; the load test shows it is part of the per-request overhead. Postgres/Redis backends exist behind interfaces and are unit-tested with fakes.

## Limitations and things I would do next

- **Circuit breaker unit** - counts failed attempts; under 50% random failure the default threshold-5 breaker reduces success from 56% (direct) to 45% (measured above). Tuning to 20 restores 98%. Next: count failed requests or use a sliding error-rate window (e.g. open at ≥50% errors over 20 s with a minimum volume).
- **Rules-based router** - explains and reproduces easily, but sent 33/100 requests to strong and made mean latency worse than always-strong. A model-trained router or embedding-based classifier trained on task outcomes is the natural upgrade; the `routed` policy interface already returns a provider + reason.
- **Postgres / Redis backends** - implemented and unit-tested with fakes; no Docker daemon was available on the build machine so they were not exercised against live servers.
- **Semantic cache** - code path and threshold behavior are unit-tested, but default off and not part of the measured results; enabling it needs its own precision/recall evaluation (wrong hits are worse than misses).
- **Load test scope** - mocks with 20 ms latency isolate gateway overhead, not model throughput; numbers are single-process, localhost, comparative only.
- **Token counting** - uses upstream `usage` when present; estimation fallback uses tiktoken rather than the llama.cpp/Qwen tokenizer, so budget estimates can be slightly off when an upstream omits usage.
- **No distributed gateway state** - breakers, RPM limits and exact memory cache are per process; multiple replicas need Redis for cache/rate limits and shared storage for logs.

## Project layout

```
llm-gateway/
  configs/
    gateway.yaml                    default local config (routed, 3 providers, sqlite)
    gateway.docker.yaml             Compose config (host.docker.internal upstreams)
    gateway.hosted.example.yaml     hosted-provider template
  src/gateway/
    app.py        FastAPI routes, auth, budgets, SSE streaming, dashboard/metrics
    core.py       GatewayService: routing, retry/fallback, cache, streaming, logging
    routing.py    rule-based router + JSON escalation helpers
    reliability.py backoff + jitter + circuit breaker
    cache.py      exact memory/redis cache + optional semantic cache
    budgets.py    RPM + daily budget backends (memory, redis)
    storage.py    request log stores (sqlite, postgres, null)
    metrics.py    Prometheus registry + rendering
    config.py     config dataclasses, YAML load, env overrides, project-root paths
    cli.py        serve / status / logs
    static/dashboard.html
  mock_server/server.py             OpenAI-compatible mock with seeded failures/latency
  evals/
    build_workload.py               builds the 100-request routing workload from public data
    run_routing_eval.py             launches 4 gateway configs, scores accuracy/cost/latency
    run_reliability_eval.py         fault-injection scenarios (direct vs gateway, default vs tuned)
    run_load_eval.py                Locust sweep + cache-on run
  loadtest/locustfile.py
  scripts/
    start_gateways.py               start/stop the four eval gateway processes
    check_eval_gates.py             3-gate regression check over committed evidence
  tests/                            67 tests (platform_shared's 9 tests live in ../shared/tests)
  results/                          measured reports, raw JSONL and summaries
  Dockerfile                       built from the workspace root: docker build -f llm-gateway/Dockerfile .
  pyproject.toml                   declares platform-shared>=0.1
```

`platform_shared` lives in the separate workspace package [`../shared/`](../shared/README.md) (`pyproject.toml`, `src/platform_shared/`, `tests/test_platform_shared.py`); this project imports it from the editable install and declares `platform-shared>=0.1`. CI and Compose live at the workspace root (`../.github/workflows/ci.yml`, `../docker-compose.yml`); there is no `.github/`, `.dockerignore` or `src/platform_shared/` inside this project folder.
