# Deployment story

This is the `shared-workspace/` variant. Three services in three project folders inside one workspace repository, plus a separate shared package (`shared/`, distribution `platform-shared`), composed over one HTTP contract. Each project declares `platform-shared>=0.1` and imports it from `shared/`; no service imports another's code and nothing is vendored into a project folder:

| Service | Port | Image / process | Talks to |
|---|---|---|---|
| `llm-gateway` | 8001 | `llm-gateway/Dockerfile` / `python -m gateway.cli serve` | LLM providers (local `llama.cpp` or hosted OpenAI-compatible APIs) |
| `hybrid-rag` | 8002 | `hybrid-rag/Dockerfile` / `python -m rag.cli serve` | `llm-gateway` (`/v1/chat/completions`) |
| `data-analyst` | 8501 | `data-analyst/Dockerfile` / `streamlit run ui/app.py` | `llm-gateway` (`coder` provider) and `hybrid-rag` (`/v1/retrieve`) |
| Prometheus + Grafana | 9090 / 3000 | upstream images | scrapes `gateway:8001/metrics` |

`hybrid-rag` and `data-analyst` never import each other or the gateway; they only call each other's HTTP APIs (with `platform_shared.clients`, imported from the separate shared package installed alongside the projects, as a thin httpx wrapper for the common OpenAI-compatible client). That is what lets each project be built, tested and shipped as its own service while sharing only the thin contract package.

There are two supported topologies. Both use the same code; only configuration changes.

```mermaid
flowchart LR
    subgraph Host["Single host (laptop / VM)"]
        UI["data-analyst UI<br/>Streamlit :8501"]
        RAG["hybrid-rag<br/>FastAPI :8002"]
        GW["llm-gateway<br/>FastAPI :8001"]
        LLM["llama.cpp servers<br/>strong :11435 · cheap :11436 · coder :11438"]
        PROM["Prometheus :9090"]
        GRAF["Grafana :3000"]
    end
    UI -->|"/v1/retrieve<br/>(schema + few-shot)"| RAG
    UI -->|"chat · model=coder"| GW
    RAG -->|"chat · strong / cheap"| GW
    GW -->|"OpenAI /v1/chat/completions"| LLM
    PROM -->|"GET /metrics"| GW
    GRAF --> PROM
```

## Option A - local processes (what produced every number in the evals)

Requirements: Windows x64 (the bootstrap script pulls the `llama.cpp` Windows CPU build), Python 3.11+, ~7 GB disk for models/data, 16 GB RAM recommended.

Commands below run from the workspace root (the `shared/` package and the three projects are installed editable in `.venv`; `scripts/bootstrap.py` and `scripts/serve_models.py` are workspace helpers because models and raw data are not committed):

```powershell
python scripts/bootstrap.py                 # idempotent: venv packages, llama.cpp, GGUFs, Spider, K8s corpus, indexes, eval subset
.\.venv\Scripts\python.exe scripts\serve_models.py --only strong cheap coder
# terminal 2 - gateway
.\.venv\Scripts\python.exe -m gateway.cli serve --port 8001
# terminal 3 - RAG (HF_HOME optional; defaults to ~/.cache/huggingface)
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
.\.venv\Scripts\python.exe -m rag.cli serve --port 8002
# one-time per Spider/parquet version: ingest schema + train examples into RAG over HTTP
.\.venv\Scripts\python.exe data-analyst\scripts\ingest_spider.py
# terminal 4 - analyst UI
.\.venv\Scripts\python.exe -m streamlit run data-analyst\ui\app.py
```

To run a project in a fresh environment, install the shared package first and then the project: `pip install -e ./shared && pip install -e ./llm-gateway` (or `pip install -e ./hybrid-rag`, `pip install -e "./data-analyst[dev]"`), and run its CLI from that project folder: `python -m gateway.cli serve --port 8001`, `python -m rag.cli serve --port 8002`, or `python -m streamlit run ui/app.py`. Installing `shared/` first lets the project's `platform-shared>=0.1` dependency resolve to the local package. Each project README covers its data/model prerequisites (`HF_HOME`, `SPIDER_DIR`, local `llama.cpp` servers or hosted APIs).

Smoke checks: `GET http://127.0.0.1:8001/health`, `GET http://127.0.0.1:8002/health`, `GET http://127.0.0.1:8001/dashboard`.

> `llm-gateway/configs/gateway.yaml` points at `127.0.0.1`. In local mode this is the same host as the `llama.cpp` servers.

## Option B - Docker Compose

`docker-compose.yml` at the workspace root builds three images from the workspace-root context (`context: .`) with per-project Dockerfiles (`llm-gateway/Dockerfile`, `hybrid-rag/Dockerfile`, `data-analyst/Dockerfile`), plus Prometheus and Grafana. Each Dockerfile copies `shared/` and its project folder to `/app`, installs the shared package first (`pip install -e /app/shared`) and then the project (`pip install -e /app`); a workspace-root `.dockerignore` keeps `.venv`, models, raw data, generated indexes and secrets out of the build context. The gateway container runs with `GATEWAY_CONFIG=/app/configs/gateway.docker.yaml`, which differs from the local config only in provider `base_url`s (`host.docker.internal:11435/11436/11438` instead of `127.0.0.1`); RAG gets `RAG_INDEX_DIR=/app/data/index`, `RAG_CORPUS_DIR=/app/data/corpus` (plus `HF_HOME=/data/hf`), and the analyst gets `SPIDER_DIR=/data/spider`.

```powershell
# prerequisites on the host: bootstrap has downloaded models/data and built hybrid-rag/data/index,
# and the llama.cpp servers are running on the host ports 11435/11436/11438
.\.venv\Scripts\python.exe scripts\serve_models.py --only strong cheap coder
docker compose up -d --build
docker compose ps
curl.exe -s http://127.0.0.1:8001/health
curl.exe -s http://127.0.0.1:8002/health
.\.venv\Scripts\python.exe data-analyst\scripts\ingest_spider.py --rag-base-url http://127.0.0.1:8002
```

- `hybrid-rag/data/index` is bind-mounted read-write because the Spider ingest endpoint writes `spider_schema` and `spider_examples` into it; the corpus is mounted read-only.
- The Hugging Face embedding + reranker weights are cached in the `hf_cache` volume (`HF_HOME=/data/hf`); the first RAG request downloads them.
- Gateway SQLite logs live in the `gateway_artifacts` volume (`/app/artifacts`).
- Grafana is pre-provisioned with the Prometheus datasource and a dashboard (`LLM Gateway`: request rate, success rate, p50/p95 latency, shadow-cost rate, cache lookups, breaker state, fallbacks, tokens/s). Default login `admin` / `admin` - override with `GRAFANA_ADMIN_PASSWORD`.
- Run `docker compose down` to stop; add `-v` to also drop the volumes (logs, HF cache, Grafana state).
- Do **not** run `ingest_spider.py` twice concurrently; each ingest replaces the target collection.

### Building an image individually

Each image builds from the workspace root context so it can include `shared/` (run from the workspace root):

```bash
docker build -f llm-gateway/Dockerfile -t ai-platform/llm-gateway:local .
docker build -f hybrid-rag/Dockerfile  -t ai-platform/hybrid-rag:local  .
docker build -f data-analyst/Dockerfile -t ai-platform/data-analyst:local .
```

The images set `PLATFORM_ROOT=/app`, so in-image config discovery finds `/app/configs/<service>.yaml`. The RAG and analyst images still expect their data mounted or baked in (corpus + indexes for RAG; Spider data at `/data/spider` for the analyst).

> **Verification status:** the Docker daemon was not available on the machine where this platform was built, so the Dockerfiles and `docker-compose.yml` are syntax-validated only (YAML parses, gateway Docker config loads through `GatewayConfig.from_yaml`, the CI workflow parses) and have not been built or run here. Every measured result comes from Option A (native processes). Treat Option B as the deployment blueprint to verify on a machine with Docker.

## Using hosted LLM providers instead of local `llama.cpp`

This is the main reason the gateway is OpenAI-compatible. Copy `llm-gateway/configs/gateway.hosted.example.yaml` to `llm-gateway/configs/gateway.hosted.yaml` (gitignored) and fill in:

1. `base_url` per provider (any OpenAI-compatible endpoint),
2. the provider `model` IDs,
3. API keys via `${ENV_VAR}` placeholders (expanded when the config is loaded),
4. `input_cost_per_1m` / `output_cost_per_1m` from the provider's price list (the local config uses shadow prices).

Then restart with `GATEWAY_CONFIG=configs/gateway.hosted.yaml` from the gateway project folder (or `GATEWAY_CONFIG=llm-gateway/configs/gateway.hosted.yaml` from the workspace root; both resolve relative paths against the gateway project root). In Compose: set `GATEWAY_CONFIG=/app/configs/gateway.hosted.yaml` with your file mounted at `/app/configs/gateway.hosted.yaml` (or set `GATEWAY_API_KEYS_JSON` and the key env vars). RAG and the analyst keep calling `http://gateway:8001/v1` (Compose) or `http://127.0.0.1:8001/v1` (local) unchanged. The `coder` provider can be mapped to a stronger code model for Project 3 without touching `data-analyst`.

Provider entries not in `fallback_order` (like `coder`) are only reachable by an explicit `"model": "coder"` request, so a text-to-SQL call never falls back to the 3B general model by accident.

## Production hardening checklist

What is already in place:

- **Secrets out of git.** Provider keys and gateway API keys can be injected via `${ENV}` expansion in YAML or `GATEWAY_API_KEYS_JSON`; `*.hosted.yaml` is gitignored.
- **Per-key control.** RPM limits, daily budget reservation with `429` + `Retry-After`, SQLite request log per key.
- **Fault isolation.** Retry with full jitter, ordered fallback, per-provider circuit breaker, fail-fast `503` when all circuits are open.
- **Read-only analytics execution.** SQLite opened read-only (`mode=ro` + `PRAGMA query_only`), sqlglot AST guard (single SELECT-only statement, allow-listed functions, no system tables), connection authorizer allowing only SELECT/READ/FUNCTION/RECURSIVE, progress-handler timeout, row cap. See `data-analyst/README.md`.
- **Observability.** Prometheus metrics, Grafana dashboard, `/dashboard`, `/admin/*` snapshots, gateway CLI `status` / `logs`.
- **CI gates.** The workspace `.github/workflows/ci.yml` runs the shared-layout guard, config/workflow syntax checks, unit tests (201), golden-set validation, and `scripts/check_eval_gates.py` (7/7) plus each project's own gate script against the committed measured evidence. There are no per-project CI workflows in this variant.

What you still need before real traffic (and why):

| Area | Current state | Production step |
|---|---|---|
| Gateway replicas | breakers, RPM counters, budget counters and exact cache are per process | move budgets to Redis (`budgets.backend: redis`, `GATEWAY_REDIS_URL`), cache to Redis, logs to Postgres (`storage.backend: postgres`); see gateway README limitations |
| API keys | keys in YAML/env, plaintext comparison | issue per-tenant keys from a secret manager, rotate, hash at rest |
| TLS / ingress | plain HTTP | terminate TLS at a reverse proxy / ingress; keep `/admin/*` on an internal listener |
| Rate limiting | per-key fixed RPM window | sliding window or token bucket in Redis for multi-replica fairness |
| RAG ingestion | authenticated only by network position (endpoint has no key) | put ingest behind admin auth and a job queue; build indexes offline for large corpora |
| Prompt-injection surface | analyst prompt treats retrieved schema/examples as data; SQL output is always guarded | keep the SQL guard as the enforcement boundary; never execute unguarded SQL |
| Backups | SQLite file + index folder | snapshot the artifacts volume and rebuild indexes from pinned corpus/parquet |

## Scaling notes

- **llama.cpp servers** are started with `--parallel 1` and 8 threads. That deliberately serialises generation so evals measure clean per-request latency; a real deployment would run multiple replicas behind the gateway (multiple provider entries) or switch to a vLLM/TGI endpoint for batching.
- **RAG** keeps BM25 + dense matrices in memory (4,231 chunks across both K8s collections; 166 schema docs + 7,000 example docs for Spider) and reranks 10-20 candidates with a CPU cross-encoder (the dominant latency cost: ~3.4 s mean on this laptop). To scale: cache embeddings/reranker warm, shard by collection, or move reranking to GPU/batched inference.
- **Analyst** is stateless per request except for catalog caches; Streamlit sessions hold only UI state. The ladder eval takes the bulk of the time because the 3B `coder` model runs on CPU.

## Rollback and failure runbook

- **Gateway down:** RAG `/v1/answer` returns an explicit error (`gateway` block with the HTTP error) rather than an uncited answer; the analyst surfaces "gateway error" in its attempt timeline; the UI shows the error. `/health` reports provider/cache config for a quick post-restart check.
- **One provider unhealthy:** the circuit opens after `failure_threshold` consecutive retryable failed attempts; requests shift to the fallback provider (`x-gateway-fallbacks`, `fallbacks_total`). Admin view: `GET /admin/circuits` or `gateway status`. After `cooldown_s` a single half-open probe tests recovery.
- **All providers unhealthy:** fail-fast `503 upstream_unavailable` (measured 6.9 ms mean at 100% failure once circuits are open) instead of piling up retries.
- **Bad config change:** provider URLs, models and routing live entirely in YAML; revert the file and restart the gateway. Evaluated behavior is pinned by `scripts/check_eval_gates.py` floors so a routing/retry regression fails CI before deploy.
- **RAG collection corrupted or wrong:** `POST /v1/collections/{name}/ingest` replaces a collection atomically (index files written then swapped); re-run `ingest_spider.py`, or rebuild K8s indexes offline with `python -m rag.cli build-index`.

## CI and eval-regression gates

`.github/workflows/ci.yml` has two jobs:

1. **unit-tests** - installs the separate `shared/` package editable first, then the three project packages editable on Ubuntu with CPU PyTorch (each project declares `platform-shared>=0.1`; no vendored copies), runs `scripts/check_shared_layout.py` (import origin under `shared/src/platform_shared`, no vendored copies in projects, dependency declared, Dockerfiles copy and install `/app/shared`), validates all YAML/JSON configs, `docker-compose.yml`, the CI workflow file and the Grafana dashboard JSON, runs all unit tests via `scripts/test_all.py` (one pytest process per suite: shared package + gateway, RAG, analyst = 201 tests; no model downloads, no network), and runs `hybrid-rag/evals/validate_golden.py` (120 golden questions, every evidence quote matched verbatim against the pinned corpus).
2. **eval-regression-gates** - stdlib-only `scripts/check_eval_gates.py` (7/7) plus each project's own `scripts/check_eval_gates.py` (gateway 3/3, RAG 2/2, analyst 2/2) and a parse check over the required reports and evidence JSON/JSONL. The combined script recomputes aggregates from the raw JSONL rows (so a report cannot silently drift from its evidence) and enforces floors on the measured results:
   - gateway routing: routed accuracy within 5 pp of always-strong, routed cost <= 90% of always-strong, routed+cache <= 75%, cache hits == 20;
   - gateway reliability: healthy 100%, both_20 >= 97%, primary_100 and primary_50 >= 98%, tuned (threshold 20) both_50 >= 95%, fail-fast mean < 50 ms at 100% failure; the default both_50 value is pinned at the documented 45% floor until the breaker counts failed requests rather than failed attempts;
   - load test: throughput, error-rate and cache-off vs cache-on latency floors (see `RESULTS_loadtest.md`);
   - RAG retrieval: BM25/dense/hybrid/rerank/rewrite floors and RRF > dense alone, rerank evidence@5 > hybrid;
   - RAG answers: citation rate, citation evidence hit, invalid citations, refusal accuracy, non-refusal rate, judge faithfulness, and manual-review Cohen's kappa;
   - analyst: ladder accuracy floors, schema-hit rate, safety/adversarial outcomes and cost.

Live model evals are **not** run in CI: they need the `llama.cpp` binaries and ~7 GB of models/data and take tens of minutes on CPU. The workflow to change a prompt, model, or rule is: re-run the relevant eval locally -> inspect `results/` -> update the floor in the workspace `scripts/check_eval_gates.py` and the owning project's `scripts/check_eval_gates.py` only together with the new report -> open the PR.
