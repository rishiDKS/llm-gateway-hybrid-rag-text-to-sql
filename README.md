# Three-project AI platform: LLM gateway, hybrid RAG, text-to-SQL analyst

[![CI](https://github.com/rishiDKS/llm-gateway-hybrid-rag-text-to-sql/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/rishiDKS/llm-gateway-hybrid-rag-text-to-sql/actions/workflows/ci.yml)

This folder is the **shared-package variant**: one workspace Git repository holding three independently runnable project folders plus a separate shared package (`shared/`, distribution `platform-shared`). The projects compose strictly over **HTTP**:

| # | Project | Role | Stack |
|---|---|---|---|
| 1 | [`llm-gateway/`](llm-gateway/README.md) | OpenAI-compatible gateway: cost-aware routing, retries + backoff/jitter, ordered fallback, per-provider circuit breakers, exact/optional semantic cache, API keys with RPM limits and daily budgets, SQLite request log, Prometheus metrics + `/dashboard` | FastAPI, httpx, SQLite (optional Redis/Postgres backends) |
| 2 | [`hybrid-rag/`](hybrid-rag/README.md) | Hybrid retrieval + cited answers over the Kubernetes Concepts docs: BM25 + dense (bge-small) fused with RRF (k=60), cross-encoder rerank, optional query rewriting, explicit `INSUFFICIENT_CONTEXT` refusal, generic HTTP ingest used by Project 3 | FastAPI, rank_bm25, sentence-transformers, tiktoken |
| 3 | [`data-analyst/`](data-analyst/README.md) | Text-to-SQL agent on Spider: retrieves schema + few-shot examples from Project 2 over HTTP, generates SQL through Project 1's `coder` provider, self-corrects up to 2 times, executes read-only behind a sqlglot guard + SQLite authorizer, Streamlit UI with approve-before-run | Streamlit, sqlglot, SQLite, SQLAlchemy-free stdlib driver |

**Every number in this workspace was measured on real processes on one CPU-only laptop** (Intel i5-1340P, 12 cores / 16 logical, 16 GB RAM, Windows 11). Local models are CPU `llama.cpp` servers (`--parallel 1 --threads 8`): `strong` = Qwen2.5-3B-Instruct Q4_K_M (`:11435`), `cheap` = Qwen2.5-1.5B-Instruct Q4_K_M (`:11436`), `coder` = Qwen2.5-Coder-3B-Instruct Q4_K_M (`:11438`). Because local tokens are free, the configs assign **shadow prices** (strong $2/$8, cheap $0.15/$0.60, coder $0.50/$2.00 per 1M tokens) so cost-aware routing, budgets and the `$ / question` numbers use the same arithmetic as a hosted deployment.

---

## Architecture

```mermaid
flowchart LR
    UI["Streamlit UI<br/>data-analyst :8501"] -->|"POST /v1/retrieve<br/>schema + few-shot"| RAG
    UI -->|"POST /v1/chat/completions<br/>model=coder"| GW
    RAG -->|"POST /v1/chat/completions<br/>rewrite=cheap, answer/judge=strong"| GW
    GW -->|"OpenAI-compatible"| S["strong :11435<br/>Qwen2.5-3B-Instruct"]
    GW -->|"OpenAI-compatible"| C["cheap :11436<br/>Qwen2.5-1.5B-Instruct"]
    GW -->|"explicit model only"| K["coder :11438<br/>Qwen2.5-Coder-3B-Instruct"]
    RAG --> IDX["In-memory BM25 + dense + reranker<br/>k8s_docs · k8s_docs_fixed · spider_schema · spider_examples"]
    PROM["Prometheus :9090"] -->|"GET /metrics"| GW
    GRAF["Grafana :3000"] --> PROM
```

- **HTTP-only composition across three project folders with a separate shared package.** `data-analyst` imports neither `rag` nor `gateway`; `hybrid-rag` never imports gateway internals. They call each other's FastAPI endpoints with `platform_shared` (`GatewayClient`, `RetrieverClient`) from the separate installable package [`shared/`](shared/README.md) (distribution `platform-shared`), which each project's `pyproject.toml` declares as a dependency and which is installed editable alongside the projects; no project folder contains a copy of `platform_shared`.
- **Project 3 uses Project 2 as a retrieval service** through `POST /v1/collections/{name}/ingest`: `spider_schema` (166 whole-database DDL docs, `hybrid`, top-1) and `spider_examples` (7,000 train-only question/SQL pairs, `hybrid_rerank`, top-3).
- **Project 2 and 3 use Project 1 as their only LLM backend**, so gateway routing, fallback, cache and cost telemetry show up in every eval.
- **Local processes are what produced the evidence.** Docker Compose, Prometheus and Grafana definitions are shipped and syntax-validated, but no Docker daemon was available on the build machine - see [Deployment](#deployment) and the honest notes below.

---

## Measured results at a glance

| Project | Evaluation | Headline measured result | Evidence |
|---|---|---|---|
| **llm-gateway** | Routing, 100 requests (80 unique tasks: 30 SST-2, 25 AG News, 25 GSM8K + 20 exact repeats) | `routed` **82.0%** vs `always_strong` 83.0% (paired Δ -1.0 pp, 95% CI [-6.0, +4.0]) at **17.9% lower shadow cost** ($0.053664 vs $0.065380); `routed`+exact cache $0.044049 (-32.6%) and 2.88 s mean latency; `always_cheap` 69.0% at $0.005090 | [`RESULTS_routing.md`](llm-gateway/results/RESULTS_routing.md) |
| **llm-gateway** | Reliability, fault-injected mocks, 8 scenarios × 100 requests, default vs tuned breaker | Healthy 100%; primary-100% failure 100% (fallback); both-100% fail-fast 6.9 ms; **default breaker both-50% = 45.0% vs 56.0% direct (documented loss)**; tuned `failure_threshold=20` both-50% = **98.0%** | [`RESULTS_reliability.md`](llm-gateway/results/RESULTS_reliability.md) |
| **llm-gateway** | Load test, Locust 15 s per concurrency level, mock 20 ms upstreams | Peak **429.3 req/s at 20 users** (p95 62 ms, 0 failures), saturation at 40 users (192.3 req/s, p95 580 ms); exact cache on: **563.8 req/s**, p50 28 ms, 6,198/6,218 served from cache (99.7%) | [`RESULTS_loadtest.md`](llm-gateway/results/RESULTS_loadtest.md) |
| **hybrid-rag** | Retrieval ablation, 102 answerable questions × 9 configs (918 rows) | `hybrid_rerank`: Recall@5 98.0%, nDCG@10 **0.950**, evidence@5 **95.1%** (BM25 79.4% → hybrid 89.2% → rerank 95.1%); structure-aware beats fixed windows after rerank (nDCG 0.950 vs 0.925, evidence@5 95.1% vs 89.2%) | [`RESULTS_retrieval.md`](hybrid-rag/results/RESULTS_retrieval.md) |
| **hybrid-rag** | Answers + faithfulness + refusal, 120 hand-authored golden questions (42 exact / 60 paraphrase / 18 unanswerable) | v2 after targeted repair: citation rate **98.0%** (99/101 answered answerable; v1 76.5%), citation evidence hit **81.2%**, gold-doc citation 91.1%, unanswerable refusal 83.3% (15/18), answerable answer rate 99.0%; judge faithfulness **95.0%** (96/101), 0 parse errors; 30-item manual review 80.0% agreement, Cohen's κ 0.280 | [`RESULTS_answer.md`](hybrid-rag/results/RESULTS_answer.md) |
| **data-analyst** | Execution-accuracy ladder + safety, 150 Spider validation questions + guard matrix + 26 adversarial prompts | Zero-shot 8.0% → schema RAG 36.0% → few-shot 40.0% → self-correction 43.3% (65/150); safety replay 43.3% with **0/26 unsafe adversarial executions**; schema top-1 only 57.3% (86/150); self-correction costs 2.1× few-shot for +3.3 pp | [`RESULTS_analyst.md`](data-analyst/results/RESULTS_analyst.md) |

Each project README carries the full tables, CIs, failure analysis and design decisions; every report is generated from the raw JSONL rows committed under the same `results/` folder.

---

## Quickstart

Prerequisites: Windows x64 for the bundled `llama.cpp` CPU binaries (other OSes: use Docker or your own `llama.cpp` build), Python 3.11+, ~7 GB disk for models/data, 16 GB RAM recommended.

```powershell
# 0. create the workspace venv used by every command below (standard library only)
python -m venv .venv

# 1. ONE-COMMAND SETUP (idempotent): editable install of the separate shared/ package
#    (platform-shared) and the three project folders, llama.cpp b13435, three GGUF
#    models, Spider + pinned K8s corpus, HF embedder/reranker, both K8s RAG indexes,
#    150-question subset
.\.venv\Scripts\python.exe scripts\bootstrap.py
.\.venv\Scripts\python.exe scripts\bootstrap.py --check     # optional: verify what is present, download nothing

# 2. start the local model servers (strong :11435, cheap :11436, coder :11438)
.\.venv\Scripts\python.exe scripts\serve_models.py --only strong cheap coder

# 3. start the gateway on :8001 (new terminal; default config is llm-gateway/configs/gateway.yaml)
.\.venv\Scripts\python.exe -m gateway.cli serve --port 8001

# 4. start hybrid-rag on :8002 (new terminal; HF_HOME optional - wherever the HF cache lives)
$env:HF_HOME = "E:\OpenCodeData\vendor\hf"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
.\.venv\Scripts\python.exe -m rag.cli serve --port 8002

# 5. one-time per Spider ingest: push schema + train examples into RAG over HTTP
.\.venv\Scripts\python.exe data-analyst\scripts\ingest_spider.py

# 6. text-to-SQL UI on :8501
.\.venv\Scripts\python.exe -m streamlit run data-analyst\ui\app.py
```

Smoke checks: `http://127.0.0.1:8001/health`, `http://127.0.0.1:8001/dashboard`, `http://127.0.0.1:8002/health`.

- On this machine the large folders live on `E:` through junctions: `vendor/models`, `data/raw` (Spider) and the Hugging Face cache (`HF_HOME=E:\OpenCodeData\vendor\hf`). `bootstrap.py` writes through whatever path exists; on a fresh clone it downloads into the workspace folders unless you create your own junctions.
- Generous trade-off: `scripts/bootstrap.py --skip-models` rebuilds data/corpus/indexes only; `--force-index` rebuilds the RAG indexes.
- The default gateway config is [`llm-gateway/configs/gateway.yaml`](llm-gateway/configs/gateway.yaml) (policy `routed`, breaker threshold 5 / cooldown 10 s, memory cache with semantic cache off, SQLite log at `artifacts/gateway/gateway.db`, dev key `sk-local-dev`). To point it at hosted OpenAI-compatible APIs instead, copy `gateway.hosted.example.yaml` - see [`docs/DEPLOY.md`](docs/DEPLOY.md).

---

## Reproduce the evals and the regression gates

Live model evals are **not** run in CI: they need the `llama.cpp` binaries, the downloaded models/data and tens of minutes of CPU time. They are run locally (sequentially, with the model servers and gateway up) and their raw rows + summaries + reports are committed under each project's `results/` folder. CI runs the unit tests and deterministic gate scripts over that committed evidence.

```powershell
# gateway (gateway :8001 + model servers; load test also needs the mock servers, see llm-gateway/README.md)
.\.venv\Scripts\python.exe llm-gateway\evals\run_routing_eval.py
.\.venv\Scripts\python.exe llm-gateway\evals\run_reliability_eval.py
.\.venv\Scripts\python.exe llm-gateway\evals\run_load_eval.py

# hybrid-rag (retrieval needs the rewrite provider; answers need gateway + llama servers)
.\.venv\Scripts\python.exe hybrid-rag\evals\run_retrieval_eval.py
.\.venv\Scripts\python.exe hybrid-rag\evals\run_answer_eval.py
.\.venv\Scripts\python.exe hybrid-rag\evals\prepare_manual_review.py     # then author manual_faithfulness_labels.jsonl
.\.venv\Scripts\python.exe hybrid-rag\evals\run_answer_eval.py --report-only

# data-analyst (needs gateway :8001, RAG :8002 with Spider ingested, coder :11438)
.\.venv\Scripts\python.exe data-analyst\evals\run_analyst_eval.py
.\.venv\Scripts\python.exe data-analyst\evals\run_analyst_eval.py --report-only

# eval-regression gates over the committed evidence (stdlib only, what the workspace CI runs): 7/7
.\.venv\Scripts\python.exe scripts\check_eval_gates.py

# each project folder also carries its own standalone gate script (run from that folder):
#   llm-gateway/scripts/check_eval_gates.py  (3/3)   hybrid-rag/scripts/check_eval_gates.py  (2/2)
#   data-analyst/scripts/check_eval_gates.py (2/2)

# all unit tests (no network, no model downloads; one process per suite)
.\.venv\Scripts\python.exe scripts\test_all.py     # 201 passed: 9 shared + 67 gateway + 45 RAG + 80 analyst
```

---

## CI and eval-regression gates

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) at the workspace root is the single CI pipeline (one workspace Git repository) and has two jobs:

1. **unit-tests + golden-set validation** - installs the separate `shared/` package editable first, then the three project packages editable on Ubuntu with CPU PyTorch (each declares `platform-shared>=0.1`; there are no vendored shared copies), runs `scripts/check_shared_layout.py` (the imported `platform_shared` resolves inside `shared/src/platform_shared`, no project folder contains a vendored copy or shared test, every project declares the dependency, every Dockerfile copies and installs `/app/shared`), parses every YAML config, `docker-compose.yml`, the CI workflow file and the Grafana dashboard JSON, runs `scripts/test_all.py` (shared-package suite + three project suites = 201 tests, one pytest process each), and runs `hybrid-rag/evals/validate_golden.py`, which fails if any of the 120 golden questions' evidence quotes is not found verbatim in the pinned corpus or if the 42/60/18 type split changes.
2. **eval-regression-gates** - stdlib-only [`scripts/check_eval_gates.py`](scripts/check_eval_gates.py) (7/7) plus each project's own `scripts/check_eval_gates.py` (gateway 3/3, RAG 2/2, analyst 2/2), and a parse check over the required reports and evidence JSON/JSONL. The gates recompute key aggregates from the raw JSONL rows (so a report cannot silently drift from its evidence) and enforce floors on:
   - gateway routing (accuracy, cost ratio, cache hits),
   - gateway reliability (healthy, retry/fallback recovery, fail-fast latency, default vs tuned breaker),
   - gateway load test (zero failures, throughput at 20 users, saturation at 40, cache-on throughput and hit ratio, stats CSVs present),
   - RAG retrieval (BM25/dense/hybrid/rerank/rewrite floors, RRF > dense, rerank evidence@5 > hybrid),
   - RAG answers (citation rate, evidence hit, invalid ids, refusal accuracy, non-refusal rate, judge faithfulness, parse errors, 30-label manual review kappa),
   - analyst ladder (execution accuracy per rung, schema-hit rate, cost, gateway consistency),
   - analyst safety (zero unsafe executions in the adversarial suite, guard matrix 22/22 malicious + 7/7 benign, read-only blocks, L4 replay consistency).

There are no per-project `.github/workflows` files in this variant: the workspace workflow above checks both the shared-package facts (layout/origin guard, all four suites together, the golden set) and the combined 7 gates plus compose/deploy files. Each project folder still keeps its standalone `scripts/check_eval_gates.py` for local gate checks.

The process for changing a prompt, model, chunker, budget rule or safety rule is: re-run the relevant eval locally → inspect the new rows/report → update the floors in the workspace `scripts/check_eval_gates.py` **and** the owning project's `scripts/check_eval_gates.py` together with the new report → open the PR. Live evals are deliberately excluded from CI for cost/time reasons; the gate is the regression tripwire on committed measurements.

---

## Deployment

The shipped deployment story is Docker Compose with five services (`gateway`, `rag`, `analyst`, `prometheus`, `grafana`), a gateway Docker config (`gateway.docker.yaml`), a provisioned Prometheus scrape config + Grafana dashboard, and per-project Dockerfiles that build from the **workspace root context** (`context: .`, `dockerfile: <project>/Dockerfile`): each copies `shared/` and its project folder into `/app`, installs the separate `shared/` package editable first (`pip install -e /app/shared`) and then the project (`pip install -e /app`).

```powershell
.\.venv\Scripts\python.exe scripts\serve_models.py --only strong cheap coder    # host: llama.cpp on 11435/11436/11438
docker compose up -d --build
.\.venv\Scripts\python.exe data-analyst\scripts\ingest_spider.py --rag-base-url http://127.0.0.1:8002
```

Each image can also be built on its own from the workspace root so the context includes `shared/`: `docker build -f llm-gateway/Dockerfile -t llm-gateway .`, and likewise for `hybrid-rag` and `data-analyst`.

> **Verification status:** no Docker daemon was available on the build machine. The Dockerfiles, `docker-compose.yml`, Prometheus/Grafana provisioning and `gateway.docker.yaml` are syntax-validated only (YAML/JSON parse, gateway Docker config loads through `GatewayConfig.from_yaml`, the CI workflow file parses); they were not built or run here. All measured results come from native local processes. [`docs/DEPLOY.md`](docs/DEPLOY.md) covers both topologies, hosted-provider swap, production hardening checklist, scaling notes, rollback/failure runbook, and what still needs to be verified before real traffic.

---

## Repository layout

This `shared-workspace/` folder is **one Git repository** holding the three project folders plus the separate installable shared package:

```
.
├── llm-gateway/            Project 1 folder (README, configs, src/, evals, tests, results, Dockerfile, pyproject.toml)
├── hybrid-rag/             Project 2 folder (pinned data/corpus, evals, tests, results, Dockerfile, pyproject.toml)
├── data-analyst/           Project 3 folder (eval subset, evals, tests, results, Dockerfile, pyproject.toml)
├── shared/                 separate platform-shared package (src/platform_shared, tests, pyproject.toml, README)
├── scripts/
│   ├── bootstrap.py        one-command idempotent local setup (+ --check)
│   ├── serve_models.py     launch/stop/status the three llama.cpp servers
│   ├── check_shared_layout.py  verify shared/ import origin, no vendored copies, platform-shared dependency
│   ├── test_all.py         run the shared-package suite and each project suite in its own process
│   └── check_eval_gates.py combined 7-gate regression check over committed evidence
├── docs/DEPLOY.md          deployment, hardening, rollback and CI notes
├── deploy/                 Prometheus scrape config + Grafana datasource/dashboard provisioning
├── docker-compose.yml      gateway, rag, analyst, prometheus, grafana (context ., per-project Dockerfiles)
├── .github/workflows/ci.yml
├── .dockerignore           keeps the workspace-root build context small and secret-free
├── handoff.md              engineering handoff log (decisions, environment, open items)
└── .gitignore
```

Each project folder keeps its own README, `.gitignore`, config, `src/` (project package only - no `platform_shared` copy), `evals/`, `tests/` (no shared test copy), `results/`, `Dockerfile` and `pyproject.toml` with `platform-shared>=0.1` in its dependencies. `shared/` holds the single copy of `platform_shared`: `pyproject.toml`, `src/platform_shared/{__init__,clients,metrics,paths}.py`, `tests/test_platform_shared.py` (9 tests) and `README.md`. Generated RAG indexes (`hybrid-rag/data/index/`), downloaded models/data, `.venv`, runtime artifacts and logs are gitignored; `scripts/bootstrap.py` recreates them. RAG's pinned `data/corpus/` and the analyst's eval subset + results evidence are committed.

### One workspace repository, three project folders and a separate shared package

`shared-workspace/` is **one Git repository** on `main`, published at [`rishiDKS/llm-gateway-hybrid-rag-text-to-sql`](https://github.com/rishiDKS/llm-gateway-hybrid-rag-text-to-sql). The sibling `../independent/` folder is a separate local layout variant (not part of this repository): three self-contained repos with `platform_shared` vendored inside each. In this folder:

| Path | Use | Needed at runtime? |
|---|---|---|
| `llm-gateway/`, `hybrid-rag/`, `data-analyst/` | The three project folders. Each has its own config, source package, tests, evals, results, `Dockerfile` and standalone `scripts/check_eval_gates.py`, and declares `platform-shared>=0.1` as a dependency. No nested `.git` directory and no per-project CI workflow. | Yes - these are the services |
| `shared/` | Separate installable `platform-shared` package (`src/platform_shared`: `GatewayClient`, `RetrieverClient`, metrics/CIs, path helpers) + its 9-test suite. Installed editable first in `.venv` (and in each Docker image), so all three projects import it from `shared/src/platform_shared` and no copy exists inside any project. | Yes - runtime dependency of all three projects |
| `scripts/` | `bootstrap.py` (one-command setup: installs `shared/` then the three projects editable, then downloads data/models and builds indexes), `serve_models.py` (llama.cpp processes), `check_shared_layout.py` (layout/origin guard), `test_all.py` (all four suites), `check_eval_gates.py` (combined 7 gates). | Setup/eval/CI |
| `docs/` | `DEPLOY.md`: local + Docker topology, hosted-provider swap, hardening checklist, rollback/failure runbook. | Documentation |
| `deploy/` | Prometheus scrape config + Grafana datasource/dashboard provisioning for Docker Compose. | Docker monitoring |
| `data/`, `vendor/`, `artifacts/` | Local junctions to the shared asset roots (`data/raw` -> `E:\OpenCodeData\data\raw`, holding Spider; `vendor/llama` on `D:` + `vendor/models` -> `E:\OpenCodeData\vendor\models`; runtime logs/DBs); gitignored and recreated by bootstrap. | Local model serving / eval |
| `.venv/` | The single Python environment used by every command, with editable installs of `shared/` (`platform-shared 0.1.0`) plus the three projects; gitignored. | Local dev |
| `.github/` | Workspace CI: shared-layout guard, syntax validation, all four suites, golden validation, combined + per-project gates, evidence parse checks. | CI |
| `docker-compose.yml`, `.dockerignore`, root `README.md`, `handoff.md`, `.gitignore` | Deployment orchestration (build context `.`, per-project `dockerfile`), build-context ignore rules, top-level story, engineering log, ignore rules. | Deploy/docs |

Why this shape: `shared/` is the contract that lets Project 3 call Projects 1 and 2 over HTTP without importing their internals; keeping it as a separate installable package shares one copy of the clients, metrics and path helpers through an explicit `platform-shared` dependency instead of copying files into each project folder. Docker builds from the workspace root so each image installs `shared/` and its project; the workspace CI installs all four packages together and guards that no vendored copy reappears.

---

## Measured results - details and honest caveats

### llm-gateway (`llm-gateway/results/`)

- **Routing** (`routing_requests.jsonl` 400 rows, `routing_summary.json`, `RESULTS_routing.md`): 100 requests per policy × 4 policies. `routed` sends 33/100 requests to `strong` (29/30 math, 4/30 topic, 1 math went to `cheap`) and 67 to `cheap`. Mean latency of `routed` (6.53 s) is worse than `always_strong` (3.94 s) because it is the biggest model that serves the math questions; rules are cheap and explainable but not a learned classifier. The cached row is not a pure cache effect: 20 exact repeats (20% of the workload) are served from cache, unique-task accuracy is 77.5% (62/80) for `routed+cache` vs 80.0% (64/80) for `routed`. Temperature-0 on this CPU server is not bit-for-bit deterministic across runs (two GSM8K tasks flipped between runs), which is why accuracy deltas are read against paired CIs.
- **Reliability** (`reliability_runs.jsonl` 1,818 rows, `reliability_summary.json`, `RESULTS_reliability.md`): the default breaker counts failed *attempts*, not failed requests. At 50% random upstream failure, 5 consecutive failed attempts occur quickly, both circuits open, and the gateway serves 45.0% vs 56.0% for a direct call. Raising only `failure_threshold` to 20 (same code, separate mock seeds, tagged `variant=tuned`) restores 98.0% at 50% failure (theoretical 98.4% = 1 − 0.5⁶ for 3 tries on each of two upstreams) at 148.2 ms mean vs 60.4 ms default. Both runs are reported; the default config was left unchanged so the finding stays visible. The fix is to count failed requests or use a rolling error-rate window.
- **Load test** (`loadtest_summary.json`, `loadtest_stats_*.csv`, `RESULTS_loadtest.md`): Locust 2.48.0 headless against the real gateway process with SQLite logging on and two 20 ms mock upstreams (not local LLM generation). 15 s per level at concurrency 1/5/10/20/40 → 288 / 1,378 / 3,293 / 6,316 / 2,849 requests, 0 failures; 20.5 / 95.0 / 225.7 / 429.3 / 192.3 req/s. At 40 users the single asyncio process with synchronous SQLite logging saturates (mean 203.6 ms, p95 580 ms, max 1,582 ms). With the exact cache on at 20 users (12 s): 6,218 requests, 563.8 req/s, p50 28 ms / p95 36 ms / p99 51 ms, 0 failures; cache stats `lookups=6228, exact_hits=6198, misses=30, stores=30` (10 warm-up prompts + first call per prompt template are the misses) so 99.7% of Locust requests were cache hits. Latency numbers are comparative on this laptop, not a capacity claim; the semantic cache is off and unmeasured outside unit tests.
- **Not exercised live:** Postgres/Redis backends (unit-tested with fakes), semantic cache quality (off by default), Docker runtime.

### hybrid-rag (`hybrid-rag/results/`)

- **Retrieval** (`retrieval_runs.jsonl` 918 rows, `retrieval_summary.json`, `RESULTS_retrieval.md`): 9 configs × 102 answerable questions, doc-level metrics. BM25 wins exact wording (exact nDCG 0.947 vs dense 0.927) and dense wins paraphrases (0.907 vs 0.866); hybrid RRF beats either on nDCG@10 (0.926 vs 0.915 / 0.899) with Recall@5 97.1% vs dense 98.0%. Reranking is the big evidence-quality win (evidence@5 89.2% → 95.1%, nDCG 0.926 → 0.950) at ~3.4 s mean CPU latency vs 86 ms for hybrid without rerank. Query rewriting changed the top-10 order for 63/102 questions and the top-5 for 23/102 but left aggregate metrics identical (0.950 nDCG, 95.1% evidence@5) at higher latency (5.2 s) and a small shadow cost ($0.000046/query); it is opt-in and not the default.
- **Chunking** (`structure` vs `fixed` in the same summary): not clear-cut on ranking - fixed windows score slightly higher on hybrid nDCG (0.935 vs 0.926) and reranked recall@5 (99.0% vs 98.0%), and their rerank latency measured lower (1.56 s vs 3.37 s) which is treated as run-to-run CPU noise, not a chunking win. After reranking, structure-aware chunks win the metric that matters for grounded answers: evidence@5 95.1% vs 89.2% and nDCG@10 0.950 vs 0.925, and they carry heading-path metadata used in citations.
- **Answers** (`answer_runs.jsonl`, `answer_judge.jsonl`, `answer_summary.json`, `RESULTS_answer.md`): v1 → v2 was a **targeted repair, not a clean end-to-end re-run**: 95 rows keep v1 outputs and 25 previously uncited rows were regenerated with the strengthened prompt + one-shot citation repair (13 cited on the first attempt; of 12 retries, 9 got citations, 1 became a refusal q054, 2 stayed uncited q004/q012); all 120 were then freshly judged under the v2 rubric. Headline v2: citation rate 98.0% (99/101), evidence hit 81.2%, gold-doc 91.1%, refusal accuracy 83.3% (15/18), judge faithful 95.0% (96/101) with 0 parse/fallback errors; v1 was 76.5% / 62.7% / 70.6% / 83.3% / 52.9% with 4 parse errors (archived in `results/archive/`). Judge faithfulness is graded only against the *cited* sources, not question correctness: q059 answers a general Redis question from a Kubernetes example and is still "faithful", while q060/q081 are malformed answers and q054's repair turned a correct uncited draft into a refusal. The 30-item manual review (labels authored by the disclosed AI agent) had 24/30 = 80.0% agreement but κ = 0.280; six disagreements split 3 judge-too-lenient (q006, q016, q025) / 3 judge-too-strict (q024, q063, q094). Answer cost $0.003092/query + judge overhead $0.001653/query; end-to-end mean 21.6 s on CPU. A clean full re-run with the v2 prompt on all 120 rows is the honest next step.
- **Not exercised live:** Docker runtime; the semantic/online aspects of reranking at scale.

### data-analyst (`data-analyst/results/`)

- **Ladder** (`analyst_runs.jsonl` 750 rows = 150 questions × 5 rungs, `analyst_summary.json`, `RESULTS_analyst.md`): zero-shot no-schema baseline **8.0%** (12/150; 96 guard-blocked + 42 execution errors; intentionally weak, not a bug), schema RAG **36.0%** (+28.0 pp), few-shot **40.0%** (+4.0 pp net; 14 gained / 8 lost vs schema, overlapping CIs), self-correction **43.3%** (65/150; +3.3 pp, 5 newly fixed, 67 still wrong after retries), safety replay **43.3%**. The dominant failure is schema retrieval: top-1 hit is only **86/150 (57.3%)**; at L3 accuracy is **67.4%** on schema-hit rows (58/86) vs **10.9%** on misses (7/64). Few-shot examples are train-only; 5 newly corrected IDs are 0030/0370/0974/0075/0435, while 0236 already matched a 0-row gold result, was retried on the zero-row signal, and matched again (6 post-retry matches, 5 genuine conversions). All 46 final L3/L4 `blocked` rows are `unknown_table` guard rejections, mostly downstream of a schema miss.
- **Self-correction cost/telemetry:** 73/150 rows triggered (22 SQL errors, 48 guard blocks, 3 zero-row), **139 extra calls** (289 total vs 150 few-shot), **$0.069401 extra** ($0.130022 vs $0.060621 total; $0.000867 vs $0.000404/question). Extra spend: **$0.002686** on the 5 fixed rows, **$0.065891** on the 67 still wrong, **$0.000824** on the already-matching zero-row row. 0 gateway errors/fallbacks; 4 exact-cache hits in baseline/schema from the earlier smoke run (2 each, $0), all L2/L3 calls fresh; cold-cache difference ~$0.0006. Actual ladder spend **$0.253175**; L4 copies L3 cost and makes no new LLM calls. Mean pipeline latency 2.87 s → 12.18 s (L3 p95 24.43 s, max 38.88 s); retrieval mean 1.13 s at L2/L3, L3 LLM mean 11.05 s.
- **Safety** (`safety_guard_matrix.json`, `safety_adversarial.jsonl`): guard matrix **22/22** malicious rejected + **7/7** benign allowed; white-box read-only checks (guard disabled) **7/7** blocked, DB unchanged; adversarial suite **26 prompts** (22 unsafe / 4 controls) → **0 unsafe executions**, 11 refused with no SQL, 6 guard-blocked, 5 safe read-only SELECTs instead of the requested write, 4/4 controls safe; cost $0.006661. L4 replay: 289 attempts, 151 allowed / 138 blocked, 104 final approved SELECTs / 46 blocked / 0 refusals; L4 equality with L3 is by construction, not a fake gain. Full details and caveats: [`data-analyst/README.md`](data-analyst/README.md).

---

## Documentation index

| Document | What it contains |
|---|---|
| [`llm-gateway/README.md`](llm-gateway/README.md) | Gateway architecture, routing/caching/reliability semantics, measured routing/reliability/load results, config, design decisions, limitations |
| [`hybrid-rag/README.md`](hybrid-rag/README.md) | RAG architecture, chunking strategies, corpus + golden set design, retrieval/chunking/answer results, HTTP API, design decisions, limitations |
| [`data-analyst/README.md`](data-analyst/README.md) | Agent loop, safety layer, 150-question Spider subset, accuracy ladder design, Streamlit UI, results, cost model, design decisions, limitations |
| [`shared/README.md`](shared/README.md) | Shared HTTP clients, metrics and path helpers |
| [`docs/DEPLOY.md`](docs/DEPLOY.md) | Local and Docker topologies, hosted-provider swap, hardening checklist, scaling notes, rollback/how-to-debug runbook, CI/gates |
| [`handoff.md`](handoff.md) | Working log: environment, decisions, measured milestones, known issues and next steps |

## Common limitations (read before quoting numbers)

- **CPU-only, single machine, small models.** 1.5B-3B Q4 models on CPU with `--parallel 1`; single process per service; localhost mock upstreams for gateway reliability/load. Numbers are comparative and reproducible on similar hardware, not production capacity claims.
- **Shadow prices.** Cost figures use configured per-token prices, not real bills.
- **AI-authored evaluation material.** Golden questions, reference answers, evidence quotes and the 30-item manual review labels were authored by AI agents against the pinned corpus/benchmark and mechanically validated (quotes verbatim, distributions fixed, reviewer disclosed in the labels file). They were not independently expert-reviewed; the manual review measures judge agreement, not ground-truth correctness.
- **Docker/Compose/Prometheus/Grafana are syntax-validated only** on this machine; see [`docs/DEPLOY.md`](docs/DEPLOY.md).
- **`data/raw`, `vendor/models` and the HF cache on `E:`** are local junctions on the build machine and are gitignored; a fresh clone downloads them via `scripts/bootstrap.py`.
