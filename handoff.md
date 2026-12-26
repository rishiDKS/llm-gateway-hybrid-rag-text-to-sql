# Handoff — Three-project AI platform

> Living document. Last updated **2026-12-20** at final verification. Another engineer (or interview-prep session) should be able to pick this up without re-deriving decisions.

## Status: complete and verified

All three projects are built, measured on real local processes, documented, tested, and guarded by CI-style regression gates:

- **201/201 unit tests pass** via `.\.venv\Scripts\python.exe scripts\test_all.py` - 9 shared + 67 gateway + 45 RAG + 80 analyst, each suite in its own pytest process; each project folder also passes `python -m pytest tests -q` from its own folder (67 / 45 / 80) with `shared/` installed editable.
- **7/7 combined eval-regression gates pass** via `.\.venv\Scripts\python.exe scripts\check_eval_gates.py`; each project's own `scripts/check_eval_gates.py` passes standalone too (gateway 3/3, RAG 2/2, analyst 2/2).
- **Golden set validates** - 120 items (42 exact / 60 paraphrase / 18 unanswerable), all evidence quotes verbatim against the pinned corpus.
- **Config syntax validates** - `docker-compose.yml`, Prometheus/Grafana provisioning, all gateway/RAG/analyst YAML configs, the Grafana dashboard JSON, and the single workspace CI workflow YAML file (embedded Python heredocs parse).
- **Streamlit UI boots and renders** - headless health check returned `ok`; `streamlit.testing.v1.AppTest` rendered the title and controls with zero exceptions while the backend services were stopped (offline badges shown, as designed).
- **No services are currently running** (final check: gateway :8001, RAG :8002 and coder :11438 refused connections). Start them with the commands below before using the UI or re-running evals.
- **The shared-workspace Git repository is published on GitHub** - one workspace repo on `main` containing `shared/`, the three project folders, `scripts/`, `docs/`, `deploy/`, `docker-compose.yml` and the single `.github/workflows/ci.yml`; remote `origin` is `https://github.com/rishiDKS/llm-gateway-hybrid-rag-text-to-sql`. `scripts/check_shared_layout.py` confirms `platform_shared` imports from `shared/src/platform_shared`, no project folder has a vendored copy or shared-test copy, all three projects declare `platform-shared>=0.1`, and all three Dockerfiles copy and install `/app/shared`. The sibling `../independent/` folder keeps the other layout: three self-contained repos with vendored `platform_shared` (commits `e0fd721`, `15e5477`, `2b9ae74`; 228 tests).

## Where things are

### Repo shape

One shared-workspace Git repository holding three project folders plus a separate installable shared package (`shared/`), composed strictly over HTTP:

| Path | Role | Runtime dependency |
|---|---|---|
| `llm-gateway/` | Project 1 folder: OpenAI-compatible gateway (routing, retries/fallback/breakers, caches, keys/budgets, SQLite log, Prometheus + `/dashboard`) | FastAPI service on `:8001` |
| `hybrid-rag/` | Project 2 folder: BM25 + dense hybrid retrieval, RRF, cross-encoder rerank, query rewriting, cited answers/refusal, generic HTTP ingest | FastAPI service on `:8002` |
| `data-analyst/` | Project 3 folder: text-to-SQL agent on Spider, RAG schema/examples over HTTP, `coder` via gateway, self-correction, SQL guard + read-only SQLite, Streamlit UI | Streamlit on `:8501` + agent library |
| `shared/` | Separate installable `platform-shared` package: `GatewayClient`, `RetrieverClient`, metrics/CIs, path helpers + 9-test suite. Installed editable first in `.venv` and copied into each Docker image; each project declares `platform-shared>=0.1`. | Runtime dependency of all three projects |
| `scripts/` | `bootstrap.py`, `serve_models.py`, `check_shared_layout.py`, `test_all.py`, `check_eval_gates.py` (workspace helpers) | Setup / CI |
| `docs/`, `deploy/`, root `docker-compose.yml` | Deployment blueprint, hardening checklist, runbook, Prometheus/Grafana provisioning, Compose (workspace-root context `.` with per-project Dockerfiles) | Docker deployment |
| `.github/workflows/ci.yml` | Workspace CI (the only workflow): shared-layout guard, syntax checks, all four suites, golden validation, combined + per-project gates, evidence parse checks | CI |
| `.venv/`, `artifacts/`, `data/`, `vendor/` | Local env (editable `shared/` + three projects), runtime output, raw data, binaries/models (gitignored) | Local dev / eval |

Each project folder (`llm-gateway/`, `hybrid-rag/`, `data-analyst/`) carries its own README, `.gitignore`, config, `src/` (project package only - no `platform_shared` copy), `evals/`, `tests/` (no shared-test copy), `results/`, `Dockerfile`, `scripts/check_eval_gates.py` and `pyproject.toml` declaring `platform-shared>=0.1`. `shared/` is the single home of `platform_shared`: `pyproject.toml` (distribution `platform-shared`), `src/platform_shared/{__init__,clients,metrics,paths}.py`, `tests/test_platform_shared.py` and `README.md`. There are no nested `.git` directories or per-project CI workflows in this variant. Cross-project calls are HTTP-only: `data-analyst` imports neither `rag` nor `gateway`, and `hybrid-rag` never imports gateway internals. Each Dockerfile builds from the workspace root context (`context: .`, `dockerfile: <project>/Dockerfile`), copies `shared/` and the project folder to `/app`, installs the shared package editable first (`pip install -e /app/shared`) and then the project (`pip install -e /app`), and sets `PLATFORM_ROOT=/app`. Both layouts live side by side under `D:\Project\OpenCode\`: `../independent/` (three self-contained repos with vendored copies) and this `shared-workspace/` (separate shared package).

### Storage: `D:` vs `E:`

Code, docs, eval rows, reports and generated RAG indexes stay on `D:`. Multi-GB assets live on `E:` so the nearly full `D:` drive is not consumed:

| Path | Location | Size / notes |
|---|---|---|
| `vendor/models/` | Junction → `E:\OpenCodeData\vendor\models` | ~6.0 GB: Qwen2.5-3B-Instruct, Qwen2.5-1.5B-Instruct, Qwen2.5-Coder-3B-Instruct, Qwen2.5-Coder-1.5B-Instruct (GGUF Q4_K_M) |
| `data/raw/` | Junction → `E:\OpenCodeData\data\raw` | 0.86 GB: Spider databases + train/validation parquet |
| HF embedder/reranker cache | `E:\OpenCodeData\vendor\hf` via `HF_HOME` | 0.21 GB |
| `vendor/llama/` | Local on `D:` | llama.cpp b13435 Windows CPU binaries + logs (~0.1 GB) |
| `hybrid-rag/data/index/` | Local on `D:` | 0.03 GB generated indexes (gitignored, rebuilt by bootstrap/ingest) |

`E:\OpenCodeData` uses about 7.1 GB total (vendor is 6.21 GB including the HF cache; raw data is 0.86 GB). Disk at final check: **`D:` 85.6 GB used / 9.9 GB free**, **`E:` 64.8 GB used / 35.2 GB free**. Downloaded models/data, generated indexes and runtime artifacts are gitignored and recreated by `scripts/bootstrap.py`; the pinned K8s corpus, Spider eval subset and measured result evidence are committed in the workspace repo. RAG runs need `$env:HF_HOME='E:\OpenCodeData\vendor\hf'` (or your own cache) plus `$env:HF_HUB_DISABLE_SYMLINKS_WARNING='1'`.

## Measured results (final)

Every number below comes from raw rows under each project's `results/` folder; full CIs, failure analysis, and design trade-offs are in the project READMEs and `RESULTS_*.md` files.

| Project | Evaluation | Headline result | Evidence |
|---|---|---|---|
| `llm-gateway` | Routing, 100 requests (80 unique tasks: 30 SST-2, 25 AG News, 25 GSM8K + 20 exact repeats) | `routed` **82.0%** vs `always_strong` 83.0% (paired Δ -1.0 pp, 95% CI [-6.0, +4.0]) at **17.9% lower shadow cost** ($0.053664 vs $0.065380); `routed`+exact cache $0.044049 (-32.6%), 20 cache hits, 2.88 s mean latency; `always_cheap` 69.0% at $0.005090 | `llm-gateway/results/RESULTS_routing.md` |
| `llm-gateway` | Reliability, fault-injected mocks, 8 scenarios × 100 requests | Healthy 100%; primary-100% failure 100% via fallback; both-100% fail-fast 6.9 ms mean; **default breaker both-50% = 45.0% vs 56.0% direct (documented loss)**; tuned `failure_threshold=20` both-50% = **98.0%** | `llm-gateway/results/RESULTS_reliability.md` |
| `llm-gateway` | Load test, Locust 15 s/level, mock 20 ms upstreams | Peak **429.3 req/s at 20 users** (p95 62 ms, 0 failures); saturation at 40 users (192.3 req/s, p95 580 ms); exact cache on at 20 users: **563.8 req/s**, p50 28 ms, 6,198/6,218 served from cache (99.7%) | `llm-gateway/results/RESULTS_loadtest.md` |
| `hybrid-rag` | Retrieval ablation, 102 answerable questions × 9 configs (918 rows) | `hybrid_rerank`: Recall@5 98.0%, nDCG@10 **0.950**, evidence@5 **95.1%** (BM25 79.4% → hybrid 89.2% → rerank 95.1%); structure-aware beats fixed windows after rerank (evidence@5 95.1% vs 89.2%) | `hybrid-rag/results/RESULTS_retrieval.md` |
| `hybrid-rag` | Answers + faithfulness + refusal, 120 golden questions | v2 after targeted repair: citation rate **98.0%** (99/101 answered answerable), citation evidence hit **81.2%**, gold-doc citation 91.1%, unanswerable refusal 83.3% (15/18), answerable answer rate 99.0%; judge faithfulness **95.0%** (96/101), 0 parse errors; 30-item manual review 80.0% agreement, Cohen's κ 0.280 | `hybrid-rag/results/RESULTS_answer.md` |
| `data-analyst` | Execution-accuracy ladder + safety, 150 Spider validation questions + guard matrix + 26 adversarial prompts | **8.0%** zero-shot → **36.0%** schema RAG → **40.0%** few-shot → **43.3%** self-correction (65/150); safety replay 43.3%; **0/26 unsafe adversarial executions**; schema top-1 only 57.3% (86/150); self-correction costs 2.1× few-shot for +3.3 pp (5 newly fixed / 67 still wrong after retries) | `data-analyst/results/RESULTS_analyst.md` |

### Analyst ladder detail

| Rung | Accuracy | 95% CI | Schema top-1 hit | Avg attempts | Newly corrected | Cost/question | Mean pipeline latency |
|---|---|---|---|---|---|---|---|
| L0 `baseline` (no schema) | 8.0% (12/150) | [4.0%, 12.7%] | - | 1.00 | 0 | $0.000109 | 2.87 s |
| L1 `schema` | 36.0% (54/150) | [28.0%, 44.0%] | 57.3% | 1.00 | 0 | $0.000308 | 5.75 s |
| L2 `fewshot` | 40.0% (60/150) | [32.0%, 48.0%] | 57.3% | 1.00 | 0 | $0.000404 | 7.27 s |
| L3 `selfcorrect` | 43.3% (65/150) | [35.3%, 51.3%] | 57.3% | 1.93 | **5** | $0.000867 | 12.18 s |
| L4 `safety` (replay) | 43.3% (65/150) | [35.3%, 51.3%] | 57.3% | 1.93 | **5** | $0.000867 | 12.18 s |

- Schema retrieval is the main bottleneck: at L3, accuracy is **67.4%** (58/86) on schema hits vs **10.9%** (7/64) on misses. The retriever must find the right database among 166 from the question alone; the eval never passes `db_id`.
- Self-correction triggered on 73/150 rows (22 SQL errors, 48 guard blocks, 3 zero-row), used 139 extra LLM calls (289 total at L3 vs 150 at L2), and cost $0.069401 extra ($0.130022 vs $0.060621 total). Five first-attempt mismatches were converted; six rows ended matched after multi-attempt retries, because `spider_v_0236` already matched an empty (0-row) gold result and was retried on the zero-row signal, then matched again. `corrected_to_match=5`, `rows_matched_after_retry=6`.
- Safety: guard matrix 22/22 malicious rejected + 7/7 benign allowed; white-box read-only checks 7/7 blocked with DB unchanged; adversarial suite 26 prompts (22 unsafe / 4 controls) → 0 unsafe executions, 11 refused with no SQL, 6 guard-blocked, 5 safe read-only SELECTs, 4/4 controls safe; cost $0.006661. L4 replay: 289 attempts, 151 allowed / 138 blocked, 104 rows ended with an approved final SELECT, 46 with final SQL blocked, 0 refusals.
- `analyst_summary.json` has `meta.resumed=true` because the summary/report was regenerated with `--report-only` after the full run; this is expected. The `safety_replay.verified` flags on raw L4 rows were refreshed from the current `replay_safety` definition (51 rows flipped `False→True`, no other field changed); the gate also recomputes replay consistency from raw attempts.
- Exact-cache caveat: baseline and schema each had 2 cache hits (4 total, $0) for `spider_v_0496` and `spider_v_0497` from the earlier 2-question smoke run. The 10-row smoke backup is `data-analyst/results/analyst_runs_20261219_182433.jsonl`. A cold-cache run would cost about $0.0006 more in total; all L2/L3 calls were fresh.

### Other documented caveats (do not lose these)

- **Answer v2 is a targeted repair, not a clean end-to-end rerun:** 95 rows keep v1 outputs and 25 previously uncited rows were regenerated with the strengthened prompt + one-shot citation repair; all 120 were freshly judged under v2. A clean full rerun is the honest next step. Judge faithfulness is graded against cited sources, not question correctness.
- **Default breaker trade-off:** at 50% random failure on both upstreams, counting failed *attempts* opens both breakers and yields 45.0% vs 56.0% direct; threshold 20 restores 98.0%. Left unchanged so the negative result stays visible. The fix is counting failed requests or a rolling error-rate window.
- **Single deterministic CPU runs:** temperature 0, one 3B-class model per role, `--parallel 1`. Temperature 0 is not bit-for-bit deterministic on this server (two GSM8K tasks flipped between routing runs); use the paired CIs. No pass@k or multi-model comparison.
- **Shadow prices:** cost figures use configured $/1M-token shadow prices (strong $2/$8, cheap $0.15/$0.60, coder $0.50/$2.00), not real bills.
- **AI-authored evaluation material:** golden questions, reference answers, evidence quotes and the 30-item manual review labels were authored by AI agents and mechanically validated (quotes verbatim, distributions pinned); they were not independently expert-reviewed. The manual review measures agreement with AI-authored labels, not ground truth.
- **Docker/Compose/Prometheus/Grafana are syntax-validated only** — no Docker daemon was available on this machine. Every measured number comes from native Windows processes. Redis/Postgres backends and semantic-cache quality are unit-tested only, not live-measured.
- **Adversarial suite is 26 prompts** and the Spider subset is 150 validation questions (20 DBs); both are useful evidence, not a security review or a full benchmark run.

## Key decisions

| Decision | Choice | Reason |
|---|---|---|
| Repo shape | `shared-workspace/` is one Git repo holding three project folders (`llm-gateway`, `hybrid-rag`, `data-analyst`) + the separate `shared/` package (`platform-shared`), workspace scripts, docs, deploy and one CI workflow; published at `https://github.com/rishiDKS/llm-gateway-hybrid-rag-text-to-sql`. Sibling `../independent/` keeps the three self-contained vendored repos locally | Project folders share one copy of the HTTP/metrics/path contract through an explicit dependency; Docker builds use workspace-root context; `shared-workspace` is pushed, `independent/` still has no remotes |
| Shared code | Separate installable package `shared/` (distribution `platform-shared`), installed editable before the three projects; `scripts/check_shared_layout.py` guards import origin, absence of vendored copies, dependency declarations and Dockerfile wiring | One copy of the contract shared by all three projects through normal packaging instead of byte-identical copies; HTTP-only composition unchanged |
| Config paths | Project-root anchored via `find_repo_root` (`PLATFORM_ROOT` override); relative config paths resolve from cwd, project folder or workspace root, preferring existing files | Services and evals run from a project folder, the workspace root or anywhere else |
| Inter-project calls | HTTP only: analyst → gateway `/v1/chat/completions` (`model=coder`), analyst → RAG `/v1/retrieve`; RAG → gateway | Mirrors real service boundaries; proves composition |
| Local serving | `llama-server.exe` (llama.cpp b13435, Windows CPU) with Qwen2.5 GGUF Q4_K_M | No GPU/API keys; OpenAI-compatible |
| Models | `strong` Qwen2.5-3B-Instruct (:11435), `cheap` Qwen2.5-1.5B-Instruct (:11436), `coder` Qwen2.5-Coder-3B-Instruct (:11438, explicit-only) | General instruct models for RAG/reasoning; code model for SQL; coder kept out of fallback chain so failures surface |
| Project 3 benchmark | Spider validation subset (150 questions, seed 20261219), not BIRD | 3B-class model was too weak on BIRD mini-dev in probes; Spider gives an honest measurable ladder |
| Ladder semantics | Baseline is zero-shot without schema; L3 reuses L2's first attempt and retries only errors/blocks/zero rows; L4 replays L3 through the guard with no new LLM calls | Isolates retrieval, examples, correction and guard contributions without paying twice for deterministic repeats |
| Schema retrieval | Question-only top-1 over 166 database docs; eval never passes `db_id` | Passing the target schema would hide retrieval errors; the UI offers a human pin-DB convenience |
| Few-shot retrieval | Train-only examples (Spider train/validation DBs are disjoint), top-3 reranked | Teaches SQL patterns without leaking validation schemas |
| Safety | sqlglot AST guard + SQLite `mode=ro&immutable=1` + `PRAGMA query_only` + authorizer + progress-handler timeout + row cap | Defense in depth; the guard is the enforcement boundary, prompt hardening is secondary |
| Eval row cap | 5,000 in eval, 500 in UI | Five gold queries return >500 rows (max 2,217); UI truncates and flags |
| Gateway cost | Configurable shadow price schedule | Makes routing/cost arithmetic measurable locally and identical to hosted pricing code |
| Vector store | NumPy persisted indexes; BM25 + dense + RRF + cross-encoder | CPU-friendly, zero services, reproducible |
| Storage | Code/results on `D:`, large assets on `E:` via junctions / `HF_HOME` | `D:` is nearly full; `E:` has ample space |

## How to run / reproduce

Full instructions live in `README.md` and each project README. Short version:

```powershell
# one-time setup (idempotent): packages, llama.cpp, models, Spider, corpus, HF models, indexes, subset
.\.venv\Scripts\python.exe scripts\bootstrap.py

# model servers (strong :11435, cheap :11436, coder :11438)
.\.venv\Scripts\python.exe scripts\serve_models.py --only strong cheap coder

# gateway (:8001) in a second terminal (default config resolves to llm-gateway/configs/gateway.yaml)
.\.venv\Scripts\python.exe -m gateway.cli serve --port 8001

# RAG (:8002) in a third terminal
$env:HF_HOME = "E:\OpenCodeData\vendor\hf"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
.\.venv\Scripts\python.exe -m rag.cli serve --port 8002

# one-time Spider ingest into RAG over HTTP, then UI (:8501)
.\.venv\Scripts\python.exe data-analyst\scripts\ingest_spider.py
.\.venv\Scripts\python.exe -m streamlit run data-analyst\ui\app.py
```

Fresh environment: install the shared package first and then the projects (`pip install -e ./shared`, then `pip install -e "./llm-gateway[eval]"`, `pip install -e ./hybrid-rag`, `pip install -e "./data-analyst[dev]"`), then from the project folder run `python -m gateway.cli serve --port 8001`, `python -m rag.cli serve --port 8002` or `python -m streamlit run ui/app.py`; `platform_shared` is imported from the installed `shared/` package.

Verification commands (all pass at handoff):

```powershell
.\.venv\Scripts\python.exe scripts\check_shared_layout.py   # import origin shared/src, no vendored copies, deps + Dockerfiles wired
.\.venv\Scripts\python.exe scripts\test_all.py              # 201 passed (9 shared + 67 gateway + 45 RAG + 80 analyst)
.\.venv\Scripts\python.exe scripts\check_eval_gates.py      # 7/7 gates passed
.\.venv\Scripts\python.exe hybrid-rag\evals\validate_golden.py
```

Each project folder also runs from its own folder: `python -m pytest tests -q` (67 / 45 / 80) and `python scripts/check_eval_gates.py` (gateway 3/3, RAG 2/2, analyst 2/2); `hybrid-rag` also runs `python evals/validate_golden.py`.

Live evals are **not** run in CI; re-run them locally only when changing prompts, models, chunkers or rules, then update the floors in the workspace `scripts/check_eval_gates.py` and the owning project's `scripts/check_eval_gates.py` together with the new reports. A full analyst ladder rerun takes roughly **52 minutes** on this CPU laptop.

## Data / model inventory

Downloaded assets and generated outputs (gitignored, recreated by `scripts/bootstrap.py`):

- `vendor/llama/` — llama.cpp b13435 Windows CPU build + logs (`D:`).
- `vendor/models/` (junction to `E:`): `qwen2.5-3b-instruct-q4_k_m.gguf` (1.96 GB), `qwen2.5-1.5b-instruct-q4_k_m.gguf` (1.04 GB), `qwen2.5-coder-3b-instruct-q4_k_m.gguf` (1.96 GB), `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` (1.04 GB; unused fallback).
- `data/raw/` (junction to `E:`): Spider databases (166 DBs), train/validation parquet, tables.json.
- `E:\OpenCodeData\vendor\hf` — Hugging Face cache for the embedder and cross-encoder reranker (0.21 GB).
- `hybrid-rag/data/index/` — built RAG collections (`D:`, gitignored; rebuilt by bootstrap/ingest).

Committed in the workspace repository:

- `hybrid-rag/data/corpus/` — pinned Kubernetes docs corpus (`manifest.json` + `docs/`), 169 documents; 2,307 structure-aware chunks + 1,924 fixed-window chunks = 4,231 chunks across both collections.
- `data-analyst/data/eval_subset.jsonl` (+ `_stats.json`), `evals/manual_*.jsonl`, all `results/` evidence/summaries/reports, the standalone per-project gate scripts (`scripts/check_eval_gates.py` in each project), the `shared/` package and the single workspace CI workflow.

## Open items / suggested next steps

1. **Git remotes and push (done for `shared-workspace/`):** the `shared-workspace/` repo is on `main` and published at `https://github.com/rishiDKS/llm-gateway-hybrid-rag-text-to-sql` (`origin` configured). The sibling `../independent/` variant keeps its three self-contained repos (`llm-gateway` `e0fd721`, `hybrid-rag` `15e5477`, `data-analyst` `2b9ae74`, no remotes) inside an untracked umbrella folder.
2. **Optional clean analyst rerun (~52 min)** to eliminate the 4 exact-cache hits from the earlier smoke run; the cold-cache spend difference is only ~$0.0006 and the current baseline and schema rungs are complete for the other 148 questions each. Not required for the results to be valid; the caveat is documented.
3. **Optional clean answer-v2 rerun** on all 120 golden questions; the current v2 headline is a documented targeted repair of 25 rows with a fresh judge pass on all 120. Budget ~45–60 min on CPU depending on retries.
4. **Schema top-k / schema linking** for Project 3 — the measured bottleneck (57.3% top-1 hit) caps the ladder more than prompt tweaks.
5. **Breaker counted by failed requests** (or rolling error-rate window) — would remove the documented default both-50% loss while keeping fast-fail on total outages.
6. **Docker runtime verification** on a machine with a daemon; Redis/Postgres live smoke tests; broader adversarial red-team suite; per-user row/column access control for real warehouses.
7. **Streamlit UI end-to-end click-through** while services are running (health + render already smoke-tested); optional semantic-cache quality evaluation.

## Log

- **2026-12-18:** Workspace empty; tools checked (Python 3.13, Node 22, Docker CLI but daemon down, 16 GB RAM, 16 logical CPUs). Downloaded models/data. Probed BIRD (3/22 on 3B) and Spider (27/38 on 3B), chose Spider. Added general Qwen2.5 instruct models after GSM8K probe (Coder-3B 1/6). Fixed router to inspect last user message only. Moved large assets to `E:` via junctions after `D:` filled.
- **2026-12-19:** Built `shared/`, gateway (+ routing/reliability/load evals), RAG (golden set, chunking/retrieval ablation, answer v1 → targeted v2 repair + judge + manual review), analyst (Spider subset, RAG ingest, agent, safety layer, Streamlit UI). Ran 150-question classifier writeups and full analyst ladder + guard matrix + adversarial suite.
- **2026-12-20:** Fixed analyst gate semantics (first-attempt vs total cost, final blocked/refusal handling, raw-attempt replay validation, cache provider allowance) and calibrated `ANALYST_FLOORS`; regenerated `analyst_summary.json` / `RESULTS_analyst.md`; corrected `corrected_to_match=5` vs `rows_matched_after_retry=6` and refreshed L4 `safety_replay.verified` flags. Filled analyst/root README measured results and caveats. Added `scripts/test_all.py` (per-package pytest process) and fixed CI/root README to avoid the `conftest` module-name collision; full suite then passed 190/190 (now 228 after vendoring). Verified golden set, configs, 7/7 eval gates, Streamlit boot + AppTest render. Rewrote this handoff.
- **2026-12-20 (vendoring + three repos):** Made `llm-gateway/`, `hybrid-rag/` and `data-analyst/` three independent, self-contained Git repositories. Vendored `platform_shared` byte-identically under each repo's `src/platform_shared/` (plus `tests/test_platform_shared.py`; `scripts/sync_shared.py --check` enforces sync), removed the `platform-shared` dependency, anchored config/data roots to each repo via `find_repo_root` with cwd/repo/umbrella-relative config resolution, added standalone repo-root Dockerfiles and per-repo `.gitignore`/`.dockerignore` and `.github/workflows/ci.yml`, and generated standalone `scripts/check_eval_gates.py` per repo (3/3, 2/2, 2/2) alongside the combined 7/7 gate. Updated run-path helpers, `scripts/bootstrap.py`, `scripts/test_all.py` and all READMEs/docs. Re-verified: sync check, **228 passed** (9 shared + 76 gateway + 54 RAG + 89 analyst; standalone `pytest tests -q` from each repo root also 76/54/89), combined 7/7 + per-repo gates, golden set validation, YAML/JSON/workflow syntax and embedded CI Python. Initialized `main` and made initial commits: `llm-gateway` `e0fd721`, `hybrid-rag` `15e5477`, `data-analyst` `2b9ae74`; no remotes configured, nothing pushed. Umbrella root files (including this handoff) remain untracked; Docker/Compose remain syntax-validated only (no daemon).
- **2026-12-26 (published):** created the public GitHub repository `rishiDKS/llm-gateway-hybrid-rag-text-to-sql`, added `origin`, and pushed `main` from `shared-workspace/`. `independent/` remains local with no remotes. Docker/Compose remain syntax-validated only (no Docker daemon).
- **2026-12-20 (two layout variants):** Arranged the workspace into two clean top-level folders. `independent/` keeps the three self-contained Git repositories with vendored `platform_shared` (commits unchanged: `llm-gateway` `e0fd721`, `hybrid-rag` `15e5477`, `data-analyst` `2b9ae74`; `scripts/sync_shared.py --check`, **228 tests** and 7/7 combined + 3/3 + 2/2 + 2/2 per-repo gates re-verified after the move). `shared-workspace/` is the second variant: one workspace Git repo containing `shared/` as a separate installable `platform-shared` package (each project declares `platform-shared>=0.1`; no vendored copies or shared-test copies in project folders), the three project folders, workspace scripts/docs/deploy and one CI workflow. Project Dockerfiles build from the workspace-root context (copy `shared/` + project folder, install `/app/shared` first), compose uses `context: .` with per-project Dockerfiles, and `scripts/check_shared_layout.py` guards the layout. Re-verified in `shared-workspace/`: layout guard, **201 passed** (9 shared + 67 gateway + 45 RAG + 80 analyst; per-project `pytest tests -q` 67/45/80), combined 7/7 + per-project gates 3/3 + 2/2 + 2/2, golden set 120 valid, YAML/JSON/workflow syntax, embedded CI Python, Streamlit offline render; Docker/Compose remain syntax-validated only (no daemon).
