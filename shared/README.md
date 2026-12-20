# platform_shared (separate shared package for the three projects)

Cross-cutting contracts imported at runtime by **llm-gateway**, **hybrid-rag** and **data-analyst**: thin HTTP clients, metric helpers and project-root discovery. They live in this one installable package so no project has to copy-paste them and none imports another project's internals.

In the `shared-workspace` layout, `platform_shared` is a **separate package** (`shared/`, distribution name `platform-shared`) installed editable alongside the three projects. Each project's `pyproject.toml` declares `platform-shared>=0.1` in its dependencies; there is no copy of `platform_shared` inside any project folder. The projects still talk to each other strictly **over HTTP** (gateway `POST /v1/chat/completions`, RAG `POST /v1/retrieve`, `POST /v1/answer`, `POST /v1/collections/{name}/ingest`). This package only provides the thin client wrappers and math shared by the eval scripts.

## Contents

| Module | Exports | Used by |
|---|---|---|
| `platform_shared.clients` | `GatewayClient` (OpenAI-compatible chat completion client with bearer auth, timeout, usage/cost/gateway-header parsing, stream helper), `LLMResponse`, `LLMClientError`, `RetrieverClient` (`/health`, `/v1/collections`, `/v1/retrieve`, `/v1/answer`), `RetrieverError` | hybrid-rag answer/judge/rewrite, analyst generation, gateway evals |
| `platform_shared.metrics` | `percentile`, `summarize_latencies`, `recall_at_k`, `mrr`, `ndcg_at_k`, `bootstrap_ci`, `safe_div`, `cohens_kappa` | retrieval + answer + analyst evals and gate checks |
| `platform_shared.paths` | `find_repo_root` (honours `PLATFORM_ROOT`, otherwise walks up from the caller to the nearest folder containing both `pyproject.toml` and `configs/`, falling back to cwd) | config loaders in all three projects and eval/CLI scripts that resolve `data/`, `configs/` or `results/` from any working directory |

## Install and layout

Package files (committed in the workspace repository):

- `shared/pyproject.toml` - distribution `platform-shared`, discovers packages under `src/`
- `shared/src/platform_shared/{__init__,clients,metrics,paths}.py`
- `shared/tests/test_platform_shared.py`

Install order in the workspace `.venv` (what `scripts/bootstrap.py` and CI run):

```powershell
.\.venv\Scripts\python.exe -m pip install -e .\shared
.\.venv\Scripts\python.exe -m pip install -e ".\llm-gateway[eval]" -e .\hybrid-rag -e ".\data-analyst[dev]"
```

Installing `shared/` first registers `platform-shared 0.1.0` as editable, so the three project installs see their `platform-shared>=0.1` dependency already satisfied and never look for it on PyPI. Each Dockerfile builds from the workspace root with the same ordering: it copies `shared/` and the project folder into `/app`, then runs `pip install -e /app/shared && pip install -e /app`.

There is no vendored copy and no `scripts/sync_shared.py` in this layout: editing `shared/src/platform_shared/` takes effect immediately for all three projects (editable install).

## Usage

```python
from platform_shared.clients import GatewayClient, RetrieverClient

gw = GatewayClient("http://127.0.0.1:8001/v1", api_key="sk-local-dev")
resp = gw.chat([{"role": "user", "content": "Hello"}], model="cheap", temperature=0.0, max_tokens=8)
print(resp.content, resp.provider, resp.cost_usd, resp.latency_ms)

rag = RetrieverClient("http://127.0.0.1:8002")
hits = rag.retrieve("What is a Pod?", collection="k8s_docs", mode="hybrid_rerank", top_k=5)
```

Environment defaults: `GATEWAY_BASE_URL`, `GATEWAY_API_KEY`, `RAG_BASE_URL`.

## Tests

```powershell
# shared package suite (workspace root)
.\.venv\Scripts\python.exe -m pytest shared\tests -q     # 9 passed

# shared + all three project suites, one pytest process per suite
.\.venv\Scripts\python.exe scripts\test_all.py           # 201 passed: 9 shared + 67 gateway + 45 RAG + 80 analyst
```

The 9 shared tests run once in `shared/tests/test_platform_shared.py`; they are not copied into the projects. One test asserts that `platform_shared.__file__` resolves under `shared/src/`. Project suites cover 67 gateway, 45 hybrid-rag and 80 data-analyst tests and import `platform_shared` from the installed editable package.

Covers package origin, percentile/latency summaries, recall/MRR/nDCG edge cases, bootstrap CI determinism, Cohen's kappa arithmetic, and `find_repo_root` marker walk / `PLATFORM_ROOT` override / cwd fallback.

## Design decisions

- **Shared contracts, not shared business logic.** Retrieval, routing, safety and agent loops stay inside their project. `shared/` is a small separate package that all three projects install and depend on, keeping the HTTP contract identical without duplicating code into each folder.
- **HTTP clients in one place.** Timeouts, error envelopes (`LLMClientError`, `RetrieverError`) and gateway telemetry parsing (`x-gateway-*` headers, fallback/cache/attempt counts, shadow cost) are handled once, so every eval records the same fields.
- **Stdlib + httpx + numpy only.** No model libraries, no network at import time; the package installs in seconds and is tiny in the Docker images.
- **Path discovery tolerant of any working directory.** Services and evals can be launched from a project folder, the workspace root or anywhere else; `find_repo_root` anchors to the nearest folder with `pyproject.toml` and `configs/` (Docker sets `PLATFORM_ROOT=/app`), so relative config/data paths stay stable.
