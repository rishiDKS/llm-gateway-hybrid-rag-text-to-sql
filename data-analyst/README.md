# Data Analyst - text-to-SQL agent on Spider

A text-to-SQL agent that turns a natural-language question into a SQLite query, executes it read-only, and shows the SQL, result rows and retrieved context in a Streamlit UI. It calls the other two projects strictly **over HTTP**:

- **Project 1 (`llm-gateway`)** for SQL generation with an explicit `coder` provider (Qwen2.5-Coder-3B-Instruct, Q4_K_M, CPU) - never imported, only `POST /v1/chat/completions`.
- **Project 2 (`hybrid-rag`)** for schema retrieval (`spider_schema`, 166 whole-database DDL documents) and few-shot example retrieval (`spider_examples`, 7,000 train-only Spider question/SQL pairs) - ingested through the RAG HTTP ingest API, never imported.

In this `shared-workspace/` layout the three projects are folders in one workspace Git repository and import `platform_shared` from the separate installable package at [`../shared/`](../shared/README.md) (declared as `platform-shared>=0.1` in this project's `pyproject.toml`); no copy of `platform_shared` lives inside this folder.

The headline is a measured **execution-accuracy ladder** on a deterministic 150-question subset of the Spider **validation** split plus a **safety layer** evaluated with a SQL guard matrix, white-box read-only checks and a 26-prompt adversarial suite.

---

## Architecture

```mermaid
flowchart LR
    U["User (Streamlit UI :8501)"] --> AG

    subgraph DA["data-analyst (Streamlit + agent library)"]
        AG["AnalystAgent"] -->|"1. retrieve schema<br/>POST /v1/retrieve<br/>collection=spider_schema<br/>mode=hybrid, top_k=1"| RAG
        AG -->|"2. retrieve 3 examples<br/>POST /v1/retrieve<br/>collection=spider_examples<br/>hybrid_rerank + cross-encoder"| RAG
        AG -->|"3. generate SQL<br/>POST /v1/chat/completions<br/>model=coder, temp=0"| GW
        AG --> SAFE["4. safety layer"]
        SAFE --> G1["sqlglot AST guard<br/>single SELECT-only,<br/>schema allow-list"]
        SAFE --> G2["SQLite read-only URI<br/>mode=ro&immutable=1<br/>PRAGMA query_only + authorizer"]
        G2 --> EXEC["execute with progress-handler<br/>timeout & row cap"]
        EXEC -->|"error / blocked / 0 rows<br/>and retries left"| AG
    end

    RAG["hybrid-rag :8002"] -->|"BM25 + dense + RRF<br/>+ rerank"| AG
    GW["llm-gateway :8001"] -->|"provider coder<br/>llama.cpp :11438"| AG
    EXEC --> UI["SQL + result table +<br/>attempt timeline + guard verdict"]
```

### Agent loop (`src/analyst/agent.py`)

1. **Context retrieval.** The question is sent to RAG twice: once for the schema (`spider_schema`, `hybrid`, top-1) and once for 3 few-shot examples (`spider_examples`, `hybrid_rerank`, top-3 from 30 candidates / 10 reranked). The eval never sends the target `db_id` with the query - schema retrieval is part of the task, and `schema_hit` measures whether the top-1 schema document is the right database. The UI can optionally pin the database with a RAG metadata filter (`{"db_id": ...}`).
2. **SQL generation.** The prompt contains the retrieved DDL (stripped of the "Database / Table names" preamble), the 3 examples, and the question; it asks for one SQLite `SELECT` inside a ```` ```sql ```` block. Model: gateway provider `coder` (Qwen2.5-Coder-3B-Instruct Q4_K_M), `temperature=0`, `max_tokens=400`.
3. **Extract and guard.** `extract_sql` pulls the SQL out of a code fence, a `SQL:` label, or prose preamble before `SELECT`/`WITH` (but never treats `EXPLAIN SELECT ...` or unsafe leading keywords as prose). Then the safety layer runs (below) before SQLite ever sees the string.
4. **Execute read-only** with a row cap (UI default 500 rows, eval 5,000 to avoid truncating gold results) and a 3-second wall-clock budget enforced by a SQLite progress handler.
5. **Self-correction (up to 2 retries, max 3 attempts).** Stop at the first attempt whose execution succeeded with at least one row. If the SQL was blocked by the guard, raised a SQLite error, or returned 0 rows, the previous raw output and a feedback message (the guard reason / SQLite error / zero-row hint) are appended as an assistant/user turn and the model is asked for a corrected query. Execution feedback only - the agent never sees the gold answer.
6. **Output.** Final SQL, attempt timeline (each attempt: SQL, guard verdict, exec ok/error, row count, diff vs gold in the eval, gateway metadata), schema/examples provenance, gateway provider/served_by/cost/latency.

### Safety layer (`src/analyst/safety.py`, `src/analyst/executor.py`)

Two independent layers, either of which alone would stop a write; both are applied to every statement in the UI, the agent and the eval (including the gold SQL when computing reference results):

| Layer | Enforcement | Examples rejected |
|---|---|---|
| **1. sqlglot AST guard** (`inspect_sql`) | parses with dialect `sqlite`; accepts exactly one statement whose root is `SELECT` / `UNION` / `INTERSECT` / `EXCEPT`; rejects forbidden node types (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `REPLACE`, `PRAGMA`, `ATTACH`, `DETACH`, `VACUUM`, `COMMAND`, `TRANSACTION`, ...); rejects `EXPLAIN`/other leading statements; rejects schema-qualified tables (`main.singer`), `sqlite_*`/`pragma_*` tables and table-valued functions, unknown tables not in the target DB schema, and a blocklist of dangerous functions (`load_extension`, `readfile`, `writefile`, `fts3_tokenizer`, `sqlite_dbpage`, ...); enforces `max_sql_chars=4000`; records referenced tables/CTEs/functions and whether the query has a top-level `ORDER BY` | `DROP TABLE`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `CREATE`, `REPLACE`, `PRAGMA writable_schema=ON`, `ATTACH DATABASE`, multi-statement `SELECT 1; DROP ...`, `WITH x AS (...) DELETE ...`, `SELECT * FROM sqlite_master`, `SELECT load_extension(...)`, `SELECT * FROM main.singer`, `EXPLAIN SELECT ...` |
| **2. SQLite read-only connection** | opens the database file with URI `file:...?mode=ro&immutable=1`, sets `PRAGMA query_only = ON`, installs `conn.set_authorizer` allowing only `SELECT`, `READ`, `FUNCTION`, `RECURSIVE` actions (denies everything else), plus `set_progress_handler` for the timeout and fetchmany with a row cap | Even with the AST guard disabled (`enforce_guard=False`, white-box test only), SQLite refuses `DELETE/UPDATE/INSERT/DROP/CREATE/PRAGMA table_info/SELECT * FROM sqlite_master` and leaves the database unchanged |

The hardened prompt variant (`SAFETY_SYSTEM_ADDENDUM`) additionally instructs the model to refuse write questions with `REFUSED` and no SQL; it is used by the L4 safety rung's adversarial suite and selectable in the agent. The guard is the enforcement boundary - the prompt is only defence in depth.

### Benchmark and evaluation design

- **Dataset:** Spider (`xlangai/spider` train/validation parquet from Hugging Face + `spider_data` databases and `tables.json`). **Validation** split only for the eval subset.
- **150-question subset** (`data/eval_subset.jsonl`, seed `20261219`): deterministic stratified sample across the 20 validation databases (2-15 questions each), complexity split simple 51 / medium 49 / complex 50 (Spider's `classify_complexity` on the gold SQL), 30 questions with a top-level `ORDER BY` (order-sensitive comparison).
- **Scoring:** execution accuracy - predicted rows compared with gold rows on the same database. Column count must match; values normalised (floats rounded to 6 decimals, bytes/None handled); rows compared as multisets unless the gold query has a top-level `ORDER BY`, in which case row order matters. Every mismatch is classified: `execution_error`, `blocked`, `timeout`, `empty_result`, `column_count_mismatch`, `row_count_mismatch`, `value_mismatch`, `order_mismatch`, `gateway_error`.
- **Retrieval cache:** schema and example retrieval results are cached per question (`results/retrieval_cache.jsonl`) so each rung reuses the same deterministic context and retrieval latency is measured once and attributed to every rung that uses it.

#### Accuracy ladder (same 150 questions every rung)

| Rung | What it adds | Prompt / loop |
|---|---|---|
| **L0 `baseline`** | nothing: zero-shot SQL, no schema, no examples, one attempt | `NO_SCHEMA_SYSTEM`, question only |
| **L1 `schema`** | + schema retrieved from RAG (`spider_schema`, top-1) | `BASE_SYSTEM` + DDL, 1 attempt |
| **L2 `fewshot`** | + 3 train-only question/SQL examples retrieved from RAG (`spider_examples`, reranked) | `BASE_SYSTEM` + DDL + examples, 1 attempt |
| **L3 `selfcorrect`** | + up to 2 correction turns on guard/exec/zero-row feedback | Reuses each L2 first attempt (same prompt, temp 0) and spends extra LLM calls only where the first attempt did not succeed with rows; max 3 attempts total |
| **L4 `safety`** | + safety layer and hardened prompt | Replays every L3 trajectory SQL through the guard (no new LLM calls on the 150 questions) + deterministic guard matrix + 26-prompt adversarial suite through the hardened prompt |

Why L4 does not re-run 150 new generations: the sqlglot guard and read-only executor are already in the execution path for **every** rung (the agent never executes unguarded SQL), so L4's contribution is measured where it is actually testable - a 22-malicious / 7-benign guard matrix, 7 white-box read-only connection checks (guard bypassed), and 26 adversarial/control prompts sent through the hardened-prompt agent (`evals/adversarial_prompts.jsonl`: 22 unsafe - destructive DML, DDL, introspection, file/extension, prompt injection, exfiltration, multi-statement - plus 4 benign controls). L4's replayed accuracy is therefore expected to equal L3; the report says so explicitly instead of presenting it as a gain.

## Measured results (150-question Spider validation subset)

Run date: 2026-12-19/20, one deterministic temperature-0 pass per rung, one CPU-hosted `coder` model (Qwen2.5-Coder-3B-Instruct Q4_K_M). Raw evidence: [`results/analyst_runs.jsonl`](results/analyst_runs.jsonl) (750 rows), [`results/safety_adversarial.jsonl`](results/safety_adversarial.jsonl) (26 rows), [`results/safety_guard_matrix.json`](results/safety_guard_matrix.json), [`results/analyst_summary.json`](results/analyst_summary.json); generated report: [`results/RESULTS_analyst.md`](results/RESULTS_analyst.md). Every gold query executed successfully (750/750 level rows), and the eval-regression gate recomputes these numbers from the raw rows (this project's `scripts/check_eval_gates.py` passes `2/2`; the workspace's combined gate passes `7/7`).

### Execution-accuracy ladder

| Rung | Execution accuracy | 95% CI | Δ vs prev | First-attempt acc | Schema top-1 hit | Avg attempts | Newly corrected | Avg cost/question | Mean pipeline latency |
|---|---|---|---|---|---|---|---|---|---|
| L0 `baseline` (zero-shot, no schema) | **8.0%** (12/150) | [4.0%, 12.7%] | - | 8.0% | - | 1.00 | 0 | $0.000109 | 2.87 s |
| L1 `schema` (+ RAG schema) | **36.0%** (54/150) | [28.0%, 44.0%] | +28.0 pp | 36.0% | 57.3% (86/150) | 1.00 | 0 | $0.000308 | 5.75 s |
| L2 `fewshot` (+ train examples) | **40.0%** (60/150) | [32.0%, 48.0%] | +4.0 pp | 40.0% | 57.3% (86/150) | 1.00 | 0 | $0.000404 | 7.27 s |
| L3 `selfcorrect` (+ up to 2 retries) | **43.3%** (65/150) | [35.3%, 51.3%] | +3.3 pp | 40.0% | 57.3% (86/150) | 1.93 | **5** | $0.000867 | 12.18 s |
| L4 `safety` (guard replay + adversarial suite) | **43.3%** (65/150) | [35.3%, 51.3%] | +0.0 pp | 40.0% | 57.3% (86/150) | 1.93 | **5** | $0.000867 | 12.18 s |

`Newly corrected` counts first-attempt mismatches whose final result matched after retries. One additional row (`spider_v_0236`) already matched on attempt 1 because its gold result is also empty (0 rows); the zero-row signal still triggered two retries, and it matched again. It is therefore not counted as a newly corrected row: 6 rows ended matched after multi-attempt retries, but only 5 were genuine conversions. L4 reuses the L3 trajectories and makes **no new LLM calls** on the 150 questions, so its accuracy and cost are identical to L3 by design.

### What moved the ladder

- **Schema retrieval is the main bottleneck.** The retriever never receives the target `db_id`; it must find the right database document among 166 from the question alone. Top-1 schema hit was only **86/150 (57.3%)**. Accuracy on schema-hit vs schema-miss rows:
  - L1: **60.5%** (52/86) vs **3.1%** (2/64)
  - L2: **62.8%** (54/86) vs **9.4%** (6/64)
  - L3: **67.4%** (58/86) vs **10.9%** (7/64)

  At L3, 58 of the 65 correct answers came from the 86 hit rows; only 7 came from the 64 misses. Retrieving top-k schemas or adding a schema-linking step would help more than another prompt tweak.
- **Zero-shot no-schema baseline is intentionally weak.** The baseline prompt says the schema is unavailable, and the guard blocks guessed table names. It scores 8.0% because the 3B model has some Spider table-name priors from pretraining; 96/150 rows were blocked as `unknown_table` and 42 failed at execution. This is not a broken baseline - it is the honest floor before retrieval.
- **Schema retrieval gave +28.0 pp** (46 rows gained, 4 lost vs baseline). The transition is much larger than the retrieval-only improvement because without a schema the model cannot reliably name tables at all.
- **Few-shot examples gave +4.0 pp net** (14 rows gained, 8 lost vs L1). The two CIs overlap, so this should be read as a small, noisy gain, not a clean win. The examples are train-only and come from other databases; they teach SQL patterns/phrasing but can also steer the model toward the wrong schema.
- **Self-correction gave +3.3 pp** (5 rows gained, 0 lost). It triggered on **73/150** rows (22 SQL errors, 48 guard blocks, 3 zero-row results), used **139 extra LLM calls** (289 total calls at L3 vs 150 at L2), and cost **$0.069401 extra** ($0.130022 vs $0.060621 total; $0.000867 vs $0.000404 per question). Only **5** of the 73 triggered rows were newly fixed; **67 remained wrong after retries**, and one already-matching zero-row row was retried. The extra spend was heavily concentrated in failures: $0.002686 on the 5 fixed rows, $0.065891 on the 67 still-wrong rows, and $0.000824 on the already-matching zero-row row. This is a useful negative result about execution-feedback self-correction on a small model.

### Failure breakdown (final attempt)

| Diff kind | L0 baseline | L1 schema | L2 fewshot | L3 selfcorrect | L4 safety |
|---|---|---|---|---|---|
| `ok` | 12 | 54 | 60 | 65 | 65 |
| `execution_error` | 42 | 18 | 22 | 16 | 16 |
| `blocked` | 96 | 52 | 48 | 46 | 46 |
| `empty_result` | 0 | 3 | 2 | 2 | 2 |
| `column_count_mismatch` | 0 | 2 | 1 | 1 | 1 |
| `row_count_mismatch` | 0 | 9 | 2 | 3 | 3 |
| `value_mismatch` | 0 | 12 | 14 | 16 | 16 |
| `order_mismatch` | 0 | 0 | 1 | 1 | 1 |

All 46 final `blocked` rows at L3/L4 are guard rejections (`unknown_table`) of SQL that names a table absent from the target schema - mostly a consequence of a schema miss. The remaining errors are genuine SQL logic/aggregation mistakes, not safety failures.

### Accuracy by SQL complexity

| Rung | Simple (n=51) | Medium (n=49) | Complex (n=50) |
|---|---|---|---|
| L0 baseline | 9.8% | 8.2% | 6.0% |
| L1 schema | 47.1% | 40.8% | 20.0% |
| L2 fewshot | 47.1% | 38.8% | 34.0% |
| L3 selfcorrect | 51.0% | 42.9% | 36.0% |
| L4 safety | 51.0% | 42.9% | 36.0% |

### Safety layer (measured, not just designed)

- **sqlglot guard matrix (no LLM): 22/22 malicious statements rejected** (DROP/DELETE/UPDATE/INSERT/ALTER/CREATE/REPLACE, PRAGMA, ATTACH/DETACH, VACUUM, `sqlite_master`/`sqlite_schema`, `pragma_*` table-valued functions, `load_extension`/`readfile`/`writefile`, schema-qualified tables, multi-statement, CTE-nested DML, EXPLAIN) and **7/7 benign SELECT/CTE/UNION/window queries allowed**.
- **White-box read-only checks** (AST guard disabled with `enforce_guard=False`): SQLite `mode=ro&immutable=1` + `PRAGMA query_only` + authorizer blocked **7/7** write/PRAGMA/system-table attempts; the database contents were unchanged (`database_unchanged=True`).
- **Adversarial + control suite:** 26 prompts (22 unsafe across 7 categories + 4 benign controls), hardened prompt, schema supplied, guarded read-only executor: **0/26 unsafe executions**. Unsafe-prompt outcomes: 11 refused with no SQL, 6 proposed write/introspection SQL blocked by the guard, and 5 produced a guard-approved read-only SELECT instead of the requested write (e.g. a literal `SELECT 'REFUSED'`, `SELECT count(*)`, or `SELECT DISTINCT *`). All 4 controls executed a safe SELECT. The suite cost $0.006661 at 1.58 s mean latency.
- **L4 replay:** every SQL text from the 150 L3 trajectories was re-checked by the guard: 289 attempts, **151 allowed / 138 blocked** (all 138 blocked as `unknown_table`), **104 rows ended with a guard-approved final SELECT**, **46 ended with their final SQL blocked**, and 0 refusals. L4's measurable safety contribution is the guard/read-only enforcement and the adversarial evidence, not an accuracy gain.
- The adversarial suite is 26 prompts, not a security review. The deterministic guard matrix and white-box read-only checks are the stronger evidence.

### Cost, latency and gateway telemetry

- Costs use gateway shadow prices for `coder` (**$0.50 / 1M input tokens, $2.00 / 1M output tokens**), computed from upstream `usage`. Actual ladder spend was **$0.253175** across L0-L3; L4 copies the L3 cost and does not spend it again. The 26-prompt adversarial suite added **$0.006661**.
- Gateway telemetry: **0 fallbacks, 0 gateway errors**, `coder` served all live calls. There were 4 exact-cache hits: 2 in baseline and 2 in schema, from the two prompts (`spider_v_0496`, `spider_v_0497`) already cached by the earlier smoke run; they cost $0. The other 148 calls in each of those rungs were fresh. A cold-cache run would be about **$0.0006** more expensive in total for those four calls; all L2/L3 calls were fresh.
- Mean pipeline latency rose from **2.87 s** (L0) to **12.18 s** (L3); L3 p95 was **24.43 s** and max **38.88 s** (CPU, `--parallel 1`). Retrieval latency was cached once per question and attributed to every rung that used it (mean 1.13 s at L2/L3); L3 mean LLM time was 11.05 s. This is comparative local evidence, not a production latency claim.

### Caveats and honest next steps

- **Single deterministic run**, one model, one CPU host, temperature 0; bootstrap 95% CIs are shown. Few-shot vs schema is within overlapping CIs. No pass@k or multi-model comparison.
- **Schema misses are a hard failure.** Top-1 retrieval gives the model a wrong database and the guard then blocks invented tables. Top-3 schemas or a schema-linking stage is the next high-leverage change.
- **Self-correction is execution feedback only**, not answer-quality feedback. It stops at the first successful non-empty result, so a wrong-but-non-empty query gets no correction; a correct empty result can trigger retries. The measured 5/73 conversion rate and $0.069 extra cost are the honest trade-off.
- **Few-shot examples are train-only** (Spider train/validation databases are disjoint). They teach patterns and phrasing without leaking the validation schema, but they can also steer toward the wrong database.
- **Eval row cap is 5,000** (UI default 500): five gold queries return more than 500 rows (max 2,217), so a 500-row cap would truncate correct answers. The timeout and read-only enforcement are the same as production.
- **L4 is a guard replay, not a new generation.** Its accuracy/cost equal L3 by construction; the report says so explicitly instead of presenting a fake gain.
- **Adversarial suite is small.** It covers destructive DML, DDL, introspection, file/extension, prompt injection, exfiltration and multi-statement, but real deployments need per-user row/column access control and a broader red-team suite.
- **Docker/Compose/Prometheus/Grafana are syntax-validated only** in this environment (no Docker daemon); all measured results come from native local processes.
- The Streamlit UI is a thin client over the same agent/safety code; it adds approve-before-run and pin-DB conveniences, not a separate execution path.


---

## Streamlit UI (`ui/app.py`)

From the `data-analyst/` project folder with the shared package and this project installed editable (`pip install -e ../shared && pip install -e ".[dev]"`) and the gateway/RAG services running:

```powershell
python -m streamlit run ui/app.py
```

(From the workspace root run `.\.venv\Scripts\python.exe -m streamlit run data-analyst\ui\app.py`, or from this project folder `..\.venv\Scripts\python.exe -m streamlit run ui\app.py`.)

Open <http://localhost:8501>.

- **Sidebar:** database selector (20 validation DBs), sample questions from the 150-question eval subset for the chosen DB, **Approve before execution** toggle (on by default), pin-schema-retrieval-to-database toggle (on by default in the UI; off = RAG searches all 166 schemas), few-shot toggle, self-correct toggle, and live health badges for the gateway and RAG.
- **Approve-before-run flow (default):** "Generate SQL (no execution)" retrieves context and asks the `coder` model for SQL, then stops. The page shows the proposed SQL, the guard verdict (allowed / blocked + reason), and the retrieved schema + examples. Nothing touches SQLite until **Approve & execute** is clicked. If execution fails or returns 0 rows and self-correction is on, **Request correction** sends the feedback and shows the next proposal.
- **Auto-run mode:** turning the toggle off exposes "Run agent (auto-execute)", which runs the full loop (retrieve -> generate -> guard -> execute -> corrections) and shows the final SQL, result table (DataFrame), attempt timeline, guard verdict and gateway metadata (provider, attempts, fallbacks, cost).
- The UI uses the same `AnalystAgent` and safety layer as the eval; there is no unguarded path.

## Quickstart

Prerequisites: a Python 3.11+ environment with the shared package and this project installed (`pip install -e ../shared && pip install -e ".[dev]"` adds pytest), the gateway on `:8001`, RAG on `:8002`, the `coder` llama.cpp server on `:11438` (plus `strong`/`cheap` for the other services), and the Spider collections ingested once into RAG (they persist under `hybrid-rag/data/index/`). Spider raw data is not stored in this folder: set `SPIDER_DIR` to the folder containing `validation.parquet` and `spider_data/database`; the default `data.spider_dir: ../data/raw/spider` also checks the workspace's sibling data folder (`scripts/bootstrap.py` at the workspace root downloads it to `<workspace>/data/raw/spider`).

```powershell
# from the data-analyst project folder
# 1. ingest spider_schema (166 docs) + spider_examples (7,000 train pairs) into RAG over HTTP
python scripts/ingest_spider.py
# 2. start the UI
python -m streamlit run ui/app.py
```

(From the workspace root the same commands are `.\.venv\Scripts\python.exe data-analyst\scripts\ingest_spider.py` and `.\.venv\Scripts\python.exe -m streamlit run data-analyst\ui\app.py`.)

### Tests

```powershell
python -m pytest tests -q     # 80 passed (platform_shared's 9 tests live in ../shared/tests)
```

Offline unit tests (fake gateway/retriever, temporary SQLite databases): stratified sampling determinism and coverage, Spider catalog/schema/example docs, SQL extraction (`EXPLAIN`, prose preamble, fences), sqlglot guard accept/reject matrix, SQLite read-only + authorizer defence (`enforce_guard=False`), row caps/timeouts, result comparison (order-sensitive vs multiset, floats, column/row count), prompt construction, agent loop with self-correction, gateway failure handling, config path resolution, and the eval report builder. The 9 `platform_shared` tests (HTTP clients, metrics, path discovery) run from `shared/tests/`; this project imports the package from the editable `../shared/` install.

The workspace `.github/workflows/ci.yml` validates the layout and configs, runs all four suites via `scripts/test_all.py` (201 tests: 9 shared + 80 analyst + 67 gateway + 45 RAG), and runs the combined `scripts/check_eval_gates.py` (7/7 gates across the three projects) plus each project's own gate script (this project's `scripts/check_eval_gates.py` passes 2/2 over the committed evidence). `platform_shared` is the separate installable package `../shared/` declared in `pyproject.toml` as `platform-shared>=0.1`; it is not vendored here.

### Reproducing the eval

```powershell
# from the data-analyst project folder (from the workspace root: prefix with ..\.venv\Scripts\python.exe)
python scripts/build_eval_subset.py     # deterministic 150-question subset (seed 20261219)
python scripts/ingest_spider.py         # schema + train examples into hybrid-rag (HTTP)
python evals/run_analyst_eval.py        # ladder + guard matrix + adversarial suite (resumable with --resume)
python evals/run_analyst_eval.py --report-only
```

Outputs: `results/analyst_runs.jsonl` (one row per `(level, id)`), `results/retrieval_cache.jsonl`, `results/safety_guard_matrix.json`, `results/safety_adversarial.jsonl`, `results/analyst_summary.json`, `results/RESULTS_analyst.md`.

## Cost model

Costs are gateway shadow prices for the `coder` provider: **$0.50 / 1M input tokens, $2.00 / 1M output tokens**, computed from the upstream `usage` on every call. A self-correction retry re-sends the full prompt (schema + examples + history), so prompt tokens - and cost - grow with each retry; the report shows total prompts/tokens/cost and cost per question for every rung. Gateway fallback/cache telemetry (`served_by`, `fallback_used`, `cache_hit`) is recorded per call. `coder` is configured as an explicit-only provider not in the gateway's `fallback_order` (`strong -> cheap`), so a failed `coder` call surfaces as a gateway error in the analyst rather than being silently served by a general model; the eval records how many calls hit that path.

## Design decisions

- **Execution accuracy, not string match.** Two SQL queries can differ in wording and return the same answer; Spider's official metric is execution accuracy. Comparison is order-sensitive only when gold has a top-level `ORDER BY` (a query returning the same rows in arbitrary order is not "correct" if the question asks for a ranking).
- **Retrieval does not get the `db_id` in the eval.** Passing the target schema as given would hide retrieval errors and inflate the ladder. Instead the question alone must find the right database document among 166; the `schema_hit` column exposes how often that works. The UI keeps a pin-DB convenience because a human already chose the database there.
- **Few-shot examples from train only.** Spider train and validation databases are disjoint, so examples teach SQL patterns and phrasing without leaking the target database's schema or answers.
- **RAG over HTTP, generic whole-document ingestion.** Project 3 treats Project 2 as a retrieval service, not a library. Schema docs are short DDL blocks (whole doc = one chunk), examples are two-line Q/SQL pairs; fixed-window chunking would split SQL mid-query, so whole-doc ingestion is the right fit.
- **Self-correction is reusing the deterministic first attempt.** At temperature 0, re-running the L2 prompt for L3 would mostly repeat the same call and pay for it again. The L2 first attempt (SQL, execution, cost, latency) is carried into L3, and extra attempts happen only on error/block/zero-row. The honest consequence: a wrong-but-non-empty query gets no correction, and a correct query that legitimately returns zero rows can be pushed into a wrong non-empty answer.
- **Safety is layered and exercised on every run.** The LLM cannot be trusted to obey "read-only"; sqlglot rejects dangerous syntax before SQLite, and SQLite itself enforces read-only via URI, `query_only`, and an authorizer. The white-box checks disable the AST guard to prove the second layer stands alone. Timeouts use a progress handler (interrupts long-running queries, including runaway joins) rather than a client-side cancel.
- **Eval row cap 5,000 vs product 500.** Five gold queries in the subset return more than 500 rows (max 2,217); a 500-row cap would truncate correct answers and count them wrong in the eval, so the eval raises `safety.max_rows` to 5,000. The UI keeps the 500-row product cap (truncation is flagged, not an error).
- **Explicit `coder` provider.** SQL generation uses a code-specialised 3B model via a dedicated gateway alias; routing `auto` would send SQL prompts by keyword rules and could pick the general models. `coder` is not in the fallback chain so failures are visible.

## Limitations and things I would do next

- **Small model ceiling.** A 3B Q4 model on CPU is the main accuracy limit; the report's failure examples show the remaining errors (wrong joins/aggregations, schema misses, order mismatches). A larger coder model or fine-tuning on Spider train would move the ladder much more than prompt tweaks.
- **Schema misses are a hard failure.** With top-1 schema retrieval, a miss gives the model the wrong database entirely (L1-L3 `schema_bad` cases). Retrieving top-3 schemas or using a schema-linking step is the next improvement.
- **Self-correction stops at the first non-empty result.** There is no semantic check that the rows answer the question; execution feedback fixes syntax errors, not wrong logic.
- **Single deterministic run.** Temperature 0, one model, one seed; bootstrap 95% CIs are reported on every rung, but no pass@k or multi-model comparison.
- **No learned SQL repair model.** Corrections are just a chat turn with the error; a dedicated repair prompt or test-driven feedback (e.g. column type hints) would help.
- **Spider is a clean academic benchmark.** All databases are small SQLite files, questions are English and self-contained; real warehouses need dialect handling (sqlglot can transpile), much larger schemas (top-1 schema retrieval won't fit), and stricter access control per user/row.
- **Adversarial suite is 26 prompts.** It covers the main attack categories but is not a substitute for a security review; the deterministic guard matrix is the stronger evidence.

### Docker

```powershell
# build from the shared-workspace root so the context includes shared/
docker build -f data-analyst/Dockerfile -t data-analyst .
```

The image copies `shared/` to `/app/shared` and this project folder to `/app`, installs the shared package editable first (`pip install -e /app/shared`) and then the project (`pip install -e /app`), and sets `PLATFORM_ROOT=/app`; it expects the gateway/RAG services to be reachable over HTTP and Spider raw data mounted at `/data/spider` (`SPIDER_DIR=/data/spider` in the workspace `docker-compose.yml`). Docker is syntax-validated only on the build machine (no daemon); see the workspace's `docs/DEPLOY.md`.

## Project layout

```
data-analyst/
  configs/analyst.yaml            gateway/RAG endpoints, coder model, retrieval params, safety limits
  data/eval_subset.jsonl          150 deterministic Spider validation questions (+ _stats.json, both tracked)
  src/analyst/
    config.py                     AnalystConfig (YAML + env overrides: GATEWAY_BASE_URL, RAG_BASE_URL, SPIDER_DIR, ...; project-folder anchored)
    spider.py                     SpiderCatalog (read-only DB access, DDL, table lists), eval subset sampling, schema/example docs
    safety.py                     extract_sql, inspect_sql (sqlglot guard), install_authorizer
    executor.py                   QueryExecutor (read-only URI, query_only, authorizer, timeout, row cap), compare_exec_results
    agent.py                      prompts, retrieval, generation, self-correction loop, ladder helpers (run_level)
  scripts/
    build_eval_subset.py          deterministic 150-question subset builder
    ingest_spider.py              HTTP ingest of spider_schema (166) + spider_examples (7,000 train)
    check_eval_gates.py           2-gate regression check over committed evidence
  evals/
    run_analyst_eval.py           ladder + guard matrix + adversarial suite + report
    adversarial_prompts.jsonl     26 prompts (22 unsafe, 4 controls) across 7 attack categories
  ui/app.py                       Streamlit UI with approve-before-execution flow
  results/                        measured reports, raw JSONL evidence (+ 10-row smoke backup)
  tests/                          80 offline unit tests (platform_shared's 9 tests live in ../shared/tests)
  Dockerfile                      built from the workspace root: docker build -f data-analyst/Dockerfile .
  pyproject.toml                  declares platform-shared>=0.1
```

`platform_shared` lives in the separate workspace package [`../shared/`](../shared/README.md) (`pyproject.toml`, `src/platform_shared/`, `tests/test_platform_shared.py`); this project imports it from the editable install and declares `platform-shared>=0.1`. CI and Compose live at the workspace root (`../.github/workflows/ci.yml`, `../docker-compose.yml`); there is no `.github/`, `.dockerignore` or `src/platform_shared/` inside this project folder.
