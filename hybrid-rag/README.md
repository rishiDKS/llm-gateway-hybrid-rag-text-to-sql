# Hybrid RAG

A retrieval-augmented QA service over the Kubernetes **Concepts** documentation. It combines **BM25** and **dense** retrieval with **Reciprocal Rank Fusion (k=60)**, a **cross-encoder reranker**, optional **multi-query rewriting**, and generates **cited answers that refuse when the sources do not answer the question**. Everything is measured against a 120-question hand-authored golden set: retrieval ablations for two chunking strategies, citation accuracy, an LLM-as-judge faithfulness score calibrated on 30 manually reviewed answers (Cohen's kappa), and refusal accuracy.

The service also exposes generic HTTP ingestion (`POST /v1/collections/{name}/ingest`) used by Project 3 (`data-analyst`) to store Spider schemas (`166` docs) and train-only few-shot examples (`7,000` docs) without importing any code from this project folder. All LLM calls (rewrite, answer, judge) go through Project 1 (`llm-gateway`) over HTTP. In this `shared-workspace/` layout the three projects are folders in one workspace Git repository and import `platform_shared` from the separate installable package at [`../shared/`](../shared/README.md) (declared as `platform-shared>=0.1` in this project's `pyproject.toml`); no copy of `platform_shared` lives inside this folder.

---

## Architecture

```mermaid
flowchart LR
    Q["Question"] --> RW{"rewrite?<br/>(opt-in)"}
    RW -->|"no"| RET
    RW -->|"hybrid_rerank_rewrite"| GW1["llm-gateway · cheap<br/>2 alternative queries"]
    GW1 --> RET

    subgraph RAG["hybrid-rag (FastAPI, one process)"]
        direction TB
        RET["Retrieval per query"] --> BM["BM25 (rank_bm25, Okapi)"]
        RET --> DE["Dense: bge-small-en-v1.5<br/>cosine over 384-d vectors"]
        BM --> RRF["RRF fusion k=60"]
        DE --> RRF
        RRF -->|"multi-query: fuse per-query lists"| RRF2["RRF across variants"]
        RRF --> RR["Cross-encoder rerank<br/>ms-marco-MiniLM-L-6-v2<br/>top-20 → top-k"]
        RRF2 --> RR
        RR --> ANS["Cited answer prompt<br/>sources [S1]..[Sk]"]
    end

    ANS --> GW2["llm-gateway · strong<br/>Qwen2.5-3B-Instruct"]
    GW2 --> PARSE["Parse [S#] citations +<br/>INSUFFICIENT_CONTEXT refusal"]
    PARSE --> OUT["answer · citations · invalid ids<br/>sources · gateway meta · latency"]

    subgraph IDX["Offline index build (data/index)"]
        CORP["169 K8s concept pages<br/>pinned commit · CC BY 4.0"] --> CH["structure chunks: 2,307<br/>fixed chunks: 1,924"]
        CH --> EMB["bge-small embeddings<br/>+ BM25 index in memory"]
    end
    IDX -.-> RET
```

### Request lifecycle

1. **Retrieve** (`POST /v1/retrieve` or the first step of `/v1/answer`). Modes: `bm25`, `dense`, `hybrid`, `hybrid_rerank` (default), `hybrid_rerank_rewrite`. Candidate depth `candidate_k=30` per retriever, `rrf_k=60`, top `rerank_k=20` passages scored by the cross-encoder, top `top_k` returned (default 5 for retrieve, 4 for answers).
2. **Rewrite** (only when requested: `mode=hybrid_rerank_rewrite` or `rewrite=true`). The gateway's `cheap` provider (Qwen2.5-1.5B-Instruct, `response_format=json_object`) writes 2 alternative queries. Each query gets its own BM25+dense candidate list; the lists are fused with RRF; the reranker scores the fused top-20 against the **original** question. If the rewrite call fails, the original query alone is used and the failure is recorded in `rewrite_info` - rewriting can never take down retrieval.
3. **Answer** (`POST /v1/answer`). The top-k chunks are numbered `[S1]`..`[Sk]` with title + section path. The answer prompt (strong provider, `temperature=0`, `max_tokens=180`, max 3 sentences):
   - uses only the numbered sources, no outside knowledge;
   - cites every factual sentence with `[S#]`;
   - replies **exactly `INSUFFICIENT_CONTEXT`** when the sources do not contain enough information.
   - **One-shot citation repair:** if the model answers without any valid `[S#]` citation, `RagService.answer` re-prompts it once (temperature 0, same numbered sources, rejected draft + stricter citation/strict-refusal instructions). The attempt is recorded in `citation_repair` and its cost, tokens and latency are folded into the gateway totals; if the retry fails or is still uncited, the first answer is kept as-is.
4. **Parse and verify** (`rag/answer.py`). Citations are extracted with `\[S(\d+)\]`; out-of-range ids are kept separately in `invalid_citation_ids` instead of being silently dropped; duplicate citations are de-duplicated. A response is a **refusal** when it contains `INSUFFICIENT_CONTEXT` (or a small set of equivalent refusal phrases the model produces, e.g. "I don't know based on the provided documentation"). Refusals return a canonical refusal text and no citations. Each returned citation carries the chunk `id`, `doc_id`, `title`, `section`, exact `text` and `url`, so a reader can verify every claim.
5. **Judge** (`POST /v1/judge`, used by the eval). Answer refusals are scored by **rule** (`faithful=true, refused=true`, no LLM call, zero cost) because there are no cited claims to check. Every answered item gets one strong-model judge call that grades the answer against its **cited** sources only (`response_format=json_object`, `max_tokens=220`) and returns `{faithful, refused, reason}`. JSON is parsed directly or from a fence/brace; if the JSON is truncated, the explicit booleans are recovered by regex and the verdict is flagged `parsed_fallback`.

### Chunking strategies

Both strategies clean the Markdown first (Hugo front matter, `{{<% ... %>}}` shortcodes, site notices, excess whitespace) and share the same tokenizer (`tiktoken` cl100k, used only for sizing).

| Strategy | Collection | Rule | Chunks | Avg tokens |
|---|---|---|---|---|
| `structure` | `k8s_docs` | split along Markdown headings (outside code fences), build an H1 -> H2 -> H3 section path for every chunk, merge small consecutive sections up to ~380 tokens, hard-split only sections longer than 480 tokens with 60-token overlap | 2,307 | 228.1 |
| `fixed` | `k8s_docs_fixed` | sliding token windows of 320 tokens with 64-token overlap, ignoring document structure | 1,924 | 308.7 |

Structure chunks carry `title`, `section` (heading path), `doc_id`, `url`, `chunk_index` and `n_tokens`; answers and the UI print the section path and link to the pinned GitHub source line range. The `fixed` collection exists to make the chunking choice an empirical question rather than an assertion.

### Corpus and golden set

- **Corpus:** 169 pages under `content/en/docs/concepts/` of `kubernetes/website` at commit `11d429727d28a840af686364573c5fee0f3f3b9c` (~2.3 MB), fetched by `scripts/fetch_corpus.py` with a SHA-256 manifest (`data/corpus/manifest.json`) and CC BY 4.0 attribution. Pinning the commit makes the corpus reproducible and lets every evidence quote be verified verbatim.
- **Golden set:** `evals/golden_set.jsonl`, **120 hand-authored questions**:
  - 42 **exact** questions phrased close to the documentation wording;
  - 60 **paraphrase** questions that describe the same fact in different words (e.g. "How does a kubelet normally register its Node with the API server?" for the Node registration page);
  - 18 **unanswerable** questions: 8 off-topic (PostgreSQL, Kafka), 4 about operations covered elsewhere (e.g. `etcdctl snapshot restore`), 4 about absent/hosted-service features or pricing (EKS/GKE hourly price, LDAP annotation for Kubernetes Dashboard), 2 other hosted-service specifics.
  - Answerable items span 71 distinct documents and 38 categories; each has `gold_doc_ids`, a `reference_answer` and one or more **evidence quotes** copied from the gold document. `evals/validate_golden.py` fails if any quote is not found verbatim (whitespace-normalised) in the cleaned corpus, if a gold doc is missing, or if the 42/60/18 split changes.
- **Metric definitions:** retrieval metrics are document-level - a hit is credited when its `doc_id` is one of the question's `gold_doc_ids`. `evidence@5` is stricter: at least one of the top-5 chunk texts contains the verified evidence quote verbatim. Retrieval metrics cover the 102 answerable questions; refusals are evaluated on the 18 unanswerable ones.

---

## Measured results

All results are from scripts in `evals/` run on this machine (CPU-only laptop, 16 logical cores, 16 GB RAM, `llama.cpp` on 8 threads). Raw evidence: `results/retrieval_runs.jsonl` (918 rows), `results/answer_runs.jsonl`, `results/answer_judge.jsonl`, summaries in `results/*_summary.json`.

### 1. Retrieval ablation (structure-aware collection, 102 answerable questions)

| Configuration | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | evidence@5 | Mean latency (ms) | p95 latency (ms) | Avg gateway cost |
|---|---|---|---|---|---|---|---|---|
| BM25 | 97.1% | 97.1% | 0.874 | 0.899 | 79.4% | 10.1 | 16.1 | $0.000000 |
| Dense (bge-small) | 98.0% | 98.0% | 0.893 | 0.915 | 84.3% | 49.4 | 78.8 | $0.000000 |
| Hybrid RRF (k=60) | 97.1% | 98.0% | 0.907 | 0.926 | 89.2% | 85.9 | 107.8 | $0.000000 |
| Hybrid + rerank | 98.0% | 99.0% | 0.936 | 0.950 | 95.1% | 3367.9 | 4398.6 | $0.000000 |
| Hybrid + rerank + rewrite | 98.0% | 99.0% | 0.936 | 0.950 | 95.1% | 5209.9 | 8782.2 | $0.000046 |

95% bootstrap CIs (2000 resamples, n=102): BM25 nDCG@10 [0.855, 0.939], dense [0.874, 0.954], hybrid [0.890, 0.960], rerank [0.916, 0.979].

What the table says and does not say:

- **Reranking is the biggest single win for evidence quality**: evidence@5 goes 79.4% (BM25) -> 89.2% (hybrid) -> 95.1% (hybrid+rerank), and nDCG@10 0.926 -> 0.950. It costs ~3.3 s per query on CPU because the cross-encoder scores 20 passages on 8 CPU threads; dense + BM25 together are ~86 ms. Recall@5 was already 97-98% for every single retriever, so the headroom is in *ranking* and *which chunk* is surfaced, not in finding the right document.
- **Hybrid RRF beats either retriever alone on ranking** (nDCG 0.926 vs 0.915 dense / 0.899 BM25) while its Recall@5 (97.1%) is one question below dense (98.0%). BM25 is strongest on exact wording (exact nDCG 0.947 vs dense 0.927); dense is stronger on paraphrases (paraphrase nDCG 0.907 vs BM25 0.866), which is the expected complementarity and the reason to fuse them.
- **CIs overlap between adjacent rows** at n=102; the differences are consistent in direction (rerank > hybrid > dense > BM25 on nDCG and evidence@5) but should not be read as statistically decisive between neighbouring methods.
- **Query rewriting did not change the aggregate metrics.** It changed the top-10 chunk order for 63/102 questions and the top-5 for 23/102, yet the same gold documents ended up in the top-5/top-10. Rewrite non-empty rate was 99.0% (1 error, recorded). Cost per query is tiny ($0.000046 shadow, cheap model) but latency more than doubles (5.2 s vs 3.4 s: one extra cheap-model call plus three embeddings and three retriever passes, then one rerank). At n=102 the fixed eval cannot distinguish rewrites that help from rewrites that do not; it is **not** a general claim that rewriting never helps - it did not help *this* golden set, whose paraphrases were already retrievable by dense search. Default answers therefore use `hybrid_rerank` (no rewrite); rewrite stays available as an opt-in mode.

### 2. Chunking comparison (structure-aware vs fixed windows)

| Configuration | Collection | Recall@5 | nDCG@10 | evidence@5 | Mean latency (ms) | p95 latency (ms) |
|---|---|---|---|---|---|---|
| BM25 | structure-aware | 97.1% | 0.899 | 79.4% | 10.1 | 16.1 |
| BM25 | fixed-window | 97.1% | 0.908 | 77.5% | 10.5 | 15.2 |
| Dense | structure-aware | 98.0% | 0.915 | 84.3% | 49.4 | 78.8 |
| Dense | fixed-window | 96.1% | 0.908 | 86.3% | 42.5 | 49.2 |
| Hybrid RRF | structure-aware | 97.1% | 0.926 | 89.2% | 85.9 | 107.8 |
| Hybrid RRF | fixed-window | 97.1% | 0.935 | 91.2% | 58.6 | 70.9 |
| Hybrid + rerank | structure-aware | 98.0% | 0.950 | 95.1% | 3367.9 | 4398.6 |
| Hybrid + rerank | fixed-window | 99.0% | 0.925 | 89.2% | 1562.6 | 1864.1 |

Honest reading: **the choice is not clear-cut on ranking metrics.** Fixed windows score slightly higher on nDCG for hybrid-without-rerank (0.935 vs 0.926) and on recall@5 for reranked retrieval (99.0% vs 98.0%). Their rerank latency also measured lower (1.56 s vs 3.37 s) even though fixed chunks are longer on average (309 vs 228 tokens, so the reranker actually saw more text) - on a shared CPU laptop that gap is run-to-run contention, not a property of the chunking, so do not read the latency columns as a chunking win. Structure-aware chunks win on the metric that matters most for grounded answers after reranking: **evidence@5 95.1% vs 89.2%** and nDCG@10 0.950 vs 0.925, because a chunk bounded by a heading keeps the exact sentence and its section context in one piece instead of splitting it across an arbitrary window boundary. Structure-aware chunks also carry the heading path (`section`) that citations display and keep code blocks intact, which is why they are the default collection. Fixed-window retrieval is kept as an ablation, not the default.

### 3. Answer quality, citations and refusals (v2 after remediation)

Setup: 120 questions over `k8s_docs`, retrieval `hybrid_rerank` top_k=4, answer model `strong` and judge model `strong` through the gateway (shadow prices), `max_tokens=180` for answers. The first run (v1) exposed three problems: 24/102 answerable answers had no valid `[S#]` citation, 4/120 judge calls returned unparseable output, and refusals were being marked unfaithful by the judge prompt. v2 fixed those in the prompt/generation/judge code and re-ran only the 25 uncited rows, then re-judged all 120 rows. Both iterations are shown because the improvement is part of the result.

| Metric | v1 (archived) | v2 (current) | Notes |
|---|---|---|---|
| Answer rate (answerable) | 100.0% (102/102) | 99.0% (101/102) | v2: q054 became a refusal after repair |
| Refusal accuracy (unanswerable) | 83.3% (15/18) | 83.3% (15/18) | q059, q060, q081 still answered |
| Citation rate (answered answerable) | 76.5% (78/102) | **98.0% (99/101)** | at least one in-range `[S#]` |
| Citation evidence hit | 62.7% (64/102), CI [53.9, 71.6] | **81.2% (82/101)**, CI [74.3, 89.1] | cited chunk contains the verified evidence quote |
| Cited source is a gold doc | 70.6% (72/102), CI [61.8, 78.5] | **91.1% (92/101)**, CI [85.2, 96.0] | at least one citation from the gold document(s) |
| Invalid citation IDs | 0 | 0 | `[S#]` pointing at a source that was not shown |
| Judge faithful, answered answerable | 52.9% (54/102) | **95.0% (96/101)** | every factual claim supported by cited sources |
| Judge faithful, all answered | 52.4% (55/105) | 93.3% (97/104) | adds the 3 accidental answers to unanswerable questions |
| Judge faithful, all graded | 45.8% (55/120) | 94.2% (113/120) | refusals count as faithful (rule-scored) |
| Judge parse errors / fallback parses | 4 / 0 | **0 / 0** | v2 JSON mode + robust parser |
| Manual review agreement | - | 80.0% (24/30), kappa **0.280** | 30-item stratified sample, judge vs reviewer |
| Decision accuracy (all 120) | 97.5% | 96.7% | answered answerable + refused unanswerable |

Breakdown (v2): exact 42/42 answered, citation 97.6% (41/42), evidence hit 73.8% (31/42), gold-doc 90.5% (38/42), judge faithful 92.9% (39/42). Paraphrase 59/60 answered (q054 refused), citation 98.3% (58/59), evidence hit 86.4% (51/59), gold-doc 91.5% (54/59), judge faithful 96.6% (57/59). Unanswerable 15/18 refused; of the 3 answered, one is judge-faithful (q059, a Redis example from the docs) and two are unfaithful (q060 "S6 [S1]", q081 "[S2]"). Mean citations per answered answerable item: 1.84.

**What changed in v2 (and what was actually re-run).** This was a *targeted repair*, not a clean end-to-end re-run: 25 rows that v1 left answered without a valid citation (24 answerable + the answered unanswerable q060) were regenerated with the strengthened citation instruction (`ANSWER_SYSTEM` rule: every sentence ends with at least one `[S#]`) and a one-shot citation-repair retry. Of those 25, **13 produced valid citations on the first attempt**; the remaining **12** were re-prompted once with the same sources plus their uncited draft, and **9 produced valid citations, 1 became a refusal (q054) and 2 stayed uncited (q004, q012)**. The other 95 rows keep their v1 outputs. All 120 rows were then freshly judged under the v2 rubric (few-shot JSON judge, `max_tokens=220`, regex fallback, refusals scored by rule with zero judge cost). So the v2 set mixes 95 v1-prompt answers with 25 v2-prompt answers; the aggregate movement is real on these rows, but it is not a clean A/B of one prompt on all 120 and should be reproduced with a fresh full run before quoting as a stable prompt result.

**Judge and manual review.** In v2 the judge returned valid JSON for every one of the 104 LLM-judged answered rows (0 parse errors, 0 fallback parses); the 16 answer refusals were scored by deterministic rule (`faithful=true, refused=true, method="rule"`, cost $0). Judge cost was $0.1983 total ($0.001653/question), evaluation overhead rather than serving cost. The reviewer (the authoring AI agent, disclosed in `evals/manual_faithfulness_labels.jsonl`; not an independent human expert) labeled a stratified 30-item pack (12 exact, 13 paraphrase, 1 paraphrase refusal, 3 unanswerable refusals, 1 answered unanswerable): **25 faithful / 5 unfaithful**, and the judge gave 25/5 on the same items. Raw agreement was **24/30 = 80.0%**, but Cohen's kappa is only **0.280** ("fair") because chance agreement with a 25:5 split is already ~70%. All six disagreements are informative:

- Judge too lenient (human unfaithful): q006 (adds that S2 shows chaining "including this specific selector", which S2 does not show), q016 (adds node-health monitoring / Ready condition / evictions not in the cited chunks), q025 (claims `periodSeconds` defaults to 10s while the cited chunk only covers `initialDelaySeconds` and a sample manifest).
- Judge too strict (human faithful): q024 (answer is right; judge misread the `backoffLimitPerIndex` exception), q063 (S2 states the 100-endpoint default verbatim; judge said no information), q094 (S3 states the `IfNotPresent` default verbatim; judge said not stated).

**Remaining failures and error analysis.** q004 and q012 still answer without a valid citation: q004 emits `[kube-public]` (a namespace name masquerading as a citation) and q012 emits a markdown link `(S1 S2)` plus a truncated sentence ("must be a valid [DNS subdomain name](S1 S2)"). q054 is the cost of repair: its first draft was a correct uncited WaitForFirstConsumer answer, and the stricter repair turn replaced it with `INSUFFICIENT_CONTEXT`. Three unanswerable questions still get answered: q059 (a general Redis port question answered from a Kubernetes Redis example; faithful to the cited page but not a real answer to the question - a reminder that faithfulness is judged against cited sources, not correctness), q060 (garbled "S6 [S1]") and q081 (only "[S2]"). Five answerable rows were judged unfaithful: q004/q012 (uncited) and q024/q063/q094 (judge false negatives confirmed by the manual review). Citation evidence-hit is a stricter retrieval check than correctness - a correct answer can cite another chunk of the right document and still miss the specific evidence quote (19 such rows), which is why evidence@5 95.1% from retrieval does not translate one-to-one into answer evidence hit 81.2%.

Latency and cost (v2, measured on this CPU laptop): end-to-end answer mean **21.58 s**, p50 18.71 s, p95 39.61 s; retrieval 1.57 s; answer LLM 20.46 s (the 25 repaired rows include longer outputs and second repair calls - q078 took 70.6 s); judge 8.08 s mean (grading overhead). Answer path cost was **$0.003092/query** ($0.3711 total; v1 $0.3301) with 0 fallbacks and 0 cache hits; the 25 re-run rows cost $0.1140 in v2 vs $0.0730 in v1, including $0.0397 for the 12 repair calls. Judge cost $0.1983; combined pipeline $0.5694. Gateway providers: strong 120/120.

Honest caveats: (1) mixed-prompt targeted repair described above; (2) the judge is the same Qwen2.5-3B family as the answerer and sees only cited sources, so self-preference and "well-cited but wrong" answers are possible; (3) manual labels were authored by an AI agent on 30 items - kappa 0.280 is the honest reliability number and the sample is small; (4) CPU latency is a single shared-laptop run, not a latency SLA; (5) the q054 regression shows the citation-repair prompt is not free - a fresh full run and a repair prompt that preserves a correct uncited draft are the next steps.

---

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | service status, collections with chunk counts/strategies, models, gateway base URL (key never returned) |
| GET | `/v1/collections` | collection names + metadata |
| POST | `/v1/retrieve` | `{query, collection?, mode?, top_k?, candidate_k?, rerank_k?, rewrite?, filters?}` -> hits with chunk text, doc_id, title, section, url, scores, latency breakdown |
| POST | `/v1/answer` | `{query, collection?, mode?, top_k?, rewrite?, model?, max_tokens?}` -> answer, refused flag, citations, invalid_citation_ids, sources, gateway metadata, cost, latencies |
| POST | `/v1/judge` | `{query, answer_record, model?}` -> `{faithful, refused, reason}` |
| POST | `/v1/collections/{name}/ingest` | `{documents:[{id?,title?,text,...}], strategy: fixed\|whole, window_tokens?, overlap_tokens?, source?}` -> replaces the collection atomically |

`filters` supports exact-match predicates on chunk metadata (e.g. `{"doc_id": "workloads__pods__pod-lifecycle"}`). `strategy=whole` stores each document as a single chunk (used for Spider schema/example docs); `strategy=fixed` splits plain documents into overlapping token windows. Collection names are validated (`[A-Za-z0-9][A-Za-z0-9_-]{0,63}`) and path separators are rejected.

Errors use `{"error": {"message": ...}}`: `400` for validation errors (unknown mode, empty query, rewrite with a non-rerank mode), `404` for unknown collection, `422` for pydantic validation.

## Quickstart

From the `hybrid-rag/` project folder with the shared package and this project installed editable (`pip install -e ../shared && pip install -e .`; the workspace's `..\.venv` already has both), the gateway running on `:8001`, and the pinned corpus at `data/corpus/` (committed in this workspace repository):

```powershell
$env:HF_HOME = "E:\OpenCodeData\vendor\hf"       # optional, wherever the HF cache lives
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
python -m rag.cli serve --port 8002
```

(From the workspace root run `.\.venv\Scripts\python.exe -m rag.cli serve --port 8002`.)

```powershell
curl.exe -s http://127.0.0.1:8002/health
curl.exe -s http://127.0.0.1:8002/v1/retrieve -H "Content-Type: application/json" `
  -d '{\"query\":\"What happens to a Pod in the Pending phase?\",\"mode\":\"hybrid_rerank\",\"top_k\":4}'
curl.exe -s http://127.0.0.1:8002/v1/answer -H "Content-Type: application/json" `
  -d '{\"query\":\"What happens to a Pod in the Pending phase?\"}'
```

Rebuild indexes (e.g. after changing chunking config; loads/downloads the embedding + reranker weights through the HF cache):

```powershell
python -m rag.cli build-index --strategies structure fixed
```

`data/corpus/` (169 pinned K8s pages + manifest) is committed; `data/index/` is generated and gitignored. At the workspace root `scripts/bootstrap.py` installs `shared/` and the three projects editable, downloads the HF models and builds both K8s indexes. Spider collections for Project 3 are ingested over HTTP by `data-analyst/scripts/ingest_spider.py`; they live alongside the K8s collections under `hybrid-rag/data/index/`.

### Tests

```powershell
python -m pytest tests -q     # 45 passed (platform_shared's 9 tests live in ../shared/tests)
python evals/validate_golden.py
```

Unit tests use fake embedders/rerankers/LLM clients and a temporary index - no network, no model downloads. They cover: front-matter/shortcode stripping, structure chunking (heading paths, long-section split cap, headings inside code fences), fixed-window chunking, golden-set schema/distribution and tamper detection, RRF fusion, all retrieval modes, API routes, ingest strategies, answer/rewrite/judge parsing, refusal detection, citation id mapping, config path resolution, and gateway failure paths. The 9 `platform_shared` tests (HTTP clients, metrics, path discovery) run from `shared/tests/`; this project imports the package from the editable `../shared/` install.

The workspace `.github/workflows/ci.yml` validates the layout and configs + golden set, runs all four suites via `scripts/test_all.py` (201 tests: 9 shared + 45 RAG + 67 gateway + 80 analyst), and runs the combined `scripts/check_eval_gates.py` (7/7 gates across the three projects) plus each project's own gate script (this project's `scripts/check_eval_gates.py` passes 2/2 over the committed evidence). `platform_shared` is the separate installable package `../shared/` declared in `pyproject.toml` as `platform-shared>=0.1`; it is not vendored here.

### Docker

```powershell
# build from the shared-workspace root so the context includes shared/
docker build -f hybrid-rag/Dockerfile -t hybrid-rag .
```

The image copies `shared/` to `/app/shared` and this project folder to `/app`, installs the shared package editable first (`pip install -e /app/shared`) and then the project (`pip install -e /app`); mount the corpus at `/app/data/corpus` (read-only) and indexes at `/app/data/index` (writable, so Spider ingest works), or override `RAG_CORPUS_DIR` / `RAG_INDEX_DIR`. The HF cache lives under `/data/hf` in the workspace `docker-compose.yml`. See the workspace's `docs/DEPLOY.md`; Docker is syntax-validated only on the build machine (no daemon).

### Reproducing the evals

```powershell
# from the hybrid-rag project folder (from the workspace root: prefix with ..\.venv\Scripts\python.exe)
# retrieval ablation (needs gateway :8001 for the rewrite mode)
python evals/run_retrieval_eval.py
# answers + judge (long on CPU: 120 generations + judge calls on the 3B model, ~35 min)
python evals/run_answer_eval.py
# targeted iteration: archive the previous run and re-generate only answered rows lacking a
# valid citation (with citation repair), then re-judge every row; --rejudge re-scores only
python evals/run_answer_eval.py --repair-missing
python evals/run_answer_eval.py --rejudge
# manual review pack -> author evals/manual_faithfulness_labels.jsonl -> rebuild report + kappa
python evals/prepare_manual_review.py
python evals/run_answer_eval.py --report-only
```

Reports written: `results/RESULTS_retrieval.md`, `results/RESULTS_answer.md`, `results/answer_summary.json`, `results/retrieval_summary.json`.

---

## Design decisions

- **Two retrievers, one fusion point.** BM25 wins exact terminology ("kube-proxy", "PodDisruptionBudget"), dense wins paraphrases ("register its Node with the API server"). RRF with k=60 combines rank positions without score calibration and is robust to one retriever scoring badly. The measured per-type split (exact vs paraphrase) confirmed the complementarity.
- **Rerank, because recall was already saturated.** Recall@5 was 97-98% for every retriever; a cross-encoder adds ~9 pp evidence@5 on top of hybrid retrieval. It is the most expensive component (~3.3 s CPU) and is exposed as a mode rather than mandatory, so latency-constrained callers can use `hybrid` at 86 ms and lose ~6 pp evidence@5.
- **Structure-aware chunks as the default.** They preserve heading context, keep code fences intact, provide the `section` path shown in citations, and produce the best reranked evidence@5 (95.1% vs 89.2% fixed). The fixed strategy is still built and measured so the trade-off is documented rather than assumed.
- **Grounded refusal is a prompt contract plus a parser.** The prompt demands the literal token `INSUFFICIENT_CONTEXT`; the parser recognises that token and a short list of equivalent refusal phrasings, returns a canonical refusal with no citations, and never "repairs" a refusal into an answer. Refusals are graded both ways: unanswerable questions should be refused, answerable questions should not.
- **Citations are chunk ids, validated after generation.** The model can only cite `[S#]` for sources that were shown; invalid ids are counted and reported (`invalid_citation_ids`) instead of silently mapped. Every citation ships the full chunk text so the claim can be checked without re-running retrieval.
- **Judge grades against cited sources only.** Faithfulness asks "is every claim supported by the sources this answer cites", not "is the answer correct against the reference". That keeps the judge independent of gold answers and is the standard RAG faithfulness definition; the citation evidence-hit metric and the manual review counter the obvious loophole (citing an irrelevant source).
- **Citations are requested in the prompt, validated after parsing, and repaired at most once.** The v2 answer prompt tells the model to end every sentence with at least one `[S#]` (it does not always comply: many answers put citations at the start or end of a multi-sentence answer). If the parsed first draft has no valid citation, one repair call is made with the same sources and the prior draft. The second parsed draft is adopted as final even if it is still uncited or becomes a refusal (as q054 did), so the retry is not silently cherry-picked. Costs and tokens from both calls are included in the answer cost.
- **Refusals are rule-scored, not judged by an LLM.** Once the parser has classified an output as a configured refusal, calling a judge to ask whether the refusal is "faithful" adds cost and noise; the rubric defines a refusal as faithful, so it is scored deterministically at zero cost and never counted in the judge's LLM verdicts.
- **Iterations are disclosed, not hidden.** The v2 answer run is a targeted repair of 25 uncited rows (95 kept) with a fresh judge pass, not a clean re-run. Both v1 and v2 artifacts are kept (`results/archive/`), and the mixed-prompt caveat is stated wherever v2 numbers are quoted.
- **Rewrite is opt-in and fail-open.** Query rewriting is useful only if it changes results for the better; the eval shows it did not improve aggregate metrics on this set, so it is off by default. A rewrite failure falls back to the original query.
- **Generic `whole` ingestion for Project 3.** The Spider collections are small documents (a DB DDL, a question/SQL pair); embedding them whole avoids chunk-boundary noise and lets Project 3 call one public endpoint instead of importing `rag.*`. The same engine, BM25 and dense indexes serve both projects.
- **Pinned corpus and verified quotes.** A moving `main` branch would make golden-set numbers incomparable over time; the commit pin and the verbatim quote validation make a golden-set regression a hard failure.

## Limitations and things I would do next

- **CPU reranker latency.** 3.4 s mean for `hybrid_rerank` on this laptop is fine for an eval and UI, not for interactive search at scale. Next: batched/ONNX reranker or GPU, or rerank only when BM25/dense disagree.
- **Rewrite was a wash here.** A larger golden set or a rewrite prompt trained on retrieval outcomes might show gains; the measured result on 102 questions is "no aggregate change, more latency".
- **Fixed vs structure is not a slam dunk.** On nDCG without rerank, fixed windows scored 0.935 vs 0.926; only after reranking does structure pull ahead on nDCG (0.950 vs 0.925) and evidence@5 (95.1% vs 89.2%). The sample is 102 questions; treat these deltas as directional.
- **BM25 index is in-memory, rebuilt on ingest/start.** Fine for 169 K8s pages and ~7k Spider docs (a few seconds); a corpus in the millions needs a persistent inverted index (e.g. OpenSearch/Tantivy).
- **Single-process, no auth on ingest.** The ingest endpoint is meant for a trusted internal network; it replaces a whole collection in memory before writing files (atomic file swap) and does not stream, so very large collections need batching support.
- **Generation answers from up to 4 passages in one pass (plus at most one citation-repair retry when citations are missing).** The 3B strong model with 180 output tokens is fine for short factual answers; multi-step map-reduce over many passages, or a stronger model, is untested.
- **Judge bias.** The LLM judge is the same 3B model family as the answer model; the 30-item manual review exists to quantify that bias, not to eliminate it. The reviewer was the authoring AI agent - disclosed in the labels file.
- **Golden set authorship.** Questions, reference answers and evidence quotes were authored by an AI agent against the pinned corpus and validated mechanically (quotes verbatim, distribution fixed); they were not independently expert-reviewed.

## Project layout

```
hybrid-rag/
  configs/rag.yaml               collections, models, RRF/rerank params, gateway endpoints
  data/corpus/                   pinned K8s concepts pages + manifest.json (committed)
  data/index/                    built collections (gitignored; built by `rag.cli build-index` / workspace bootstrap / ingest)
  src/rag/
    corpus.py                    Markdown cleaning, front matter, chunkers (structure, fixed, whole)
    embedder.py                  sentence-transformers embedder + cross-encoder reranker
    index.py                     index build/load/save, plain-collection builder
    retrieval.py                 BM25, dense, RRF, rerank, rewrite fusion
    answer.py                    rewrite / answer / repair / judge prompts, citation + refusal parsing
    service.py                   RagService: retrieve, answer (with citation repair), judge (rule or LLM), ingest
    app.py                       FastAPI routes
    cli.py                       build-index / serve
    config.py                    RagConfig (YAML + env overrides, project-folder anchored)
  evals/
    golden_set.jsonl             120 hand-authored questions (42 exact, 60 paraphrase, 18 unanswerable)
    validate_golden.py           verbatim evidence + distribution validator
    run_retrieval_eval.py        ablation over 9 collection/mode configs (structure+fixed)
    run_answer_eval.py           answer generation, judge, report, kappa
    prepare_manual_review.py     30-item stratified review pack builder
    manual_review_pack.jsonl     generated review pack (question, answer, cited text, judge verdict)
    manual_faithfulness_labels.jsonl  manual labels (human_label, notes, reviewer)
  scripts/
    fetch_corpus.py              pinned corpus downloader with SHA-256 manifest
    check_eval_gates.py          2-gate regression check over committed evidence
  results/                       measured reports and raw JSONL evidence; archive/ keeps v1 answer run artifacts
  tests/                         45 tests (no network/model downloads; platform_shared's 9 tests live in ../shared/tests)
  Dockerfile                     built from the workspace root: docker build -f hybrid-rag/Dockerfile .
  pyproject.toml                 declares platform-shared>=0.1
```

`platform_shared` lives in the separate workspace package [`../shared/`](../shared/README.md) (`pyproject.toml`, `src/platform_shared/`, `tests/test_platform_shared.py`); this project imports it from the editable install and declares `platform-shared>=0.1`. CI and Compose live at the workspace root (`../.github/workflows/ci.yml`, `../docker-compose.yml`); there is no `.github/`, `.dockerignore` or `src/platform_shared/` inside this project folder.
