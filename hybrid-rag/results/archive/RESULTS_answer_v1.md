# Answer evaluation - measured results

- Configuration: collection `k8s_docs`, retrieval mode `hybrid_rerank`, top_k=4, answer model `strong` (via llm-gateway, shadow prices), judge model `strong`.
- Golden set: 120 hand-authored questions = 42 exact + 60 paraphrase + 18 unanswerable. Refusal rule: the model must reply `INSUFFICIENT_CONTEXT` when the sources do not answer the question; any other output is parsed as an answer with `[S#]` citations.
- Judge: LLM-as-judge on the strong tier grades each answer against its *cited* sources only (faithful=false for unsupported claims or wrong numbers; refusals are faithful by definition).

## Headline metrics

| Metric | Value | Notes |
|---|---|---|
| Answer rate (answerable) | 100.0% (102/102) | non-refusal on exact + paraphrase |
| Refusal accuracy (unanswerable) | 83.3% (15/18) | correctly replied INSUFFICIENT_CONTEXT |
| Citation rate | 76.5% (78/102) | answered items with at least one in-range [S#] citation |
| Citation evidence hit | 62.7% (95% CI [53.9%, 71.6%]) | cited source text contains the question's verified evidence quote verbatim |
| Cited source is a gold doc | 70.6% (95% CI [61.8%, 78.5%]) | at least one citation comes from the question's gold document(s) |
| Invalid citation IDs | 0 | `[S#]` referencing a source that was not provided |
| Judge faithfulness (answered) | 52.4% (55/105) | every factual claim supported by its cited sources |
| Judge faithfulness (all graded) | 45.8% (55/120) | refusals count as faithful |
| Decision accuracy (all items) | 97.5% | answered answerable + refused unanswerable |

## Breakdown by question type

| Type | n | Answered | Refused | Citation rate | Citation evidence hit | Gold-doc citation | Judge faithful (answered) |
|---|---|---|---|---|---|---|---|
| exact | 42 | 42 | 0 | 88.1% | 66.7% | 81.0% | 52.4% |
| paraphrase | 60 | 60 | 0 | 68.3% | 60.0% | 63.3% | 53.3% |
| unanswerable | 18 | 3 | 15 | 66.7% | 0.0% | 0.0% | - |

## Latency and cost

| Stage | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|
| End-to-end answer (retrieval + LLM) | 18810.5 | 18345.0 | 27655.7 | 32001.7 |
| Retrieval (embed + BM25/RRF + rerank [+ rewrite]) | 1524.3 | 1550.0 | 2096.4 | 2481.4 |
| Answer generation (LLM only) | 17480.9 | 16827.0 | 26396.5 | 29934.4 |
| Faithfulness judge (grading overhead) | 7370.5 | 7425.0 | 13744.4 | 14806.7 |

- Cost per query (answer path, shadow prices): $0.002751 (total $0.3301 over 120 questions; rewrite $0.0000).
- Judge cost: $0.1621 total ($0.001351/question) - evaluation overhead, not part of serving cost.
- Gateway: answer providers {'strong': 120}, fallbacks 0, cache hits 0.

## Failure modes and caveats

- Generation errors: 0; judge parse errors: 4; judge missing: 0.
- Judge refusal flags: 0.0% of graded answers were treated as refusals by the judge (answer refusals: 15/120).
- Faithfulness is judged only against the *cited* sources, so a wrong-but-well-cited claim can still pass; the citation evidence-hit metric and the manual review are the counterweights. See README for per-item error analysis.

## Reproducing

```powershell
# from the repo root, with llama.cpp models and the gateway on :8001 running
.\.venv\Scripts\python.exe hybrid-rag\evals\run_answer_eval.py
.\.venv\Scripts\python.exe hybrid-rag\evals\run_answer_eval.py --report-only
```

Raw rows: `hybrid-rag/results/answer_runs.jsonl`; judge verdicts: `answer_judge.jsonl`; summary: `answer_summary.json`.
