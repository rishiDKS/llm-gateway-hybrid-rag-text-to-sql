# Answer evaluation - measured results

- Configuration: collection `k8s_docs`, retrieval mode `hybrid_rerank`, top_k=4, answer model `strong` (via llm-gateway, shadow prices), judge model `strong`.
- Iteration note: v2 targeted repair, not a clean end-to-end re-run: 25 rows from the v1 run that were answered without a valid [S#] citation were regenerated with the strengthened prompt + one-shot citation-repair retry; the other 95 rows keep their v1 outputs. All 120 rows were freshly judged under the v2 judge prompt/rubric (strong, max_tokens=220, JSON mode); answer refusals are scored by rule (zero judge cost). v1 artifacts are archived under results/archive/.
- Golden set: 120 hand-authored questions = 42 exact + 60 paraphrase + 18 unanswerable. Refusal rule: the model must reply `INSUFFICIENT_CONTEXT` when the sources do not answer the question; any other output is parsed as an answer with `[S#]` citations.
- Judge: one LLM-as-judge call on the strong tier grades each answered item against its *cited* sources only (faithful=false for unsupported claims or wrong numbers). Refusals are faithful by definition and are scored by rule (16 rows, zero judge cost); judge output is JSON mode with a regex fallback for truncated JSON.

- Targeted repair (25 previously uncited answered rows re-run; the other 95 rows kept their v1 outputs): with the strengthened citation prompt and temperature 0, 13 produced valid `[S#]` citations on the first attempt; the 12 still lacking one were re-prompted once with a stricter citation instruction, after which 9 had valid citations, 1 became refusals and 2 stayed uncited (retry cost $0.0397).

## Headline metrics

| Metric | Value | Notes |
|---|---|---|
| Answer rate (answerable) | 99.0% (101/102) | non-refusal on exact + paraphrase |
| Refusal accuracy (unanswerable) | 83.3% (15/18) | correctly replied INSUFFICIENT_CONTEXT |
| Citation rate | 98.0% (99/101) | answered items with at least one in-range [S#] citation |
| Citation evidence hit | 81.2% (95% CI [74.3%, 89.1%]) | cited source text contains the question's verified evidence quote verbatim |
| Cited source is a gold doc | 91.1% (95% CI [85.2%, 96.0%]) | at least one citation comes from the question's gold document(s) |
| Invalid citation IDs | 0 | `[S#]` referencing a source that was not provided |
| Judge faithfulness (answered, answerable) | 95.0% (96/101) | every factual claim supported by its cited sources |
| Judge faithfulness (all answered) | 93.3% (97/104) | includes accidental answers to unanswerable questions |
| Judge faithfulness (all graded) | 94.2% (113/120) | refusals count as faithful |
| Manual review agreement | 80.0% (24/30), Cohen's kappa = 0.280 | 30-item manual review vs judge |
| Decision accuracy (all items) | 96.7% | answered answerable + refused unanswerable |

## Breakdown by question type

| Type | n | Answered | Refused | Citation rate | Citation evidence hit | Gold-doc citation | Judge faithful (answered) |
|---|---|---|---|---|---|---|---|
| exact | 42 | 42 | 0 | 97.6% | 73.8% | 90.5% | 92.9% |
| paraphrase | 60 | 59 | 1 | 98.3% | 86.4% | 91.5% | 96.6% |
| unanswerable | 18 | 3 | 15 | 100.0% | 0.0% | 0.0% | 33.3% |

## Latency and cost

| Stage | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|
| End-to-end answer (retrieval + LLM) | 21583.6 | 18713.9 | 39614.2 | 70617.8 |
| Retrieval (embed + BM25/RRF + rerank [+ rewrite]) | 1574.9 | 1556.5 | 2283.1 | 3206.0 |
| Answer generation (LLM only) | 20459.6 | 17514.0 | 39231.1 | 68579.4 |
| Faithfulness judge (grading overhead) | 8076.8 | 7920.9 | 14003.5 | 17114.8 |

- Cost per query (answer path, shadow prices): $0.003092 (total $0.3711 over 120 questions; rewrite $0.0000).
- Judge cost: $0.1983 total ($0.001653/question) - evaluation overhead, not part of serving cost.
- Gateway: answer providers {'strong': 120}, fallbacks 0, cache hits 0.

## Manual faithfulness review and judge agreement

Reviewer read each sampled answer and its cited sources against the judge rubric and recorded `human_label` in `evals\manual_faithfulness_labels.jsonl` (notes included per item). Sample: n=30; human labels: 25 faithful / 5 unfaithful; judge labels on the same items: 25 faithful / 5 unfaithful.
- Agreement: 80.0% (24/30); Cohen's kappa: 0.280.

Disagreements (human vs judge):

| ID | Type | Question | Human | Judge |
|---|---|---|---|---|
| q006 | exact | Which field selector value lists Pods whose status.phase is Running? | unfaithful | faithful |
| q016 | paraphrase | What is the job of the cloud-controller-manager's node controller? | unfaithful | faithful |
| q024 | exact | What is the default value of a Job's .spec.backoffLimit? | faithful | unfaithful |
| q025 | exact | What is the default periodSeconds value for a container probe? | unfaithful | faithful |
| q063 | exact | By default, what is the maximum number of endpoints in a single EndpointSlice? | faithful | unfaithful |
| q094 | paraphrase | When an imagePullPolicy is not explicitly specified, what is the default and what does it  | faithful | unfaithful |

## Failure modes and caveats

- Generation errors: 0; judge parse errors: 0; judge fallback parses: 0; judge missing: 0.
- Judge refusal flags: 0.0% of graded answers were treated as refusals by the judge (answer refusals: 16/120, scored by rule with faithful=true).
- Faithfulness is judged only against the *cited* sources, so a wrong-but-well-cited claim can still pass; the citation evidence-hit metric and the manual review are the counterweights. See README for per-item error analysis.

## Reproducing

```powershell
# from the workspace root, with llama.cpp models and the gateway on :8001 running
.\.venv\Scripts\python.exe hybrid-rag\evals\run_answer_eval.py
.\.venv\Scripts\python.exe hybrid-rag\evals\run_answer_eval.py --report-only
```

Raw rows: `hybrid-rag/results/answer_runs.jsonl`; judge verdicts: `answer_judge.jsonl`; summary: `answer_summary.json`.
