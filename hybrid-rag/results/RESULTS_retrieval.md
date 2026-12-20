# Retrieval ablation - measured results

- Golden set: 102 answerable questions (42 exact, 60 paraphrase); 18 unanswerable items are excluded from retrieval metrics and evaluated in the answer eval.
- Metrics are doc-level: a hit counts when its `doc_id` is one of the question's gold docs. `evidence@5` checks whether any of the top-5 chunk texts contains the hand-verified evidence quote verbatim (whitespace-normalized).
- `structure` = heading-aware chunks (~380 target / 480 max tokens, 60 overlap); `fixed` = 320-token windows with 64 overlap. Embeddings: BAAI/bge-small-en-v1.5 (CPU). Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2 (CPU). RRF k=60, 30 candidates per retriever, top-20 to reranker, top-10 scored.
- Rewrite: gateway model `cheap` (Qwen2.5-1.5B-Instruct) produces 2 alternative queries; variants and the original are fused. Costs are gateway shadow prices.

## Main table (structure-aware collection)

| Configuration | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | evidence@5 | Mean latency (ms) | p95 latency (ms) | Avg gateway cost |
|---|---|---|---|---|---|---|---|---|
| BM25 | 97.1% | 97.1% | 0.874 | 0.899 | 79.4% | 10.1 | 16.1 | $0.000000 |
| Dense (bge-small) | 98.0% | 98.0% | 0.893 | 0.915 | 84.3% | 49.4 | 78.8 | $0.000000 |
| Hybrid RRF (k=60) | 97.1% | 98.0% | 0.907 | 0.926 | 89.2% | 85.9 | 107.8 | $0.000000 |
| Hybrid + rerank | 98.0% | 99.0% | 0.936 | 0.950 | 95.1% | 3367.9 | 4398.6 | $0.000000 |
| Hybrid + rerank + rewrite | 98.0% | 99.0% | 0.936 | 0.950 | 95.1% | 5209.9 | 8782.2 | $0.000046 |

## Chunking comparison (structure vs fixed window)

| Configuration | Collection | Recall@5 | nDCG@10 | evidence@5 | Mean latency (ms) | p95 latency (ms) |
|---|---|---|---|---|---|---|
| BM25 | structure-aware chunks | 97.1% | 0.899 | 79.4% | 10.1 | 16.1 |
| BM25 | fixed-window chunks | 97.1% | 0.908 | 77.5% | 10.5 | 15.2 |
| Dense (bge-small) | structure-aware chunks | 98.0% | 0.915 | 84.3% | 49.4 | 78.8 |
| Dense (bge-small) | fixed-window chunks | 96.1% | 0.908 | 86.3% | 42.5 | 49.2 |
| Hybrid RRF (k=60) | structure-aware chunks | 97.1% | 0.926 | 89.2% | 85.9 | 107.8 |
| Hybrid RRF (k=60) | fixed-window chunks | 97.1% | 0.935 | 91.2% | 58.6 | 70.9 |
| Hybrid + rerank | structure-aware chunks | 98.0% | 0.950 | 95.1% | 3367.9 | 4398.6 |
| Hybrid + rerank | fixed-window chunks | 99.0% | 0.925 | 89.2% | 1562.6 | 1864.1 |

## Exact vs paraphrase (structure-aware collection)

| Configuration | Exact Recall@5 | Exact nDCG@10 | Paraphrase Recall@5 | Paraphrase nDCG@10 |
|---|---|---|---|---|
| BM25 | 100.0% | 0.947 | 95.0% | 0.866 |
| Dense (bge-small) | 97.6% | 0.927 | 98.3% | 0.907 |
| Hybrid RRF (k=60) | 100.0% | 0.965 | 95.0% | 0.898 |
| Hybrid + rerank | 100.0% | 0.982 | 96.7% | 0.927 |
| Hybrid + rerank + rewrite | 100.0% | 0.982 | 96.7% | 0.927 |

## Uncertainty (95% bootstrap CI, 2000 resamples) and rewrite health

- `k8s_docs/bm25`: Recall@5 CI [93.1%, 100.0%], nDCG@10 CI [0.855, 0.939], evidence@5 CI [71.6%, 87.2%].
- `k8s_docs/dense`: Recall@5 CI [95.1%, 100.0%], nDCG@10 CI [0.874, 0.954], evidence@5 CI [77.5%, 91.2%].
- `k8s_docs/hybrid`: Recall@5 CI [93.1%, 100.0%], nDCG@10 CI [0.890, 0.960], evidence@5 CI [82.3%, 95.1%].
- `k8s_docs/hybrid_rerank`: Recall@5 CI [95.1%, 100.0%], nDCG@10 CI [0.916, 0.979], evidence@5 CI [90.2%, 99.0%].
- `k8s_docs/hybrid_rerank_rewrite`: Recall@5 CI [95.1%, 100.0%], nDCG@10 CI [0.916, 0.979], evidence@5 CI [90.2%, 99.0%]; rewrite non-empty rate 99.0%, errors 1.
- `k8s_docs_fixed/bm25`: Recall@5 CI [93.1%, 100.0%], nDCG@10 CI [0.864, 0.947], evidence@5 CI [69.6%, 85.3%].
- `k8s_docs_fixed/dense`: Recall@5 CI [92.2%, 99.0%], nDCG@10 CI [0.863, 0.946], evidence@5 CI [79.4%, 92.2%].
- `k8s_docs_fixed/hybrid`: Recall@5 CI [93.1%, 100.0%], nDCG@10 CI [0.896, 0.967], evidence@5 CI [85.3%, 96.1%].
- `k8s_docs_fixed/hybrid_rerank`: Recall@5 CI [97.1%, 100.0%], nDCG@10 CI [0.890, 0.956], evidence@5 CI [83.3%, 95.1%].

## Reproducing

```powershell
# from the workspace root, with the local gateway on :8001 and models running
.\.venv\Scripts\python.exe hybrid-rag\evals\run_retrieval_eval.py
```

Raw per-question rows: `hybrid-rag/results/retrieval_runs.jsonl`; summary JSON: `retrieval_summary.json`.
