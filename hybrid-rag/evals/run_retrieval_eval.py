"""Retrieval ablation for hybrid-rag.

Runs the hand-authored golden set (answerable items only) through each
retrieval configuration against the persisted indexes and reports doc-level
retrieval quality, evidence containment, latency and gateway cost.

Usage:
    python hybrid-rag/evals/run_retrieval_eval.py
    python hybrid-rag/evals/run_retrieval_eval.py --report-only

Outputs:
    hybrid-rag/results/retrieval_runs.jsonl
    hybrid-rag/results/retrieval_summary.json
    hybrid-rag/results/RESULTS_retrieval.md
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from platform_shared.metrics import bootstrap_ci, mrr, ndcg_at_k, percentile, recall_at_k  # noqa: E402
from rag.config import RagConfig  # noqa: E402
from rag.service import RagService  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "results"
GOLDEN_PATH = PROJECT_ROOT / "evals" / "golden_set.jsonl"

DEFAULT_CONFIGS: list[tuple[str, str]] = [
    ("k8s_docs", "bm25"),
    ("k8s_docs", "dense"),
    ("k8s_docs", "hybrid"),
    ("k8s_docs", "hybrid_rerank"),
    ("k8s_docs", "hybrid_rerank_rewrite"),
    ("k8s_docs_fixed", "bm25"),
    ("k8s_docs_fixed", "dense"),
    ("k8s_docs_fixed", "hybrid"),
    ("k8s_docs_fixed", "hybrid_rerank"),
]
MODE_LABELS = {
    "bm25": "BM25",
    "dense": "Dense (bge-small)",
    "hybrid": "Hybrid RRF (k=60)",
    "hybrid_rerank": "Hybrid + rerank",
    "hybrid_rerank_rewrite": "Hybrid + rerank + rewrite",
}
COLLECTION_LABELS = {
    "k8s_docs": "structure-aware chunks",
    "k8s_docs_fixed": "fixed-window chunks",
}


def norm(text: str) -> str:
    return " ".join((text or "").split()).lower()


def load_golden(path: Path = GOLDEN_PATH) -> list[dict[str, Any]]:
    items = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def build_engine(cfg: RagConfig) -> RagService:
    return RagService(cfg)


def warmup(svc: RagService, configs: list[tuple[str, str]]) -> None:
    for coll, mode in configs:
        try:
            if mode == "hybrid_rerank_rewrite":
                # Warm the reranker/embedder without spending a gateway call.
                svc.engine.retrieve("warmup query", collection=coll, mode="hybrid_rerank", top_k=5)
            else:
                svc.retrieve("warmup query", collection=coll, mode=mode, top_k=5)
        except Exception as exc:  # noqa: BLE001
            print(f"warmup failed for {coll}/{mode}: {exc}", file=sys.stderr)


def run_configs(
    svc: RagService,
    items: list[dict[str, Any]],
    configs: list[tuple[str, str]],
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    answerable = [it for it in items if it["type"] != "unanswerable"]
    if limit:
        answerable = answerable[:limit]
    rows: list[dict[str, Any]] = []
    for coll, mode in configs:
        for idx, it in enumerate(answerable, start=1):
            started = time.perf_counter()
            error = None
            try:
                res = svc.retrieve(it["question"], collection=coll, mode=mode, top_k=10, candidate_k=30, rerank_k=20)
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
                res = {"hits": [], "latency_ms": {"total_ms": 0.0}, "queries": [it["question"]], "rewrite_info": None}
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            hits = res.get("hits", [])
            # Doc-level ranking: collapse repeated chunks from the same document to their best rank.
            doc_ids = list(dict.fromkeys(h["doc_id"] for h in hits))
            gold = it["gold_doc_ids"]
            top5_text = "\n".join(norm(h.get("text", "")) for h in hits[:5])
            top10_text = "\n".join(norm(h.get("text", "")) for h in hits[:10])
            quotes = [norm(e["quote"]) for e in it["evidence"]]
            ev_hit5 = any(q in top5_text for q in quotes)
            ev_hit10 = any(q in top10_text for q in quotes)
            rewrite_info = res.get("rewrite_info") or {}
            row = {
                "id": it["id"],
                "type": it["type"],
                "category": it["category"],
                "question": it["question"],
                "collection": coll,
                "mode": mode,
                "gold_doc_ids": gold,
                "retrieved_doc_ids": doc_ids,
                "hit_doc_ids": doc_ids[:5],
                "n_chunks_top10": len(hits[:10]),
                "n_unique_docs_top10": len(doc_ids[:10]),
                "top_chunk_ids": [h["chunk_id"] for h in hits[:10]],
                "recall@5": recall_at_k(doc_ids, gold, 5),
                "recall@10": recall_at_k(doc_ids, gold, 10),
                "mrr@10": mrr(doc_ids[:10], gold),
                "ndcg@10": ndcg_at_k(doc_ids, gold, 10),
                "evidence_hit@5": 1.0 if ev_hit5 else 0.0,
                "evidence_hit@10": 1.0 if ev_hit10 else 0.0,
                "latency_ms": round(float((res.get("latency_ms") or {}).get("total_ms") or elapsed_ms), 2),
                "wall_ms": round(elapsed_ms, 2),
                "retrieval_latency_ms": res.get("latency_ms", {}),
                "rewrite": bool(res.get("rewrite")),
                "rewritten_queries": res.get("queries", [])[1:] if res.get("queries") else [],
                "rewrite_cost_usd": float(rewrite_info.get("cost_usd") or 0.0),
                "rewrite_latency_ms": float(rewrite_info.get("latency_ms") or 0.0),
                "rewrite_error": rewrite_info.get("error"),
                "error": error,
            }
            rows.append(row)
            if idx % 25 == 0 or idx == len(answerable):
                print(
                    f"[{coll}/{mode}] {idx}/{len(answerable)} "
                    f"recall@5={statistics.mean(r['recall@5'] for r in rows if r['collection'] == coll and r['mode'] == mode):.3f} "
                    f"ndcg@10={statistics.mean(r['ndcg@10'] for r in rows if r['collection'] == coll and r['mode'] == mode):.3f}",
                    flush=True,
                )
    return rows


def _mean(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(r["collection"], r["mode"])].append(r)
    out: dict[str, Any] = {}
    for (coll, mode), group in grouped.items():
        key = f"{coll}/{mode}"
        metrics = {
            "n": len(group),
            "recall@5": _mean([r["recall@5"] for r in group]),
            "recall@10": _mean([r["recall@10"] for r in group]),
            "mrr@10": _mean([r["mrr@10"] for r in group]),
            "ndcg@10": _mean([r["ndcg@10"] for r in group]),
            "evidence_hit@5": _mean([r["evidence_hit@5"] for r in group]),
            "evidence_hit@10": _mean([r["evidence_hit@10"] for r in group]),
            "latency_ms": {
                "mean": round(statistics.mean([r["latency_ms"] for r in group]), 2),
                "p50": round(percentile([r["latency_ms"] for r in group], 50), 2),
                "p95": round(percentile([r["latency_ms"] for r in group], 95), 2),
            },
            "wall_ms_mean": round(statistics.mean([r["wall_ms"] for r in group]), 2),
            "avg_cost_usd": round(statistics.mean([r["rewrite_cost_usd"] for r in group]), 8),
            "total_cost_usd": round(sum(r["rewrite_cost_usd"] for r in group), 8),
            "rewrite_nonempty_rate": _mean([1.0 if r["rewritten_queries"] else 0.0 for r in group]),
            "rewrite_error_count": sum(1 for r in group if r.get("rewrite_error")),
            "errors": sum(1 for r in group if r.get("error")),
            "by_type": {},
        }
        for kind in ("exact", "paraphrase"):
            sub = [r for r in group if r["type"] == kind]
            if sub:
                metrics["by_type"][kind] = {
                    "n": len(sub),
                    "recall@5": _mean([r["recall@5"] for r in sub]),
                    "ndcg@10": _mean([r["ndcg@10"] for r in sub]),
                    "evidence_hit@5": _mean([r["evidence_hit@5"] for r in sub]),
                }
        metrics["ci95"] = {
            "recall@5": list(bootstrap_ci([r["recall@5"] for r in group], seed=42)),
            "ndcg@10": list(bootstrap_ci([r["ndcg@10"] for r in group], seed=42)),
            "evidence_hit@5": list(bootstrap_ci([r["evidence_hit@5"] for r in group], seed=42)),
        }
        out[key] = metrics
    return out


def pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def build_report(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Retrieval ablation - measured results\n")
    n_items = next(iter(summary.values()))["n"] if summary else 0
    lines.append(f"- Golden set: {n_items} answerable questions (42 exact, 60 paraphrase); 18 unanswerable items are excluded from retrieval metrics and evaluated in the answer eval.")
    lines.append("- Metrics are doc-level: a hit counts when its `doc_id` is one of the question's gold docs. `evidence@5` checks whether any of the top-5 chunk texts contains the hand-verified evidence quote verbatim (whitespace-normalized).")
    lines.append("- `structure` = heading-aware chunks (~380 target / 480 max tokens, 60 overlap); `fixed` = 320-token windows with 64 overlap. Embeddings: BAAI/bge-small-en-v1.5 (CPU). Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2 (CPU). RRF k=60, 30 candidates per retriever, top-20 to reranker, top-10 scored.")
    lines.append("- Rewrite: gateway model `cheap` (Qwen2.5-1.5B-Instruct) produces 2 alternative queries; variants and the original are fused. Costs are gateway shadow prices.\n")
    lines.append("## Main table (structure-aware collection)\n")
    lines.append("| Configuration | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | evidence@5 | Mean latency (ms) | p95 latency (ms) | Avg gateway cost |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_rewrite"):
        key = f"k8s_docs/{mode}"
        if key not in summary:
            continue
        s = summary[key]
        lines.append(
            f"| {MODE_LABELS[mode]} | {pct(s['recall@5'])} | {pct(s['recall@10'])} | {s['mrr@10']:.3f} | {s['ndcg@10']:.3f} | {pct(s['evidence_hit@5'])} | {s['latency_ms']['mean']:.1f} | {s['latency_ms']['p95']:.1f} | ${s['avg_cost_usd']:.6f} |"
        )
    lines.append("\n## Chunking comparison (structure vs fixed window)\n")
    lines.append("| Configuration | Collection | Recall@5 | nDCG@10 | evidence@5 | Mean latency (ms) | p95 latency (ms) |")
    lines.append("|---|---|---|---|---|---|---|")
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        for coll in ("k8s_docs", "k8s_docs_fixed"):
            key = f"{coll}/{mode}"
            if key not in summary:
                continue
            s = summary[key]
            lines.append(
                f"| {MODE_LABELS[mode]} | {COLLECTION_LABELS[coll]} | {pct(s['recall@5'])} | {s['ndcg@10']:.3f} | {pct(s['evidence_hit@5'])} | {s['latency_ms']['mean']:.1f} | {s['latency_ms']['p95']:.1f} |"
            )
    lines.append("\n## Exact vs paraphrase (structure-aware collection)\n")
    lines.append("| Configuration | Exact Recall@5 | Exact nDCG@10 | Paraphrase Recall@5 | Paraphrase nDCG@10 |")
    lines.append("|---|---|---|---|---|")
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_rewrite"):
        key = f"k8s_docs/{mode}"
        if key not in summary:
            continue
        bt = summary[key]["by_type"]
        ex = bt.get("exact", {"recall@5": 0.0, "ndcg@10": 0.0})
        pa = bt.get("paraphrase", {"recall@5": 0.0, "ndcg@10": 0.0})
        lines.append(
            f"| {MODE_LABELS[mode]} | {pct(ex['recall@5'])} | {ex['ndcg@10']:.3f} | {pct(pa['recall@5'])} | {pa['ndcg@10']:.3f} |"
        )
    lines.append("\n## Uncertainty (95% bootstrap CI, 2000 resamples) and rewrite health\n")
    for key, s in summary.items():
        ci = s["ci95"]
        extra = ""
        if s["rewrite_nonempty_rate"] > 0 or s["rewrite_error_count"]:
            extra = f"; rewrite non-empty rate {pct(s['rewrite_nonempty_rate'])}, errors {s['rewrite_error_count']}"
        lines.append(
            f"- `{key}`: Recall@5 CI [{pct(ci['recall@5'][0])}, {pct(ci['recall@5'][1])}], nDCG@10 CI [{ci['ndcg@10'][0]:.3f}, {ci['ndcg@10'][1]:.3f}], evidence@5 CI [{pct(ci['evidence_hit@5'][0])}, {pct(ci['evidence_hit@5'][1])}]{extra}."
        )
    lines.append("\n## Reproducing\n")
    lines.append("```powershell")
    lines.append("# from the workspace root, with the local gateway on :8001 and models running")
    lines.append(".\\.venv\\Scripts\\python.exe hybrid-rag\\evals\\run_retrieval_eval.py")
    lines.append("```")
    lines.append("\nRaw per-question rows: `hybrid-rag/results/retrieval_runs.jsonl`; summary JSON: `retrieval_summary.json`.")
    return "\n".join(lines) + "\n"


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", default=str(GOLDEN_PATH))
    parser.add_argument("--configs", nargs="*", default=None, help="collection=mode pairs")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--out-dir", default=str(RESULTS_DIR))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "retrieval_runs.jsonl"

    if args.report_only:
        rows = [json.loads(l) for l in raw_path.open(encoding="utf-8") if l.strip()]
    else:
        cfg = RagConfig.from_yaml()
        svc = build_engine(cfg)
        configs = [tuple(pair.split("=", 1)) for pair in args.configs] if args.configs else DEFAULT_CONFIGS
        configs = [(c, m) for c, m in configs]
        items = load_golden(Path(args.golden))
        warmup(svc, configs)
        started = time.time()
        rows = run_configs(svc, items, configs, limit=args.limit)
        with raw_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {len(rows)} rows in {time.time() - started:.1f}s", flush=True)

    summary = summarize_rows(rows)
    (out_dir / "retrieval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = build_report(summary)
    (out_dir / "RESULTS_retrieval.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
