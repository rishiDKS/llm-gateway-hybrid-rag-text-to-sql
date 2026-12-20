"""Answer evaluation for hybrid-rag: citations, refusals, faithfulness judge, manual kappa.

Runs every question in the golden set through `RagService.answer` (retrieval +
grounded generation through the llm-gateway), then asks the gateway judge model
to grade each answer against its cited sources. Results are appended to JSONL
as they are produced so a long CPU run is resumable.

Usage:
    python hybrid-rag/evals/run_answer_eval.py                 # generate + judge
    python hybrid-rag/evals/run_answer_eval.py --resume        # continue an interrupted run
    python hybrid-rag/evals/run_answer_eval.py --report-only   # rebuild summary/report only

Manual review:
    After generation, `prepare_manual_review.py` samples 30 rows into
    `evals/manual_review_pack.jsonl`. Human labels live in
    `evals/manual_faithfulness_labels.jsonl`; `--report-only` picks them up and
    reports agreement + Cohen's kappa between the judge and the manual labels.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from platform_shared.metrics import bootstrap_ci, cohens_kappa, percentile  # noqa: E402
from rag.config import RagConfig  # noqa: E402
from rag.service import RagService  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "results"
GOLDEN_PATH = PROJECT_ROOT / "evals" / "golden_set.jsonl"
MANUAL_LABELS_PATH = PROJECT_ROOT / "evals" / "manual_faithfulness_labels.jsonl"


def norm(text: str) -> str:
    return " ".join((text or "").split()).lower()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def mean(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def build_row(
    it: dict[str, Any],
    res: dict[str, Any],
    *,
    collection: str,
    mode: str,
    top_k: int,
    model: str,
    wall_ms: float,
    error: str | None = None,
) -> dict[str, Any]:
    cited_doc_ids = [c["doc_id"] for c in res.get("citations", [])]
    cited_text = norm("\n".join(c.get("text", "") for c in res.get("citations", [])))
    quotes = [norm(e["quote"]) for e in it.get("evidence", [])]
    gold = it.get("gold_doc_ids", [])
    valid_cites = [c for c in res.get("citation_ids", [])]
    return {
        "id": it["id"],
        "type": it["type"],
        "category": it["category"],
        "question": it["question"],
        "reference_answer": it.get("reference_answer", ""),
        "gold_doc_ids": gold,
        "evidence_quotes": [e["quote"] for e in it.get("evidence", [])],
        "collection": collection,
        "mode": mode,
        "top_k": top_k,
        "model": model,
        "answer": res.get("answer", ""),
        "raw_answer": res.get("raw_answer", ""),
        "refused": bool(res.get("refused")),
        "citation_ids": valid_cites,
        "invalid_citation_ids": res.get("invalid_citation_ids", []),
        "citations": res.get("citations", []),
        "cited_doc_ids": cited_doc_ids,
        # Citation diagnostics computed up front so the report can be rebuilt offline.
        "has_citation": bool(valid_cites),
        "citation_valid": bool(valid_cites) and not res.get("invalid_citation_ids"),
        "citation_any_gold_doc": any(d in gold for d in cited_doc_ids) if gold else False,
        "citation_evidence_hit": any(q in cited_text for q in quotes) if quotes else False,
        "n_citations": len(valid_cites),
        "n_citations_gold_doc": sum(1 for d in cited_doc_ids if d in gold),
        "n_gold_docs": len(gold),
        "n_gold_docs_cited": len(set(d for d in cited_doc_ids if d in gold)),
        "sources": [
            {
                "chunk_id": h["chunk_id"],
                "doc_id": h["doc_id"],
                "title": h.get("title", ""),
                "section": h.get("section", ""),
                "score": h.get("score"),
                "rerank_score": h.get("rerank_score"),
                "n_tokens": h.get("n_tokens"),
            }
            for h in res.get("sources", [])
        ],
        "rewrite_info": res.get("rewrite_info"),
        "queries": res.get("queries", [it["question"]]),
        "gateway": res.get("gateway"),
        "citation_repair": res.get("citation_repair"),
        "error": res.get("error") or error,
        "cost_usd": res.get("cost_usd", 0.0),
        "retrieval_latency_ms": res.get("retrieval_latency_ms", 0.0),
        "llm_latency_ms": res.get("llm_latency_ms", 0.0),
        "total_latency_ms": res.get("total_latency_ms", 0.0),
        "wall_ms": round(wall_ms, 2),
    }


def error_result(error: str, elapsed_ms: float) -> dict[str, Any]:
    return {
        "answer": "",
        "raw_answer": "",
        "refused": False,
        "citation_ids": [],
        "citations": [],
        "invalid_citation_ids": [],
        "citation_repair": None,
        "sources": [],
        "gateway": None,
        "error": error,
        "cost_usd": 0.0,
        "retrieval_latency_ms": 0.0,
        "llm_latency_ms": 0.0,
        "total_latency_ms": round(elapsed_ms, 2),
    }


def run_generation(
    svc: RagService,
    items: list[dict[str, Any]],
    out_path: Path,
    *,
    collection: str,
    mode: str,
    top_k: int,
    model: str,
    max_tokens: int,
    resume: bool,
    citation_retry: bool = True,
) -> list[dict[str, Any]]:
    rows = load_jsonl(out_path) if resume else []
    done = {r["id"] for r in rows}
    if not resume and out_path.exists():
        out_path.unlink()
    answerable = [it for it in items if it["type"] != "unanswerable"]
    total = len(items)
    for idx, it in enumerate(items, start=1):
        if it["id"] in done:
            continue
        started = time.perf_counter()
        error = None
        try:
            res = svc.answer(
                it["question"],
                collection=collection,
                mode=mode,
                top_k=top_k,
                model=model,
                max_tokens=max_tokens,
                citation_retry=citation_retry,
            )
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"[:400]
            res = error_result(error, (time.perf_counter() - started) * 1000.0)
        row = build_row(
            it,
            res,
            collection=collection,
            mode=mode,
            top_k=top_k,
            model=model,
            wall_ms=(time.perf_counter() - started) * 1000.0,
        )
        rows.append(row)
        append_jsonl(out_path, row)
        if idx % 10 == 0 or idx == total:
            answered = sum(1 for r in rows if r["type"] != "unanswerable" and not r["refused"])
            refused_unans = sum(1 for r in rows if r["type"] == "unanswerable" and r["refused"])
            print(
                f"[generate] {idx}/{total} answered={answered}/{len(answerable)} "
                f"unanswerable_refused={refused_unans}/{total - len(answerable)} "
                f"errors={sum(1 for r in rows if r['error'])}",
                flush=True,
            )
    return rows


def run_judge(
    svc: RagService,
    rows: list[dict[str, Any]],
    judge_path: Path,
    *,
    judge_model: str,
    resume: bool,
) -> list[dict[str, Any]]:
    verdicts = load_jsonl(judge_path) if resume else []
    done = {v["id"] for v in verdicts}
    if not resume and judge_path.exists():
        judge_path.unlink()
    total = len(rows)
    for idx, row in enumerate(rows, start=1):
        if row["id"] in done:
            continue
        started = time.perf_counter()
        # judge_record reads answer + citations from the passed record
        verdict = svc.judge(row["question"], row, model=judge_model)
        verdict["id"] = row["id"]
        verdict["judge_model"] = judge_model
        verdict["wall_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
        verdicts.append(verdict)
        append_jsonl(judge_path, verdict)
        if idx % 10 == 0 or idx == total:
            ok = sum(1 for v in verdicts if v.get("faithful") is not None)
            print(f"[judge] {idx}/{total} parsed={ok} errors={sum(1 for v in verdicts if v.get('error'))}", flush=True)
    return verdicts


def attach_verdicts(rows: list[dict[str, Any]], verdicts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {v["id"]: v for v in verdicts}
    out = []
    for r in rows:
        merged = dict(r)
        v = by_id.get(r["id"])
        merged["judge"] = (
            {
                "faithful": v.get("faithful"),
                "refused": v.get("refused"),
                "reason": v.get("reason", ""),
                "parse_error": bool(v.get("parse_error")),
                "parsed_fallback": bool(v.get("parsed_fallback")),
                "method": v.get("method", "llm"),
                "error": v.get("error"),
                "cost_usd": v.get("cost_usd", 0.0),
                "latency_ms": v.get("latency_ms", 0.0),
                "prompt_tokens": v.get("prompt_tokens", 0),
                "completion_tokens": v.get("completion_tokens", 0),
            }
            if v
            else None
        )
        out.append(merged)
    return out


def summarize(rows: list[dict[str, Any]], meta: dict[str, Any], manual_labels: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    ans_rows = [r for r in rows if r["type"] != "unanswerable"]
    unans_rows = [r for r in rows if r["type"] == "unanswerable"]
    answered = [r for r in ans_rows if not r["refused"]]
    refused_ans = [r for r in ans_rows if r["refused"]]
    refused_unans = [r for r in unans_rows if r["refused"]]

    def block(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0}
        answered_sub = [r for r in subset if not r["refused"]]
        cited = [r for r in subset if r.get("has_citation") and not r["refused"]]
        n_cites = sum(r["n_citations"] for r in answered_sub)
        n_cites_gold = sum(r["n_citations_gold_doc"] for r in answered_sub)
        n_gold = sum(r["n_gold_docs"] for r in answered_sub)
        n_gold_cited = sum(r["n_gold_docs_cited"] for r in answered_sub)
        return {
            "n": len(subset),
            "answered": len(answered_sub),
            "refused": len(subset) - len(answered_sub),
            "refusal_rate": round((len(subset) - len(answered_sub)) / len(subset), 4),
            "answer_rate": round(len(answered_sub) / len(subset), 4),
            # Citation metrics are over answered items (a refusal cites nothing by design).
            "citation_rate": round(len(cited) / len(answered_sub), 4) if answered_sub else 0.0,
            "citation_valid_rate": round(sum(1 for r in answered_sub if r["citation_valid"]) / len(answered_sub), 4)
            if answered_sub
            else 0.0,
            "citation_any_gold_doc_rate": round(
                sum(1 for r in answered_sub if r["citation_any_gold_doc"]) / len(answered_sub), 4
            )
            if answered_sub
            else 0.0,
            "citation_evidence_hit_rate": round(
                sum(1 for r in answered_sub if r["citation_evidence_hit"]) / len(answered_sub), 4
            )
            if answered_sub
            else 0.0,
            "citation_precision_gold_doc": round(n_cites_gold / n_cites, 4) if n_cites else 0.0,
            "citation_recall_gold_doc": round(n_gold_cited / n_gold, 4) if n_gold else 0.0,
            "invalid_citation_ids": sum(len(r.get("invalid_citation_ids", [])) for r in subset),
        }

    by_type = {t: block([r for r in rows if r["type"] == t]) for t in ("exact", "paraphrase", "unanswerable")}

    # Judge metrics
    judged = [r for r in rows if r.get("judge") and r["judge"].get("faithful") is not None]
    judged_answered = [r for r in judged if not r["refused"]]
    judged_refused = [r for r in judged if r["refused"]]

    def judge_block(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0}
        llm_rows = [r for r in subset if r["judge"].get("method") != "rule"]
        return {
            "n": len(subset),
            "faithful": sum(1 for r in subset if r["judge"]["faithful"]),
            "faithful_rate": round(sum(1 for r in subset if r["judge"]["faithful"]) / len(subset), 4),
            # Refusal flags are only meaningful for verdicts produced by the LLM judge;
            # rule verdicts cover answer refusals by definition.
            "judge_refusal_rate": round(
                sum(1 for r in llm_rows if r["judge"].get("refused")) / len(llm_rows), 4
            )
            if llm_rows
            else 0.0,
        }

    # Latency/cost
    lat_total = [r["total_latency_ms"] for r in rows if r.get("error") is None or r["total_latency_ms"]]
    lat_llm = [r["llm_latency_ms"] for r in rows if not r["refused"] and r["llm_latency_ms"]]
    lat_ret = [r["retrieval_latency_ms"] for r in rows if r["retrieval_latency_ms"]]
    judge_lat = [r["judge"]["latency_ms"] for r in judged if r["judge"].get("latency_ms")]
    ans_cost = [r["cost_usd"] for r in rows]
    judge_cost = [r["judge"]["cost_usd"] for r in rows if r.get("judge")]
    rewrite_cost = [
        float(((r.get("rewrite_info") or {}).get("cost_usd")) or 0.0) for r in rows
    ]

    def lat_block(vals: list[float]) -> dict[str, float]:
        return {
            "mean": round(statistics.mean(vals), 2) if vals else 0.0,
            "p50": round(percentile(vals, 50), 2) if vals else 0.0,
            "p95": round(percentile(vals, 95), 2) if vals else 0.0,
            "max": round(max(vals), 2) if vals else 0.0,
        }

    unans_refusal_acc = len(refused_unans) / len(unans_rows) if unans_rows else 0.0
    ans_non_refusal = len(answered) / len(ans_rows) if ans_rows else 0.0
    # "Refusal accuracy" over all 120 = correct refusal decisions / 120
    correct_decisions = len(refused_unans) + len(answered)

    # Gateway routing telemetry
    gw = [r["gateway"] for r in rows if r.get("gateway")]
    providers = Counter(g.get("provider") or g.get("served_by") or "unknown" for g in gw)
    fallbacks = sum(1 for g in gw if g.get("fallback_used"))
    cache_hits = sum(1 for g in gw if g.get("cache_hit"))

    # Manual review vs judge
    labels_by_id = {l["id"]: l for l in manual_labels}
    manual_pairs = []
    for r in rows:
        lbl = labels_by_id.get(r["id"])
        j = r.get("judge")
        if lbl and j and j.get("faithful") is not None and lbl.get("human_label") in {"faithful", "unfaithful"}:
            manual_pairs.append(
                {
                    "id": r["id"],
                    "type": r["type"],
                    "question": r["question"],
                    "human_label": lbl["human_label"],
                    "judge_label": "faithful" if j["faithful"] else "unfaithful",
                    "judge_refused": bool(j.get("refused")),
                    "answer_refused": bool(r["refused"]),
                }
            )
    manual_block: dict[str, Any] = {"n": len(manual_pairs)}
    if manual_pairs:
        hl = [p["human_label"] for p in manual_pairs]
        jl = [p["judge_label"] for p in manual_pairs]
        agree = sum(1 for a, b in zip(hl, jl) if a == b)
        manual_block.update(
            {
                "agreement": round(agree / len(manual_pairs), 4),
                "agreements": agree,
                "cohens_kappa": round(cohens_kappa(hl, jl), 4),
                "human_faithful": sum(1 for x in hl if x == "faithful"),
                "human_unfaithful": sum(1 for x in hl if x == "unfaithful"),
                "judge_faithful_on_manual": sum(1 for x in jl if x == "faithful"),
                "judge_unfaithful_on_manual": sum(1 for x in jl if x == "unfaithful"),
                "disagreements": [p for p in manual_pairs if p["human_label"] != p["judge_label"]],
                "labels_path": str(MANUAL_LABELS_PATH.relative_to(PROJECT_ROOT)),
            }
        )

    return {
        "meta": meta,
        "n": n,
        "overall": {
            "exact": by_type["exact"],
            "paraphrase": by_type["paraphrase"],
            "unanswerable": by_type["unanswerable"],
            "answerable": block(ans_rows),
            "all": block(rows),
            "refusal_accuracy_unanswerable": round(unans_refusal_acc, 4),
            "non_refusal_rate_answerable": round(ans_non_refusal, 4),
            "decision_accuracy_all": round(correct_decisions / n, 4) if n else 0.0,
            "errors": sum(1 for r in rows if r.get("error")),
            "gateway_errors": sum(1 for r in rows if r.get("gateway") and r["gateway"].get("error")),
        },
        "citations": {
            "answered_answerable": len(answered),
            "has_citation": sum(1 for r in answered if r["has_citation"]),
            "citation_rate": round(sum(1 for r in answered if r["has_citation"]) / len(answered), 4) if answered else 0.0,
            "citation_evidence_hit_rate": round(
                sum(1 for r in answered if r["citation_evidence_hit"]) / len(answered), 4
            )
            if answered
            else 0.0,
            "citation_any_gold_doc_rate": round(sum(1 for r in answered if r["citation_any_gold_doc"]) / len(answered), 4)
            if answered
            else 0.0,
            "citation_evidence_hit_ci95": list(
                bootstrap_ci([1.0 if r["citation_evidence_hit"] else 0.0 for r in answered], seed=42)
            )
            if answered
            else [0.0, 0.0],
            "citation_any_gold_doc_ci95": list(
                bootstrap_ci([1.0 if r["citation_any_gold_doc"] else 0.0 for r in answered], seed=42)
            )
            if answered
            else [0.0, 0.0],
            "invalid_citation_ids": sum(len(r.get("invalid_citation_ids", [])) for r in rows),
        },
        "faithfulness": {
            "judge_model": meta.get("judge_model"),
            "all": judge_block(judged),
            "answered": judge_block(judged_answered),
            # Headline judge metric: answered items on answerable questions only
            # (excludes the 3 accidental answers to unanswerable questions).
            "answerable_answered": judge_block([r for r in judged_answered if r["type"] != "unanswerable"]),
            "refused": judge_block(judged_refused),
            "by_type_answered": {
                t: judge_block([r for r in judged_answered if r["type"] == t])
                for t in ("exact", "paraphrase", "unanswerable")
            },
            "parse_errors": sum(1 for r in rows if r.get("judge") and r["judge"].get("parse_error")),
            "fallback_parses": sum(1 for r in rows if r.get("judge") and r["judge"].get("parsed_fallback")),
            "rule_verdicts": sum(1 for r in rows if r.get("judge") and r["judge"].get("method") == "rule"),
            "judge_errors": sum(1 for r in rows if r.get("judge") and r["judge"].get("error")),
            "judge_missing": sum(1 for r in rows if not r.get("judge")),
        },
        "citation_repair": {
            "rerun": meta.get("repair_rerun"),
            "direct_first_try": max(0, int(meta.get("repair_rerun") or 0) - sum(
                1 for r in rows if (r.get("citation_repair") or {}).get("attempted")
            ))
            if meta.get("repair_rerun")
            else 0,
            "attempted": sum(1 for r in rows if (r.get("citation_repair") or {}).get("attempted")),
            "succeeded": sum(1 for r in rows if (r.get("citation_repair") or {}).get("succeeded")),
            "refused_after_repair": sum(
                1 for r in rows if (r.get("citation_repair") or {}).get("attempted") and r["refused"]
            ),
            "still_uncited": sum(
                1
                for r in rows
                if (r.get("citation_repair") or {}).get("attempted") and not r["refused"] and not r["has_citation"]
            ),
            "repair_cost_usd": round(
                sum(float(((r.get("citation_repair") or {}).get("second_cost_usd") or 0.0)) for r in rows), 6
            ),
            "repaired_ids": [r["id"] for r in rows if (r.get("citation_repair") or {}).get("attempted")],
        },
        "manual_review": manual_block,
        "latency_ms": {
            "total": lat_block(lat_total),
            "llm_answer": lat_block(lat_llm),
            "retrieval": lat_block(lat_ret),
            "judge": lat_block(judge_lat),
        },
        "cost_usd": {
            "answer_total": round(sum(ans_cost), 6),
            "answer_per_query": round(sum(ans_cost) / n, 8) if n else 0.0,
            "answer_llm_total": round(sum(ans_cost) - sum(rewrite_cost), 6),
            "rewrite_total": round(sum(rewrite_cost), 6),
            "judge_total": round(sum(judge_cost), 6),
            "judge_per_query": round(sum(judge_cost) / n, 8) if n else 0.0,
            "pipeline_total": round(sum(ans_cost) + sum(judge_cost), 6),
        },
        "gateway": {
            "answer_providers": dict(providers),
            "fallbacks": fallbacks,
            "cache_hits": cache_hits,
        },
        "by_category": {
            cat: block([r for r in rows if r["category"] == cat])
            for cat in sorted({r["category"] for r in rows})
        },
    }


def build_report(summary: dict[str, Any]) -> str:
    m = summary["meta"]
    o = summary["overall"]
    c = summary["citations"]
    f = summary["faithfulness"]
    man = summary["manual_review"]
    lat = summary["latency_ms"]
    cost = summary["cost_usd"]
    lines: list[str] = []
    lines.append("# Answer evaluation - measured results\n")
    lines.append(
        f"- Configuration: collection `{m['collection']}`, retrieval mode `{m['mode']}`, top_k={m['top_k']}, "
        f"answer model `{m['answer_model']}` (via llm-gateway, shadow prices), judge model `{m['judge_model']}`."
    )
    if m.get("iteration_note"):
        lines.append(f"- Iteration note: {m['iteration_note']}")
    lines.append(
        f"- Golden set: {summary['n']} hand-authored questions = {o['exact']['n']} exact + {o['paraphrase']['n']} "
        f"paraphrase + {o['unanswerable']['n']} unanswerable. Refusal rule: the model must reply `INSUFFICIENT_CONTEXT` "
        "when the sources do not answer the question; any other output is parsed as an answer with `[S#]` citations."
    )
    lines.append(
        "- Judge: one LLM-as-judge call on the strong tier grades each answered item against its *cited* sources only "
        "(faithful=false for unsupported claims or wrong numbers). Refusals are faithful by definition and are scored by rule "
        f"({f.get('rule_verdicts', 0)} rows, zero judge cost); judge output is JSON mode with a regex fallback for truncated JSON.\n"
    )
    rep = summary.get("citation_repair") or {}
    if rep.get("attempted") or rep.get("rerun"):
        rerun = rep.get("rerun")
        prefix = (
            f"Targeted repair ({rerun} previously uncited answered rows re-run; the other {summary['n'] - rerun} rows kept their v1 outputs)"
            if rerun
            else "Citation-repair retry"
        )
        lines.append(
            f"- {prefix}: with the strengthened citation prompt and temperature 0, {rep.get('direct_first_try', 0)} produced valid "
            f"`[S#]` citations on the first attempt; the {rep['attempted']} still lacking one were re-prompted once with a stricter "
            f"citation instruction, after which {rep['succeeded']} had valid citations, {rep['refused_after_repair']} became refusals "
            f"and {rep['still_uncited']} stayed uncited (retry cost ${rep['repair_cost_usd']:.4f}).\n"
        )

    lines.append("## Headline metrics\n")
    lines.append("| Metric | Value | Notes |")
    lines.append("|---|---|---|")
    lines.append(
        f"| Answer rate (answerable) | {pct(o['non_refusal_rate_answerable'])} ({o['answerable']['answered']}/{o['answerable']['n']}) | non-refusal on exact + paraphrase |"
    )
    lines.append(
        f"| Refusal accuracy (unanswerable) | {pct(o['refusal_accuracy_unanswerable'])} ({o['unanswerable']['refused']}/{o['unanswerable']['n']}) | correctly replied INSUFFICIENT_CONTEXT |"
    )
    lines.append(
        f"| Citation rate | {pct(c['citation_rate'])} ({c['has_citation']}/{c['answered_answerable']}) | answered items with at least one in-range [S#] citation |"
    )
    lines.append(
        f"| Citation evidence hit | {pct(c['citation_evidence_hit_rate'])} (95% CI [{pct(c['citation_evidence_hit_ci95'][0])}, {pct(c['citation_evidence_hit_ci95'][1])}]) | cited source text contains the question's verified evidence quote verbatim |"
    )
    lines.append(
        f"| Cited source is a gold doc | {pct(c['citation_any_gold_doc_rate'])} (95% CI [{pct(c['citation_any_gold_doc_ci95'][0])}, {pct(c['citation_any_gold_doc_ci95'][1])}]) | at least one citation comes from the question's gold document(s) |"
    )
    lines.append(f"| Invalid citation IDs | {c['invalid_citation_ids']} | `[S#]` referencing a source that was not provided |")
    lines.append(
        f"| Judge faithfulness (answered, answerable) | {pct(f['answerable_answered'].get('faithful_rate', 0.0))} "
        f"({f['answerable_answered'].get('faithful', 0)}/{f['answerable_answered'].get('n', 0)}) | every factual claim supported by its cited sources |"
    )
    lines.append(
        f"| Judge faithfulness (all answered) | {pct(f['answered'].get('faithful_rate', 0.0))} ({f['answered'].get('faithful', 0)}/{f['answered'].get('n', 0)}) | includes accidental answers to unanswerable questions |"
    )
    lines.append(
        f"| Judge faithfulness (all graded) | {pct(f['all'].get('faithful_rate', 0.0))} ({f['all'].get('faithful', 0)}/{f['all'].get('n', 0)}) | refusals count as faithful |"
    )
    if man.get("n"):
        lines.append(
            f"| Manual review agreement | {pct(man['agreement'])} ({man['agreements']}/{man['n']}), Cohen's kappa = {man['cohens_kappa']:.3f} | 30-item manual review vs judge |"
        )
    lines.append(
        f"| Decision accuracy (all items) | {pct(o['decision_accuracy_all'])} | answered answerable + refused unanswerable |"
    )
    lines.append("")

    lines.append("## Breakdown by question type\n")
    lines.append("| Type | n | Answered | Refused | Citation rate | Citation evidence hit | Gold-doc citation | Judge faithful (answered) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    by_type_answered_faith = f.get("by_type_answered", {})
    for t in ("exact", "paraphrase", "unanswerable"):
        b = o[t]
        jf = by_type_answered_faith.get(t, {})
        jf_s = pct(jf.get("faithful_rate", 0.0)) if jf.get("n") else "-"
        if b["answered"]:
            lines.append(
                f"| {t} | {b['n']} | {b['answered']} | {b['refused']} | {pct(b['citation_rate'])} | {pct(b['citation_evidence_hit_rate'])} | {pct(b['citation_any_gold_doc_rate'])} | {jf_s} |"
            )
        else:
            lines.append(f"| {t} | {b['n']} | {b['answered']} | {b['refused']} | - | - | - | - |")
    lines.append("")

    lines.append("## Latency and cost\n")
    lines.append("| Stage | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |")
    lines.append("|---|---|---|---|---|")
    for key, label in (
        ("total", "End-to-end answer (retrieval + LLM)"),
        ("retrieval", "Retrieval (embed + BM25/RRF + rerank [+ rewrite])"),
        ("llm_answer", "Answer generation (LLM only)"),
        ("judge", "Faithfulness judge (grading overhead)"),
    ):
        x = lat[key]
        lines.append(f"| {label} | {x['mean']:.1f} | {x['p50']:.1f} | {x['p95']:.1f} | {x['max']:.1f} |")
    lines.append("")
    lines.append(
        f"- Cost per query (answer path, shadow prices): ${cost['answer_per_query']:.6f} "
        f"(total ${cost['answer_total']:.4f} over {summary['n']} questions; rewrite ${cost['rewrite_total']:.4f})."
    )
    lines.append(
        f"- Judge cost: ${cost['judge_total']:.4f} total (${cost['judge_per_query']:.6f}/question) - evaluation overhead, not part of serving cost."
    )
    lines.append(
        f"- Gateway: answer providers {summary['gateway']['answer_providers']}, fallbacks {summary['gateway']['fallbacks']}, cache hits {summary['gateway']['cache_hits']}."
    )
    lines.append("")

    if man.get("n"):
        lines.append("## Manual faithfulness review and judge agreement\n")
        lines.append(
            f"Reviewer read each sampled answer and its cited sources against the judge rubric and recorded `human_label` "
            f"in `{man['labels_path']}` (notes included per item). Sample: n={man['n']}; human labels: "
            f"{man['human_faithful']} faithful / {man['human_unfaithful']} unfaithful; judge labels on the same items: "
            f"{man['judge_faithful_on_manual']} faithful / {man['judge_unfaithful_on_manual']} unfaithful."
        )
        lines.append(
            f"- Agreement: {pct(man['agreement'])} ({man['agreements']}/{man['n']}); Cohen's kappa: {man['cohens_kappa']:.3f}."
        )
        if man.get("disagreements"):
            lines.append("\nDisagreements (human vs judge):\n")
            lines.append("| ID | Type | Question | Human | Judge |")
            lines.append("|---|---|---|---|---|")
            for d in man["disagreements"]:
                q = d["question"].replace("|", "\\|")[:90]
                lines.append(f"| {d['id']} | {d['type']} | {q} | {d['human_label']} | {d['judge_label']} |")
        else:
            lines.append("- No disagreements between manual labels and the judge on the reviewed sample.")
        lines.append("")

    lines.append("## Failure modes and caveats\n")
    lines.append(
        f"- Generation errors: {o['errors']}; judge parse errors: {f['parse_errors']}; judge fallback parses: {f['fallback_parses']}; "
        f"judge missing: {f['judge_missing']}."
    )
    lines.append(
        f"- Judge refusal flags: {pct(f['all'].get('judge_refusal_rate', 0.0))} of graded answers were treated as refusals by the judge "
        f"(answer refusals: {o['all']['refused']}/{summary['n']}, scored by rule with faithful=true)."
    )
    lines.append(
        "- Faithfulness is judged only against the *cited* sources, so a wrong-but-well-cited claim can still pass; "
        "the citation evidence-hit metric and the manual review are the counterweights. See README for per-item error analysis."
    )
    lines.append("\n## Reproducing\n")
    lines.append("```powershell")
    lines.append("# from the workspace root, with llama.cpp models and the gateway on :8001 running")
    lines.append(".\\.venv\\Scripts\\python.exe hybrid-rag\\evals\\run_answer_eval.py")
    lines.append(".\\.venv\\Scripts\\python.exe hybrid-rag\\evals\\run_answer_eval.py --report-only")
    lines.append("```")
    lines.append(
        "\nRaw rows: `hybrid-rag/results/answer_runs.jsonl`; judge verdicts: `answer_judge.jsonl`; summary: `answer_summary.json`."
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", default=str(GOLDEN_PATH))
    parser.add_argument("--out-dir", default=str(RESULTS_DIR))
    parser.add_argument("--collection", default=None)
    parser.add_argument("--mode", default="hybrid_rerank")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--model", default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--max-tokens", type=int, default=180)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ids", nargs="*", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--rejudge", action="store_true", help="re-run judge verdicts over existing answer_runs.jsonl")
    parser.add_argument(
        "--repair-missing",
        action="store_true",
        help="archive v1, then re-run only answered rows lacking a valid citation (with citation repair) and re-judge all rows",
    )
    parser.add_argument("--no-citation-retry", action="store_true", help="disable the one-shot citation-repair retry")
    parser.add_argument("--manual-labels", default=str(MANUAL_LABELS_PATH))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = out_dir / "answer_runs.jsonl"
    judge_path = out_dir / "answer_judge.jsonl"
    items = load_jsonl(Path(args.golden))
    if args.ids:
        keep = set(args.ids)
        items = [it for it in items if it["id"] in keep]
    elif args.limit:
        # keep the golden ordering but interleave types deterministically for small smoke runs
        items = items[: args.limit]

    cfg = RagConfig.from_yaml()
    collection = args.collection or cfg.default_collection
    model = args.model or cfg.gateway.answer_model
    judge_model = args.judge_model or cfg.gateway.judge_model
    meta = {
        "collection": collection,
        "mode": args.mode,
        "top_k": args.top_k,
        "answer_model": model,
        "judge_model": judge_model,
        "max_tokens": args.max_tokens,
        "golden_path": str(Path(args.golden).relative_to(PROJECT_ROOT))
        if Path(args.golden).resolve().is_relative_to(PROJECT_ROOT)
        else args.golden,
    }

    meta_path = out_dir / "answer_meta.json"
    if args.report_only:
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rows = load_jsonl(runs_path)
    else:
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        svc = RagService(cfg)
        # warm up models/collection before timing
        svc.retrieve("warmup", collection=collection, mode="hybrid_rerank", top_k=4)
        if args.rejudge:
            rows = load_jsonl(runs_path)
            if not rows:
                sys.exit("no existing answer_runs.jsonl to re-judge")
        elif args.repair_missing:
            rows = load_jsonl(runs_path)
            if not rows:
                sys.exit("no existing answer_runs.jsonl to repair; run a full generation first")
            archive_dir = out_dir / "archive"
            archive_dir.mkdir(parents=True, exist_ok=True)
            for fname in ("answer_runs.jsonl", "answer_judge.jsonl", "answer_summary.json", "RESULTS_answer.md"):
                src = out_dir / fname
                if src.exists():
                    shutil.copyfile(src, archive_dir / f"{src.stem}_v1{src.suffix}")
            rows_by_id = {r["id"]: r for r in rows}
            target_ids = {r["id"] for r in rows if not r["refused"] and not r.get("has_citation")}
            print(f"[repair] re-running {len(target_ids)} answered rows with no valid citation", flush=True)
            for it in items:
                if it["id"] not in target_ids:
                    continue
                started = time.perf_counter()
                error = None
                try:
                    res = svc.answer(
                        it["question"],
                        collection=collection,
                        mode=args.mode,
                        top_k=args.top_k,
                        model=model,
                        max_tokens=args.max_tokens,
                        citation_retry=not args.no_citation_retry,
                    )
                except Exception as exc:  # noqa: BLE001
                    error = f"{type(exc).__name__}: {exc}"[:400]
                    res = error_result(error, (time.perf_counter() - started) * 1000.0)
                row = build_row(
                    it,
                    res,
                    collection=collection,
                    mode=args.mode,
                    top_k=args.top_k,
                    model=model,
                    wall_ms=(time.perf_counter() - started) * 1000.0,
                    error=error,
                )
                rows_by_id[it["id"]] = row
                rep = res.get("citation_repair") or {}
                print(
                    f"[repair] {it['id']} attempted={rep.get('attempted')} succeeded={rep.get('succeeded')} "
                    f"refused={row['refused']} cites={row['citation_ids']} wall_ms={row['wall_ms']:.0f}",
                    flush=True,
                )
            rows = [rows_by_id[r["id"]] for r in rows]
            write_jsonl(runs_path, rows)
            meta["repair_rerun"] = len(target_ids)
            meta["iteration_note"] = (
                f"v2 targeted repair, not a clean end-to-end re-run: {len(target_ids)} rows from the v1 run that were answered "
                f"without a valid [S#] citation were regenerated with the strengthened prompt + one-shot citation-repair retry; "
                f"the other {len(rows) - len(target_ids)} rows keep their v1 outputs. All {len(rows)} rows were freshly judged "
                "under the v2 judge prompt/rubric (strong, max_tokens=220, JSON mode); answer refusals are scored by rule "
                "(zero judge cost). v1 artifacts are archived under results/archive/."
            )
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        else:
            started = time.time()
            rows = run_generation(
                svc,
                items,
                runs_path,
                collection=collection,
                mode=args.mode,
                top_k=args.top_k,
                model=model,
                max_tokens=args.max_tokens,
                resume=args.resume,
                citation_retry=not args.no_citation_retry,
            )
            print(f"generation finished: {len(rows)} rows in {time.time() - started:.1f}s", flush=True)
        if args.generate_only and not (args.rejudge or args.repair_missing):
            verdicts = []
        else:
            verdicts = run_judge(
                svc,
                rows,
                judge_path,
                judge_model=judge_model,
                resume=args.resume and not (args.rejudge or args.repair_missing),
            )
        if not verdicts and judge_path.exists():
            verdicts = load_jsonl(judge_path)

    verdicts = load_jsonl(judge_path) if judge_path.exists() else []
    merged_rows = attach_verdicts(rows, verdicts)
    manual_labels = load_jsonl(Path(args.manual_labels)) if Path(args.manual_labels).exists() else []
    summary = summarize(merged_rows, meta, manual_labels)
    (out_dir / "answer_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    report = build_report(summary)
    (out_dir / "RESULTS_answer.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
