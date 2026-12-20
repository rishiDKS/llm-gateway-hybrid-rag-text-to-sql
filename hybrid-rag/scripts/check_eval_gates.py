"""Eval-regression gates for hybrid-rag over the committed, measured results.

CI cannot run the CPU model evals on every push (they need llama.cpp servers,
a running gateway, model weights and tens of minutes of CPU time), so the full
evals are run manually and their raw rows + summaries are committed under
results/. This script recomputes key aggregates from the raw JSONL rows (so the
numbers in the reports cannot drift from the evidence) and checks that every
measured metric is still at or above the floor recorded when the gate was set.

The workspace-level scripts/check_eval_gates.py runs these two RAG gates
together with the llm-gateway and data-analyst gates.

If you change a prompt, model, chunker or retrieval rule, re-run the relevant
eval and update (or tighten) the floors here only with the new measured report
in the same PR.

Usage:  python scripts/check_eval_gates.py [--json]
Exit 0 when every gate passes, 1 otherwise. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent

GATES: list[tuple[str, Callable[[], tuple[bool, str]]]] = []


def gate(name: str):
    def deco(fn: Callable[[], tuple[bool, str]]):
        GATES.append((name, fn))
        return fn

    return deco


def load_json(rel: str) -> Any:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def load_jsonl(rel: str) -> list[dict[str, Any]]:
    path = ROOT / rel
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def check(cond: bool, detail: str) -> tuple[bool, str]:
    return (bool(cond), detail)


def approx(actual: float, expected: float, tol: float = 1e-4) -> bool:
    return abs(actual - expected) <= tol



# ================================================================== hybrid-rag
@gate("rag/retrieval: ablation floors + raw row consistency")
def _rag_retrieval() -> tuple[bool, str]:
    summary = load_json("results/retrieval_summary.json")
    rows = load_jsonl("results/retrieval_runs.jsonl")
    s = summary
    ok = (
        s["k8s_docs/bm25"]["recall@5"] >= 0.93
        and s["k8s_docs/dense"]["recall@5"] >= 0.95
        and s["k8s_docs/hybrid"]["ndcg@10"] >= s["k8s_docs/dense"]["ndcg@10"]  # RRF > dense alone
        and s["k8s_docs/hybrid_rerank"]["ndcg@10"] >= 0.93
        and s["k8s_docs/hybrid_rerank"]["evidence_hit@5"] >= 0.90
        and s["k8s_docs/hybrid_rerank"]["evidence_hit@5"] > s["k8s_docs/hybrid"]["evidence_hit@5"]
        and s["k8s_docs/hybrid_rerank_rewrite"]["recall@5"] >= 0.95
        and s["k8s_docs_fixed/hybrid_rerank"]["recall@5"] >= 0.97
        and len(rows) == 102 * 9
        and all(r["n"] == 102 for r in s.values())
    )
    return check(
        ok,
        f"dense R@5 {s['k8s_docs/dense']['recall@5']:.1%}, hybrid nDCG {s['k8s_docs/hybrid']['ndcg@10']:.3f}, "
        f"rerank nDCG {s['k8s_docs/hybrid_rerank']['ndcg@10']:.3f} evidence@5 {s['k8s_docs/hybrid_rerank']['evidence_hit@5']:.1%}, "
        f"rows {len(rows)}",
    )


def _cohen_kappa(pairs: list[tuple[str, str]]) -> float:
    """Cohen's kappa for two categorical raters (kept local so the gate stays stdlib-only)."""
    n = len(pairs)
    if not n:
        return 0.0
    cats = sorted({a for a, _ in pairs} | {b for _, b in pairs})
    po = sum(1 for a, b in pairs if a == b) / n
    pe = sum(
        (sum(1 for a, _ in pairs if a == c) / n) * (sum(1 for _, b in pairs if b == c) / n) for c in cats
    )
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


# Floors for the answer eval, set from the final measured run (v2). The v1 run is
# archived under hybrid-rag/results/archive/ and its numbers are reported in the README.
ANSWER_FLOORS = {
    "citation_rate": 0.90,            # measured 98.0% (v1 before remediation: 76.5%, archived)
    "citation_evidence_hit_rate": 0.70,  # measured 81.2%
    "refusal_accuracy_unanswerable": 0.75,  # measured 83.3%
    "non_refusal_rate_answerable": 0.95,    # measured 99.0%
    "faithful_answered": 0.85,        # measured 93.3%
    "cohens_kappa": 0.20,             # measured 0.280 on the 30-item review (80% raw agreement)
}


@gate("rag/answer: citations, refusal, judge, manual review (recomputed from rows)")
def _rag_answer() -> tuple[bool, str]:
    summary = load_json("results/answer_summary.json")
    rows = load_jsonl("results/answer_runs.jsonl")
    verdict_rows = load_jsonl("results/answer_judge.jsonl")
    labels = load_jsonl("evals/manual_faithfulness_labels.jsonl")
    verdicts = {v["id"]: v for v in verdict_rows}
    o = summary["overall"]
    c = summary["citations"]
    f = summary["faithfulness"]
    man = summary["manual_review"]

    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]
    answered = [r for r in answerable if not r.get("refused")]
    refused_rows = [r for r in rows if r.get("refused")]
    graded_answered = [r for r in answered if verdicts.get(r["id"], {}).get("faithful") is not None]

    def rate(num: int, den: int) -> float:
        return num / den if den else 0.0

    rec = {
        "errors": sum(1 for r in rows if r.get("error")),
        "citation_rate": rate(sum(1 for r in answered if r.get("citation_ids")), len(answered)),
        "evidence_hit": rate(sum(1 for r in answered if r.get("citation_evidence_hit")), len(answered)),
        "gold_doc": rate(sum(1 for r in answered if r.get("citation_any_gold_doc")), len(answered)),
        "invalid_ids": sum(len(r.get("invalid_citation_ids", [])) for r in rows),
        "refusal_acc": rate(sum(1 for r in unanswerable if r.get("refused")), len(unanswerable)),
        "non_refusal": rate(len(answered), len(answerable)),
        "faithful_answered": rate(sum(1 for r in graded_answered if verdicts[r["id"]]["faithful"]), len(graded_answered)),
        "rule_verdicts": sum(1 for v in verdict_rows if v.get("method") == "rule"),
        "llm_verdicts": sum(1 for v in verdict_rows if v.get("method", "llm") != "rule"),
        "parse_errors": sum(1 for v in verdict_rows if v.get("parse_error")),
        "fallback_parses": sum(1 for v in verdict_rows if v.get("parsed_fallback")),
        "judge_missing": sum(1 for r in rows if verdicts.get(r["id"], {}).get("faithful") is None),
        "rule_cost_zero": all(float(v.get("cost_usd") or 0.0) == 0.0 for v in verdict_rows if v.get("method") == "rule"),
        "refusals_faithful": all(verdicts.get(r["id"], {}).get("faithful") is True for r in refused_rows),
    }

    pairs: list[tuple[str, str]] = []
    for lab in labels:
        v = verdicts.get(lab["id"])
        if v and v.get("faithful") is not None and lab.get("human_label") in {"faithful", "unfaithful"}:
            pairs.append((lab["human_label"], "faithful" if v["faithful"] else "unfaithful"))
    kappa = round(_cohen_kappa(pairs), 4)
    agree = sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else 0.0

    summary_matches = (
        len(rows) == 120
        and len({r["id"] for r in rows}) == 120
        and summary["n"] == 120
        and approx(rec["citation_rate"], c["citation_rate"])
        and approx(rec["evidence_hit"], c["citation_evidence_hit_rate"])
        and approx(rec["gold_doc"], c["citation_any_gold_doc_rate"])
        and rec["invalid_ids"] == c["invalid_citation_ids"]
        and approx(rec["refusal_acc"], o["refusal_accuracy_unanswerable"])
        and approx(rec["non_refusal"], o["non_refusal_rate_answerable"])
        and approx(rec["faithful_answered"], f["answerable_answered"]["faithful_rate"])
        and rec["rule_verdicts"] == len(refused_rows) == f["rule_verdicts"]
        and rec["llm_verdicts"] == len(rows) - len(refused_rows)
        and rec["parse_errors"] == f["parse_errors"]
        and rec["judge_missing"] == 0 == f["judge_missing"]
        and man.get("n") == len(labels) == len(pairs) == 30
        and len({lab["id"] for lab in labels}) == 30
        and all(lab.get("reviewer") and lab.get("notes") for lab in labels)
        and approx(man.get("cohens_kappa"), kappa)
        and approx(man.get("agreement"), agree)
    )
    floors_ok = (
        rec["errors"] == 0
        and rec["citation_rate"] >= ANSWER_FLOORS["citation_rate"]
        and rec["evidence_hit"] >= ANSWER_FLOORS["citation_evidence_hit_rate"]
        and rec["invalid_ids"] <= 2
        and rec["refusal_acc"] >= ANSWER_FLOORS["refusal_accuracy_unanswerable"]
        and rec["non_refusal"] >= ANSWER_FLOORS["non_refusal_rate_answerable"]
        and rec["faithful_answered"] >= ANSWER_FLOORS["faithful_answered"]
        and rec["parse_errors"] <= 2
        and rec["fallback_parses"] <= 6
        and rec["rule_cost_zero"]
        and rec["refusals_faithful"]
        and kappa >= ANSWER_FLOORS["cohens_kappa"]
    )
    return check(
        summary_matches and floors_ok,
        f"citation {rec['citation_rate']:.1%}, evidence hit {rec['evidence_hit']:.1%}, gold-doc {rec['gold_doc']:.1%}, "
        f"refusal acc {rec['refusal_acc']:.1%}, non-refusal {rec['non_refusal']:.1%}, "
        f"faithful(answered) {rec['faithful_answered']:.1%}, rule verdicts {rec['rule_verdicts']}, "
        f"parse errors {rec['parse_errors']}, kappa {kappa:.3f}; "
        f"summary_consistent={summary_matches}, floors={floors_ok}",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    results: list[dict[str, Any]] = []
    for name, fn in GATES:
        try:
            ok, detail = fn()
        except FileNotFoundError as exc:
            ok, detail = False, f"missing evidence file: {exc.filename or exc}"
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, f"error: {type(exc).__name__}: {exc}"
        results.append({"gate": name, "ok": ok, "detail": detail})
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            print(f"[{'PASS' if r['ok'] else 'FAIL'}] {r['gate']} :: {r['detail']}")
    failed = [r for r in results if not r["ok"]]
    print(f"\n{len(results) - len(failed)}/{len(results)} gates passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
