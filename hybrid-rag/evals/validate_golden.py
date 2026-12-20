"""Validate hybrid-rag/evals/golden_set.jsonl.

Checks:
  * unique ids, expected fields and type distribution
  * question/reference_answer non-empty
  * answerable items: gold doc ids exist in the corpus, evidence quotes occur
    verbatim (whitespace-normalised) inside the referenced cleaned document
  * unanswerable items: no gold docs/evidence

Usage:
    python hybrid-rag/evals/validate_golden.py [--golden PATH] [--json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.config import RagConfig  # noqa: E402
from rag.corpus import load_k8s_documents  # noqa: E402

EXPECTED_TYPES = {"exact": 42, "paraphrase": 60, "unanswerable": 18}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def validate(golden_path: Path, corpus_dir: Path | None = None) -> dict:
    cfg = RagConfig.from_yaml()
    docs = {d["doc_id"]: d for d in load_k8s_documents(corpus_dir or cfg.corpus_path)}
    errors: list[str] = []
    items: list[dict] = []
    with golden_path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as exc:
                errors.append(f"line {lineno}: invalid JSON ({exc})")
    seen: set[str] = set()
    type_counts: Counter[str] = Counter()
    doc_coverage: set[str] = set()
    for it in items:
        qid = it.get("id", f"<line {len(seen)}>")
        if qid in seen:
            errors.append(f"{qid}: duplicate id")
        seen.add(qid)
        kind = it.get("type")
        type_counts[kind] += 1
        if kind not in EXPECTED_TYPES:
            errors.append(f"{qid}: unknown type {kind!r}")
        for field in ("question", "reference_answer", "category"):
            if not str(it.get(field, "")).strip():
                errors.append(f"{qid}: empty {field}")
        if kind == "unanswerable":
            if it.get("gold_doc_ids") or it.get("evidence"):
                errors.append(f"{qid}: unanswerable item must not have gold docs/evidence")
            continue
        gold = it.get("gold_doc_ids") or []
        evidence = it.get("evidence") or []
        if not gold or not evidence:
            errors.append(f"{qid}: answerable item needs gold_doc_ids and evidence")
            continue
        for doc_id in gold:
            if doc_id not in docs:
                errors.append(f"{qid}: gold doc {doc_id!r} not in corpus")
            else:
                doc_coverage.add(doc_id)
        for ev in evidence:
            doc_id = ev.get("doc_id")
            quote = norm(ev.get("quote", ""))
            if doc_id not in docs:
                errors.append(f"{qid}: evidence doc {doc_id!r} not in corpus")
                continue
            if doc_id not in gold:
                errors.append(f"{qid}: evidence doc {doc_id!r} missing from gold_doc_ids")
            if len(quote) < 20:
                errors.append(f"{qid}: evidence quote too short ({len(quote)} chars)")
            if quote.lower() not in norm(docs[doc_id]["text"]).lower():
                errors.append(f"{qid}: quote not found verbatim in {doc_id}: {quote[:90]!r}")
    for kind, expected in EXPECTED_TYPES.items():
        if type_counts.get(kind, 0) != expected:
            errors.append(f"type {kind}: expected {expected}, found {type_counts.get(kind, 0)}")
    return {
        "golden_path": str(golden_path),
        "total": len(items),
        "types": dict(type_counts),
        "unique_docs": len(doc_coverage),
        "corpus_docs": len(docs),
        "errors": errors,
        "ok": not errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", default=str(PROJECT_ROOT / "evals" / "golden_set.jsonl"))
    parser.add_argument("--corpus-dir", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = validate(Path(args.golden), Path(args.corpus_dir) if args.corpus_dir else None)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"golden set: {report['golden_path']}")
        print(f"items: {report['total']}  types: {report['types']}")
        print(f"docs covered: {report['unique_docs']}/{report['corpus_docs']}")
        if report["errors"]:
            print(f"ERRORS ({len(report['errors'])}):")
            for e in report["errors"]:
                print("  -", e)
        else:
            print("OK: all evidence quotes verified verbatim against the cleaned corpus")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
