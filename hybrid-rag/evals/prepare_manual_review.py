"""Build the 30-item manual review pack for the faithfulness judge.

Samples deterministically (seed 7) from `results/answer_runs.jsonl` +
`results/answer_judge.jsonl`, stratified so the sample contains answered exact,
answered paraphrase and unanswerable (refused / not refused) rows. The pack
shows the question, the answer, the cited source text, the reference answer,
the verified evidence quotes and the judge verdict *side by side with a
rubric*. The human labeler writes `hybrid-rag/evals/manual_faithfulness_labels.jsonl`
with keys: id, human_label ("faithful" | "unfaithful"), notes, reviewer.

Usage:
    python hybrid-rag/evals/prepare_manual_review.py
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
PACK_PATH = PROJECT_ROOT / "evals" / "manual_review_pack.jsonl"

RUBRIC = (
    "Label faithful if (a) the answer is a refusal and the model was right or wrong to refuse does not matter for "
    "faithfulness (refusals are faithful by rubric), or (b) every factual claim in the answer is supported by the "
    "text of the sources it cites. Unsupported extra facts, wrong numbers, or claims absent from the cited sources "
    "=> unfaithful. Judge only against the cited sources shown, not outside knowledge."
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", default=str(RESULTS_DIR / "answer_runs.jsonl"))
    parser.add_argument("--judge", default=str(RESULTS_DIR / "answer_judge.jsonl"))
    parser.add_argument("--out", default=str(PACK_PATH))
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.answers))
    verdicts = {v["id"]: v for v in load_jsonl(Path(args.judge))}
    if not rows:
        raise SystemExit("no answer rows found; run run_answer_eval.py first")

    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["type"] == "unanswerable":
            strata["unanswerable_refused" if r["refused"] else "unanswerable_answered"].append(r)
        elif r["refused"]:
            strata["answerable_refused"].append(r)
        else:
            strata[r["type"]].append(r)

    rng = random.Random(args.seed)
    # Allocation for 30: 12 exact answered, 11 paraphrase answered, 3 unanswerable
    # (refused), 2 from any remaining refusal/unanswered-unanswerable strata, 2 extra
    # from answered items (preferring ones the judge marked unfaithful if any exist).
    wanted: list[tuple[str, int]] = [
        ("exact", 12),
        ("paraphrase", 11),
        ("unanswerable_refused", 3),
        ("answerable_refused", 1),
        ("unanswerable_answered", 1),
        ("_extra", 2),
    ]
    picked: list[dict[str, Any]] = []
    used: set[str] = set()

    def take(stratum: str, k: int) -> None:
        pool = [r for r in strata.get(stratum, []) if r["id"] not in used]
        rng.shuffle(pool)
        for r in pool[:k]:
            picked.append(r)
            used.add(r["id"])

    for stratum, k in wanted:
        if stratum == "_extra":
            # balance: include judge/answer disagreements if any exist, else more paraphrase
            remaining = [
                r
                for r in rows
                if r["id"] not in used and r["type"] != "unanswerable" and not r["refused"]
            ]
            disagree = [
                r
                for r in remaining
                if verdicts.get(r["id"], {}).get("faithful") is False
            ]
            rng.shuffle(disagree)
            rng.shuffle(remaining)
            extra = disagree[:k] + [r for r in remaining if r not in disagree[:k]]
            for r in extra[:k]:
                picked.append(r)
                used.add(r["id"])
            continue
        take(stratum, k)

    # top up to n from any unused rows if a stratum was short
    if len(picked) < args.n:
        rest = [r for r in rows if r["id"] not in used]
        rng.shuffle(rest)
        picked.extend(rest[: args.n - len(picked)])

    picked.sort(key=lambda r: r["id"])
    pack_rows = []
    for r in picked:
        v = verdicts.get(r["id"], {})
        pack_rows.append(
            {
                "id": r["id"],
                "type": r["type"],
                "category": r["category"],
                "question": r["question"],
                "answer": r["answer"],
                "refused": r["refused"],
                "reference_answer": r["reference_answer"],
                "cited_sources": [
                    {
                        "id": c["id"],
                        "doc_id": c["doc_id"],
                        "title": c["title"],
                        "section": c.get("section", ""),
                        "text": c["text"],
                    }
                    for c in r.get("citations", [])
                ],
                "retrieved_sources": r.get("sources", []),
                "evidence_quotes": r.get("evidence_quotes", []),
                "judge_verdict": {
                    "faithful": v.get("faithful"),
                    "refused": v.get("refused"),
                    "reason": v.get("reason", ""),
                },
                "rubric": RUBRIC,
            }
        )
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as f:
        for p in pack_rows:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"wrote {len(pack_rows)} review items to {out}")
    counts: dict[str, int] = defaultdict(int)
    for p in pack_rows:
        counts[p["type"] + ("_refused" if p["refused"] else "")] += 1
    print("strata:", dict(counts))


if __name__ == "__main__":
    main()
