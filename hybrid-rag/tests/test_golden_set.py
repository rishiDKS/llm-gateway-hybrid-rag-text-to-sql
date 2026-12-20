"""Golden-set integrity tests: the shipped validator must pass and catch tampering."""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALS_DIR = PROJECT_ROOT / "evals"
sys.path.insert(0, str(EVALS_DIR))

import validate_golden  # noqa: E402

GOLDEN = EVALS_DIR / "golden_set.jsonl"


def test_shipped_golden_set_is_valid_with_expected_distribution():
    report = validate_golden.validate(GOLDEN)
    assert report["ok"], report["errors"][:10]
    assert report["total"] == 120
    assert report["types"] == {"exact": 42, "paraphrase": 60, "unanswerable": 18}
    assert report["corpus_docs"] == 169
    assert report["unique_docs"] >= 60


def test_golden_set_items_have_unique_ids_and_sane_fields():
    items = [json.loads(line) for line in GOLDEN.open(encoding="utf-8") if line.strip()]
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids)) == 120
    for it in items:
        assert it["question"].strip() and it["reference_answer"].strip()
        if it["type"] == "unanswerable":
            assert it.get("unanswerable_kind") in {
                "off_topic",
                "hosted_service_specific",
                "hosted_service_pricing",
                "absent_operation",
                "absent_feature",
            }
            assert it["gold_doc_ids"] == [] and it["evidence"] == []
        else:
            assert it["gold_doc_ids"] and it["evidence"]
            for ev in it["evidence"]:
                assert len(ev["quote"]) >= 20


def test_validator_catches_tampered_quote_and_wrong_gold_doc(tmp_path):
    items = [json.loads(line) for line in GOLDEN.open(encoding="utf-8") if line.strip()]
    # 1) perturb an evidence quote so it is no longer verbatim
    tampered = [dict(it) for it in items]
    first_answerable = next(it for it in tampered if it["type"] != "unanswerable")
    first_answerable["evidence"] = [dict(first_answerable["evidence"][0], quote="this sentence is definitely not in the kubernetes docs")]
    p1 = tmp_path / "tampered_quote.jsonl"
    with p1.open("w", encoding="utf-8") as f:
        for it in tampered:
            f.write(json.dumps(it) + "\n")
    r1 = validate_golden.validate(p1)
    assert not r1["ok"]
    assert any("quote not found verbatim" in e for e in r1["errors"])

    # 2) point a gold doc at a nonexistent document
    broken = [dict(it) for it in items]
    target = next(it for it in broken if it["type"] != "unanswerable")
    target["gold_doc_ids"] = ["no__such__doc"]
    p2 = tmp_path / "bad_gold_doc.jsonl"
    with p2.open("w", encoding="utf-8") as f:
        for it in broken:
            f.write(json.dumps(it) + "\n")
    r2 = validate_golden.validate(p2)
    assert not r2["ok"]
    assert any("not in corpus" in e for e in r2["errors"])
