"""Build the deterministic 100-request routing workload from public datasets.

Run once (requires network + `datasets`) to regenerate `data/routing_tasks.jsonl`
and `data/routing_workload.json`. The generated files are committed so the eval
itself does not need network access or the `datasets` package.

Composition (80 unique tasks):
  - 30 SST-2 sentiment (easy, classification)
  - 25 AG News topic (easy, classification; 4 labels)
  - 25 GSM8K math word problems (hard, multi-step reasoning)
Requests (100): every unique task once + 20 exact repeats (10/5/5), shuffled.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SEED = 42
N_SENTIMENT, N_TOPIC, N_MATH, N_REPEAT = 30, 25, 25, 20

SENTIMENT_SYSTEM = (
    "Classify the sentiment of the movie review as exactly one word: positive or negative. "
    "Reply with that word only."
)
TOPIC_SYSTEM = (
    "Classify the news item into exactly one topic. Topics: World = international politics and events; "
    "Sports = athletics and games; Business = companies, markets, finance, economy; "
    "Technology = science, computers, internet, software. Reply with only the topic word."
)
MATH_SYSTEM = (
    "Solve the math word problem carefully. Show brief steps, then end with a line exactly like "
    "\"Final answer: <number>\".\n"
    "Example 1:\n"
    "A store sells notebooks for $3 each. Mia buys 4 notebooks and pays with a $20 bill. How much change does she get?\n"
    "Mia spends 4 * 3 = $12. Change = 20 - 12 = $8.\n"
    "Final answer: 8\n"
    "Example 2:\n"
    "A tank holds 40 liters of water. It is 3/4 full, then 5 liters leak out. How many liters remain?\n"
    "40 * 3/4 = 30 liters. 30 - 5 = 25 liters.\n"
    "Final answer: 25"
)
TOPIC_LABELS = ["World", "Sports", "Business", "Technology"]


def main() -> None:
    from datasets import load_dataset

    DATA.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    tasks: list[dict] = []

    sst = load_dataset("stanfordnlp/sst2", split="validation")
    sst_idx = sorted(rng.sample(range(len(sst)), N_SENTIMENT))
    for n, idx in enumerate(sst_idx):
        row = sst[idx]
        gold = "positive" if int(row["label"]) == 1 else "negative"
        tasks.append(
            {
                "id": f"sst2-{idx}",
                "category": "sentiment",
                "difficulty": "easy",
                "messages": [
                    {"role": "system", "content": SENTIMENT_SYSTEM},
                    {"role": "user", "content": str(row["sentence"]).strip()},
                ],
                "expected": gold,
                "validator": "label",
                "valid_labels": ["positive", "negative"],
                "source": "stanfordnlp/sst2 validation",
            }
        )

    ag = load_dataset("fancyzhx/ag_news", split="test")
    ag_idx = sorted(rng.sample(range(len(ag)), N_TOPIC))
    for idx in ag_idx:
        row = ag[idx]
        gold = TOPIC_LABELS[int(row["label"])]
        tasks.append(
            {
                "id": f"agnews-{idx}",
                "category": "topic",
                "difficulty": "easy",
                "messages": [
                    {"role": "system", "content": TOPIC_SYSTEM},
                    {"role": "user", "content": str(row["text"]).strip()},
                ],
                "expected": gold,
                "validator": "label",
                "valid_labels": TOPIC_LABELS,
                "source": "fancyzhx/ag_news test",
            }
        )

    gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_idx = sorted(rng.sample(range(len(gsm)), N_MATH))
    for idx in gsm_idx:
        row = gsm[idx]
        gold = str(row["answer"]).split("####")[-1].strip().replace(",", "")
        tasks.append(
            {
                "id": f"gsm8k-{idx}",
                "category": "math",
                "difficulty": "hard",
                "messages": [
                    {"role": "system", "content": MATH_SYSTEM},
                    {"role": "user", "content": str(row["question"]).strip()},
                ],
                "expected": gold,
                "validator": "number",
                "source": "openai/gsm8k test",
            }
        )

    rng.shuffle(tasks)  # deterministic order; grouped only by id/category metadata
    with (DATA / "routing_tasks.jsonl").open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    # Repeats: evenly sample each category so cache hits are not concentrated in one task type.
    by_cat: dict[str, list[str]] = {}
    for t in tasks:
        by_cat.setdefault(t["category"], []).append(t["id"])
    repeat_ids: list[str] = []
    for cat, want in (("sentiment", 10), ("topic", 5), ("math", 5)):
        ids = by_cat[cat]
        step = max(1, len(ids) // want)
        repeat_ids.extend(ids[::step][:want])
    repeat_ids = repeat_ids[:N_REPEAT]
    workload_ids = [t["id"] for t in tasks] + repeat_ids
    rng.shuffle(workload_ids)
    workload = {
        "seed": SEED,
        "unique_tasks": len(tasks),
        "num_requests": len(workload_ids),
        "repeat_task_ids": repeat_ids,
        "request_task_ids": workload_ids,
        "datasets": {
            "sentiment": "stanfordnlp/sst2 validation",
            "topic": "fancyzhx/ag_news test",
            "math": "openai/gsm8k main test",
        },
    }
    (DATA / "routing_workload.json").write_text(json.dumps(workload, indent=2), encoding="utf-8")
    cats: dict[str, int] = {}
    for t in tasks:
        cats[t["category"]] = cats.get(t["category"], 0) + 1
    print(f"wrote {len(tasks)} tasks {cats} and {len(workload_ids)} requests; repeats={len(repeat_ids)}")


if __name__ == "__main__":
    main()
