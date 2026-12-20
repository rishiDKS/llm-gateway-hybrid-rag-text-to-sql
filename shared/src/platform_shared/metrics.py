"""Evaluation metrics shared by all three projects."""

from __future__ import annotations

import math
import random
from typing import Iterable, Sequence


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile (same convention as numpy's default)."""
    if not values:
        return 0.0
    if not 0 <= p <= 100:
        raise ValueError("p must be between 0 and 100")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def summarize_latencies(latencies_ms: Sequence[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    vals = [float(x) for x in latencies_ms]
    return {
        "mean": round(sum(vals) / len(vals), 2),
        "p50": round(percentile(vals, 50), 2),
        "p90": round(percentile(vals, 90), 2),
        "p95": round(percentile(vals, 95), 2),
        "p99": round(percentile(vals, 99), 2),
        "max": round(max(vals), 2),
    }


def recall_at_k(ranked_ids: Iterable[str], relevant_ids: Iterable[str], k: int) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    retrieved = list(ranked_ids)[:k]
    return len(set(retrieved) & relevant) / len(relevant)


def mrr(ranked_ids: Iterable[str], relevant_ids: Iterable[str]) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    for idx, item in enumerate(ranked_ids, start=1):
        if item in relevant:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_ids: Iterable[str], relevant_ids: Iterable[str], k: int) -> float:
    """Binary-relevance nDCG@k with the usual 1/log2(rank+1) discount."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    ranked = list(ranked_ids)[:k]
    dcg = 0.0
    seen: set[str] = set()
    for idx, item in enumerate(ranked, start=1):
        # A document retrieved twice (or shown in two chunks) is credited once, at its best rank.
        if item in relevant and item not in seen:
            dcg += 1.0 / math.log2(idx + 1)
        seen.add(item)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def bootstrap_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean of `values`."""
    vals = [float(v) for v in values]
    if not vals:
        return (0.0, 0.0)
    if len(vals) == 1:
        return (vals[0], vals[0])
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_resamples):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += vals[rng.randrange(n)]
        means.append(sample_sum / n)
    alpha = (1.0 - confidence) / 2.0
    return (
        round(percentile(means, alpha * 100.0), 4),
        round(percentile(means, (1.0 - alpha) * 100.0), 4),
    )


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    return numerator / denominator if denominator else default


def cohens_kappa(labels_a: Sequence, labels_b: Sequence) -> float:
    """Cohen's kappa for two raters with categorical labels."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Rater label lists must have the same length")
    n = len(labels_a)
    if n == 0:
        return 0.0
    categories = sorted(set(labels_a) | set(labels_b), key=str)
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    expected = 0.0
    for cat in categories:
        pa = sum(1 for a in labels_a if a == cat) / n
        pb = sum(1 for b in labels_b if b == cat) / n
        expected += pa * pb
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)
