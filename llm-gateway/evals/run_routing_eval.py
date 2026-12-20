"""Measure cost/quality/latency of routing policies on the 100-request workload.

Prerequisites:
  - four gateway instances running on ports 8011-8014 (see scripts/start_gateways.py):
      always_strong : GATEWAY_POLICY=always_strong, cache off
      always_cheap  : GATEWAY_POLICY=always_cheap,  cache off
      routed        : GATEWAY_POLICY=routed,        cache off
      routed_cache  : GATEWAY_POLICY=routed,        cache on
  - upstream providers (llama.cpp strong/cheap) healthy.

The script sends requests sequentially, records every response, and writes:
  results/routing_requests.jsonl   one row per (policy, request)
  results/routing_summary.json     aggregated table + CIs + metadata
  results/RESULTS_routing.md       markdown report

Raw responses are kept so extraction/grading can be re-run offline without
re-generating (`--grade-only`).
"""

from __future__ import annotations

import argparse
import sys
import json
import random
import re
import statistics
import time
from pathlib import Path
from typing import Any

import httpx

from platform_shared.metrics import bootstrap_ci, percentile

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE.parent / "results"

API_KEY = "sk-local-dev"
POLICIES = ["always_strong", "always_cheap", "routed", "routed_cache"]
DEFAULT_URLS = {
    "always_strong": "http://127.0.0.1:8011/v1",
    "always_cheap": "http://127.0.0.1:8012/v1",
    "routed": "http://127.0.0.1:8013/v1",
    "routed_cache": "http://127.0.0.1:8014/v1",
}
MAX_TOKENS = {"sentiment": 8, "topic": 8, "math": 420}
# Grading protocol (fixed before running the eval):
#   1. Look for "Final answer:" lines and take the first number written after
#      the marker (so "Final answer: 25 pounds" and "Final answer: $1,200" parse).
#   2. If no marker line, fall back to the last \boxed{...} number.
#   3. Otherwise the item is graded incorrect. We do not guess from bare text.
FINAL_LINE_RE = re.compile(r"final answer\s*[:=]\s*(.*)", re.IGNORECASE)
BOXED_RE = re.compile(r"\\boxed\{\s*\$?\s*(-?[\d,]+(?:\.\d+)?)\s*\}")
NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_label(content: str, valid_labels: list[str]) -> str | None:
    text = (content or "").strip().lower()
    best_pos = None
    best_label = None
    for label in valid_labels:
        pos = text.find(label.lower())
        if pos >= 0 and (best_pos is None or pos < best_pos):
            best_pos = pos
            best_label = label
    return best_label


def extract_number(content: str) -> str | None:
    text = content or ""
    lines = FINAL_LINE_RE.findall(text)
    for line in reversed(lines):
        nums = NUMBER_RE.findall(line)
        if nums:
            return nums[0].replace(",", "").strip()
    boxed = BOXED_RE.findall(text)
    if boxed:
        return boxed[-1].replace(",", "").strip()
    return None


def grade(task: dict[str, Any], content: str) -> tuple[str | None, bool]:
    if task["validator"] == "label":
        pred = extract_label(content, task["valid_labels"])
        return pred, pred is not None and pred.lower() == str(task["expected"]).lower()
    pred = extract_number(content)
    if pred is None:
        return None, False
    try:
        ok = abs(float(pred) - float(str(task["expected"]).replace(",", ""))) < 1e-6
    except ValueError:
        ok = pred == str(task["expected"])
    return pred, ok


def load_tasks() -> dict[str, dict[str, Any]]:
    tasks = {}
    with (DATA / "routing_tasks.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                t = json.loads(line)
                tasks[t["id"]] = t
    return tasks


def load_workload() -> dict[str, Any]:
    return json.loads((DATA / "routing_workload.json").read_text(encoding="utf-8"))


def run_policy(policy: str, url: str, tasks: dict[str, dict], workload: dict, *, timeout_s: float = 300.0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    total = len(workload["request_task_ids"])
    with httpx.Client(base_url=url.rstrip("/"), headers={"Authorization": f"Bearer {API_KEY}"}, timeout=timeout_s) as client:
        health = client.get((url[:-3] if url.endswith("/v1") else url) + "/health")
        health.raise_for_status()
        h = health.json()
        print(f"[{policy}] connected: cache={h.get('cache', {}).get('enabled')} policy={h.get('policy')}", flush=True)
        for idx, task_id in enumerate(workload["request_task_ids"]):
            task = tasks[task_id]
            is_repeat = task_id in seen
            seen.add(task_id)
            payload = {
                "model": "auto",
                "messages": task["messages"],
                "temperature": 0.0,
                "max_tokens": MAX_TOKENS[task["category"]],
            }
            started = time.perf_counter()
            err = None
            try:
                r = client.post("/chat/completions", json=payload)
                latency_ms = (time.perf_counter() - started) * 1000.0
                status = r.status_code
                headers = {k.lower(): v for k, v in r.headers.items()}
                if status == 200:
                    data = r.json()
                    content = data["choices"][0]["message"].get("content") or ""
                    finish = data["choices"][0].get("finish_reason")
                    usage = data.get("usage") or {}
                    meta = data.get("gateway") or {}
                else:
                    err = r.text[:500]
                    content, finish, usage, meta = "", None, {}, {}
            except Exception as exc:  # noqa: BLE001
                latency_ms = (time.perf_counter() - started) * 1000.0
                status, headers, err, content, finish, usage, meta = 0, {}, f"{type(exc).__name__}: {exc}", "", None, {}, {}
            pred, correct = grade(task, content) if status == 200 else (None, False)
            row = {
                "policy": policy,
                "index": idx,
                "task_id": task_id,
                "category": task["category"],
                "difficulty": task["difficulty"],
                "is_repeat": is_repeat,
                "expected": task["expected"],
                "status": status,
                "content": content,
                "finish_reason": finish,
                "prediction": pred,
                "correct": bool(correct),
                "provider": headers.get("x-gateway-provider"),
                "served_by": headers.get("x-gateway-served-by"),
                "cache_hit": headers.get("x-gateway-cache-hit") == "true",
                "cache_match": headers.get("x-gateway-cache-match"),
                "route_reason": headers.get("x-gateway-route-reason"),
                "fallback_used": headers.get("x-gateway-fallback-used") == "true",
                "attempts": int(headers.get("x-gateway-attempts") or 0),
                "cost_usd": float(headers.get("x-gateway-cost-usd") or 0.0),
                "latency_ms": round(latency_ms, 2),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "gateway_meta": meta,
                "error": err,
            }
            rows.append(row)
            mark = "OK " if correct else ("HIT" if row["cache_hit"] else "BAD")
            if idx % 10 == 0 or idx == total - 1 or not correct:
                done = idx + 1
                acc = sum(1 for x in rows if x["correct"]) / done
                spent = sum(x["cost_usd"] for x in rows)
                print(
                    f"[{policy}] {done:3d}/{total} acc={acc:.2%} cost=${spent:.6f} "
                    f"{task_id} {mark} {row['provider']} {row['latency_ms']/1000:.1f}s",
                    flush=True,
                )
    return rows


def summarize_policy(rows: list[dict[str, Any]], workload: dict) -> dict[str, Any]:
    n = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    unique_rows = [r for r in rows if not r["is_repeat"]]
    acc = correct / n if n else 0.0
    unique_acc = sum(1 for r in unique_rows if r["correct"]) / len(unique_rows) if unique_rows else 0.0
    lat = [r["latency_ms"] for r in rows]
    by_cat: dict[str, dict[str, Any]] = {}
    for cat in ("sentiment", "topic", "math"):
        cat_rows = [r for r in rows if r["category"] == cat]
        c_correct = sum(1 for r in cat_rows if r["correct"])
        by_cat[cat] = {
            "n": len(cat_rows),
            "correct": c_correct,
            "accuracy": round(c_correct / len(cat_rows), 4) if cat_rows else 0.0,
            "avg_latency_ms": round(statistics.mean([r["latency_ms"] for r in cat_rows]), 1) if cat_rows else 0.0,
            "total_cost_usd": round(sum(r["cost_usd"] for r in cat_rows), 6),
        }
    providers: dict[str, int] = {}
    for r in rows:
        key = "cache" if r["cache_hit"] else str(r["provider"])
        providers[key] = providers.get(key, 0) + 1
    cost = sum(r["cost_usd"] for r in rows)
    return {
        "requests": n,
        "correct": correct,
        "accuracy": round(acc, 4),
        "unique_tasks": len(unique_rows),
        "unique_accuracy": round(unique_acc, 4),
        "cost_usd": round(cost, 6),
        "avg_cost_per_request_usd": round(cost / n, 8) if n else 0.0,
        "cost_per_correct_usd": round(cost / correct, 6) if correct else None,
        "latency_ms": {
            "mean": round(statistics.mean(lat), 1) if lat else 0.0,
            "p50": round(percentile(lat, 50), 1),
            "p95": round(percentile(lat, 95), 1),
            "p99": round(percentile(lat, 99), 1),
            "total_s": round(sum(lat) / 1000.0, 1),
        },
        "by_category": by_cat,
        "providers": providers,
        "cache_hits": sum(1 for r in rows if r["cache_hit"]),
        "fallbacks": sum(1 for r in rows if r["fallback_used"]),
        "errors": sum(1 for r in rows if r["status"] != 200),
        "avg_completion_tokens": round(statistics.mean([r["completion_tokens"] for r in rows]), 1) if rows else 0.0,
    }


def paired_bootstrap(rows_a: list[dict], rows_b: list[dict], *, n_resamples: int = 2000, seed: int = 0) -> dict[str, float]:
    """Paired bootstrap of accuracy difference over request slots."""
    a = [1.0 if r["correct"] else 0.0 for r in rows_a]
    b = [1.0 if r["correct"] else 0.0 for r in rows_b]
    assert len(a) == len(b), "policies must have the same number of rows"
    diffs = [x - y for x, y in zip(a, b)]
    point = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    samples = []
    for _ in range(n_resamples):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        samples.append(s / n)
    samples.sort()
    return {"point": point, "lo": samples[int(0.025 * (n_resamples - 1))], "hi": samples[int(0.975 * (n_resamples - 1))]}


def build_report(summary: dict[str, Any], meta: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Routing evaluation - measured results\n")
    lines.append(f"- Workload: {meta['num_requests']} requests = {meta['unique_tasks']} unique tasks + {meta['num_repeats']} exact repeats (seed {meta['seed']})")
    lines.append("- Tasks: 30 SST-2 sentiment, 25 AG News topic, 25 GSM8K math (public validation/test splits)")
    lines.append("- Models: strong = Qwen2.5-3B-Instruct Q4_K_M (CPU, llama.cpp); cheap = Qwen2.5-1.5B-Instruct Q4_K_M")
    lines.append("- Costs are **shadow prices** ($2/$8 per 1M tokens strong, $0.15/$0.60 cheap); local inference is not billed per token.")
    lines.append("- Decoding: temperature 0, max_tokens 420 math / 8 classification; sequential requests; cold cache except routed+cache.\n")
    lines.append("## Headline table\n")
    lines.append("| Policy | Accuracy | Correct/requests | Total shadow cost | Avg cost/request | Cost per correct answer | Mean latency (s) | p95 latency (s) | Cache hits | Strong/cheap/cache requests |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for policy in POLICIES:
        p = summary["policies"][policy]
        prov = p["providers"]
        split = f"{prov.get('strong', 0)}/{prov.get('cheap', 0)}/{prov.get('cache', 0)}"
        cpc = f"${p['cost_per_correct_usd']:.5f}" if p["cost_per_correct_usd"] is not None else "n/a"
        lines.append(
            f"| {policy} | {p['accuracy']:.1%} | {p['correct']}/{p['requests']} | ${p['cost_usd']:.6f} | "
            f"${p['avg_cost_per_request_usd']:.6f} | {cpc} | {p['latency_ms']['mean']/1000:.2f} | {p['latency_ms']['p95']/1000:.2f} | "
            f"{p['cache_hits']} | {split} |"
        )
    lines.append("\n## Accuracy by category (request slots; includes exact repeats)\n")
    any_p = summary["policies"][POLICIES[0]]["by_category"]
    n_s, n_t, n_m = any_p["sentiment"]["n"], any_p["topic"]["n"], any_p["math"]["n"]
    lines.append(f"| Policy | Sentiment ({n_s}) | Topic ({n_t}) | Math ({n_m}) | Sentiment cost | Topic cost | Math cost |")
    lines.append("|---|---|---|---|---|---|---|")
    for policy in POLICIES:
        p = summary["policies"][policy]["by_category"]
        lines.append(
            f"| {policy} | {p['sentiment']['accuracy']:.1%} ({p['sentiment']['correct']}/{p['sentiment']['n']}) | "
            f"{p['topic']['accuracy']:.1%} ({p['topic']['correct']}/{p['topic']['n']}) | "
            f"{p['math']['accuracy']:.1%} ({p['math']['correct']}/{p['math']['n']}) | "
            f"${p['sentiment']['total_cost_usd']:.5f} | ${p['topic']['total_cost_usd']:.5f} | ${p['math']['total_cost_usd']:.5f} |"
        )
    lines.append("\n## Cost savings vs always-strong (same workload and models)\n")
    base = summary["policies"]["always_strong"]["cost_usd"]
    base_acc = summary["policies"]["always_strong"]["accuracy"]
    for policy in POLICIES:
        p = summary["policies"][policy]
        save = (1 - p["cost_usd"] / base) * 100 if base else 0.0
        lines.append(
            f"- **{policy}**: saves {save:.1f}% of shadow cost vs always-strong; accuracy {p['accuracy']:.1%} vs {base_acc:.1%} "
            f"(delta {100*(p['accuracy']-base_acc):+.1f} pp)."
        )
    lines.append("\n## Uncertainty\n")
    ci = summary["accuracy_ci_95"]
    for policy in POLICIES:
        lo, hi = ci[policy]
        lines.append(f"- {policy} accuracy 95% bootstrap CI: [{lo:.1%}, {hi:.1%}] (n=100, 2000 resamples).")
    for key, label in (
        ("accuracy_diff_routed_vs_always_cheap", "Routed - always-cheap"),
        ("accuracy_diff_routed_vs_always_strong", "Routed - always-strong"),
    ):
        if key in summary:
            d = summary[key]
            lines.append(
                f"- {label} accuracy difference: {100*d['point']:+.1f} pp, 95% CI [{100*d['lo']:+.1f}, {100*d['hi']:+.1f}] pp (paired bootstrap, 100 slots)."
            )
    lines.append("\n## Reproducibility\n")
    lines.append("- Commands and environment: see `llm-gateway/README.md` (Eval section).")
    lines.append(f"- Raw rows: `llm-gateway/results/routing_requests.jsonl`; summary: `routing_summary.json`; generated: {meta['finished_at']}.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("--urls", nargs="*", help="policy=url pairs; defaults to the four local eval gateway ports")
    parser.add_argument("--policies", nargs="*", default=POLICIES)
    parser.add_argument("--grade-only", action="store_true")
    parser.add_argument("--raw", default=str(RESULTS / "routing_requests.jsonl"))
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks()
    workload = load_workload()
    raw_path = Path(args.raw)
    urls = dict(DEFAULT_URLS)
    for pair in args.urls or []:
        k, v = pair.split("=", 1)
        urls[k] = v

    rows: list[dict[str, Any]] = []
    if args.grade_only:
        if raw_path.exists():
            with raw_path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rows.append(json.loads(line))
        for r in rows:
            task = tasks[r["task_id"]]
            pred, ok = grade(task, r.get("content", ""))
            r["prediction"], r["correct"] = pred, bool(ok)
    else:
        with raw_path.open("w", encoding="utf-8") as f:
            for policy in args.policies:
                policy_rows = run_policy(policy, urls[policy], tasks, workload)
                for r in policy_rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                rows.extend(policy_rows)

    by_policy: dict[str, list[dict]] = {p: [] for p in POLICIES}
    for r in rows:
        by_policy.setdefault(r["policy"], []).append(r)
    summary: dict[str, Any] = {
        "policies": {p: summarize_policy(by_policy[p], workload) for p in POLICIES if by_policy.get(p)},
        "accuracy_ci_95": {},
        "workload": {
            "num_requests": workload["num_requests"],
            "unique_tasks": workload["unique_tasks"],
            "repeat_tasks": len(workload["repeat_task_ids"]),
        },
    }
    for p, prows in by_policy.items():
        if prows:
            vals = [1.0 if r["correct"] else 0.0 for r in prows]
            summary["accuracy_ci_95"][p] = list(bootstrap_ci(vals, seed=42))
    for key, a_name, b_name in (
        ("accuracy_diff_routed_vs_always_cheap", "routed", "always_cheap"),
        ("accuracy_diff_routed_vs_always_strong", "routed", "always_strong"),
    ):
        if by_policy.get(a_name) and by_policy.get(b_name):
            a = sorted(by_policy[a_name], key=lambda r: r["index"])
            b = sorted(by_policy[b_name], key=lambda r: r["index"])
            summary[key] = paired_bootstrap(a, b)

    meta = {
        "num_requests": workload["num_requests"],
        "unique_tasks": workload["unique_tasks"],
        "num_repeats": len(workload["repeat_task_ids"]),
        "seed": workload["seed"],
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "urls": urls,
    }
    summary["meta"] = meta
    (RESULTS / "routing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if all(by_policy.get(p) for p in POLICIES):
        report = build_report(summary, meta)
        (RESULTS / "RESULTS_routing.md").write_text(report, encoding="utf-8")
        print(report)
    else:
        print(json.dumps({k: v for k, v in summary.items() if k != "meta"}, indent=2)[:3000])


if __name__ == "__main__":
    main()
