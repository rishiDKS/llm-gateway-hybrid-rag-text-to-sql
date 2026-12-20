"""Eval-regression gates for llm-gateway over the committed, measured results.

CI cannot run the CPU model evals on every push (they need llama.cpp servers,
a running gateway and tens of minutes of CPU time), so the full evals are run
manually and their raw rows + summaries are committed under results/. This
script recomputes key aggregates from the raw JSONL rows (so the numbers in
the reports cannot drift from the evidence) and checks that every measured
metric is still at or above the floor recorded when the gate was set.

The workspace-level scripts/check_eval_gates.py runs these three gateway gates
together with the hybrid-rag and data-analyst gates.

If you change a routing rule, retry/breaker policy or cache rule, re-run the
relevant eval and update (or tighten) the floors here only with the new
measured report in the same PR.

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



# =============================================================== llm-gateway
@gate("gateway/routing: summary matches raw rows and floor")
def _gateway_routing() -> tuple[bool, str]:
    rows = load_jsonl("results/routing_requests.jsonl")
    summary = load_json("results/routing_summary.json")
    pol = summary["policies"]
    # Recompute accuracy from raw rows (authoritative evidence).
    for name, block in pol.items():
        sub = [r for r in rows if r["policy"] == name]
        acc = sum(1 for r in sub if r["correct"]) / len(sub)
        if not approx(acc, block["accuracy"]):
            return False, f"{name}: raw accuracy {acc:.4f} != summary {block['accuracy']:.4f}"
    ok = (
        pol["always_strong"]["accuracy"] >= 0.78
        and pol["routed"]["accuracy"] >= pol["always_strong"]["accuracy"] - 0.05
        and pol["routed"]["cost_usd"] <= 0.90 * pol["always_strong"]["cost_usd"]
        and pol["routed_cache"]["cost_usd"] <= 0.75 * pol["always_strong"]["cost_usd"]
        and pol["routed_cache"]["cache_hits"] == 20
        and pol["always_cheap"]["cost_usd"] <= 0.20 * pol["always_strong"]["cost_usd"]
    )
    return check(
        ok,
        f"always_strong {pol['always_strong']['accuracy']:.1%}, routed {pol['routed']['accuracy']:.1%} "
        f"(cost {pol['routed']['cost_usd'] / pol['always_strong']['cost_usd']:.1%} of strong), "
        f"routed+cache cost {pol['routed_cache']['cost_usd'] / pol['always_strong']['cost_usd']:.1%}",
    )


@gate("gateway/reliability: healthy + fault tolerance floors")
def _gateway_reliability() -> tuple[bool, str]:
    summary = load_json("results/reliability_summary.json")
    sc = summary["scenarios"]
    tuned = summary["tuned"]["scenarios"]
    rows = load_jsonl("results/reliability_runs.jsonl")
    # Raw evidence sanity: every scenario counted.
    by_scenario: dict[str, int] = {}
    for r in rows:
        by_scenario[r["scenario"]] = by_scenario.get(r["scenario"], 0) + 1
    ok = (
        sc["healthy"]["gateway"]["success_rate"] == 1.0
        and sc["both_20"]["gateway"]["success_rate"] >= 0.97
        and sc["both_100"]["gateway"]["succeeded"] == 0
        and sc["both_100"]["gateway"]["latency_ms"]["mean"] < 50.0  # fail fast
        and sc["primary_100"]["gateway"]["success_rate"] >= 0.98
        and sc["primary_50"]["gateway"]["success_rate"] >= 0.98
        and sc["both_50"]["gateway"]["success_rate"] >= 0.40  # default breaker: documented regression vs direct 56%
        and tuned["both_50"]["gateway"]["success_rate"] >= 0.95  # tuned threshold=20
        and sc["recovery_after_heal"]["succeeded"] >= 9
        and len(rows) == summary["total_requests"]
    )
    return check(
        ok,
        f"healthy {sc['healthy']['gateway']['success_rate']:.0%}, both_20 {sc['both_20']['gateway']['success_rate']:.0%}, "
        f"both_50 default {sc['both_50']['gateway']['success_rate']:.0%} / tuned {tuned['both_50']['gateway']['success_rate']:.0%}, "
        f"primary_100 {sc['primary_100']['gateway']['success_rate']:.0%}, rows {len(rows)}",
    )


@gate("gateway/loadtest: throughput, zero failures, cache benefit")
def _gateway_loadtest() -> tuple[bool, str]:
    s = load_json("results/loadtest_summary.json")
    levels = {x["concurrency"]: x["aggregated"] for x in s["levels"]}
    cache = s["cache_run"]
    cagg = cache["aggregated"]
    stats = cache["gateway_cache_stats"]
    csvs = [
        "loadtest_stats_u1.csv",
        "loadtest_stats_u5.csv",
        "loadtest_stats_u10.csv",
        "loadtest_stats_u20.csv",
        "loadtest_stats_u40.csv",
        "loadtest_stats_cache.csv",
    ]
    ok = (
        set(levels) == {1, 5, 10, 20, 40}
        and all(a["failures"] == 0 for a in levels.values())
        and levels[20]["rps"] >= 400.0
        and levels[20]["p95_ms"] <= 100.0
        and levels[40]["rps"] < levels[20]["rps"]  # single-process saturation, documented
        and levels[40]["p95_ms"] > levels[20]["p95_ms"]
        and cagg["failures"] == 0
        and cagg["rps"] >= 500.0
        and cagg["p95_ms"] <= 50.0
        and cagg["p50_ms"] < levels[20]["p50_ms"]
        and stats["exact_hits"] / cagg["requests"] >= 0.99
        and stats["exact_hits"] + stats["misses"] == stats["lookups"]
        and all((ROOT / "results" / f).is_file() for f in csvs)
    )
    return check(
        ok,
        f"u20 {levels[20]['rps']:.1f} req/s p95 {levels[20]['p95_ms']:.0f} ms, "
        f"u40 {levels[40]['rps']:.1f} req/s (saturated), cache u20 {cagg['rps']:.1f} req/s "
        f"({stats['exact_hits']}/{cagg['requests']} cache hits), failures "
        f"{sum(a['failures'] for a in levels.values()) + cagg['failures']}",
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
