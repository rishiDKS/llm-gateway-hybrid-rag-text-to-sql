# Routing evaluation - measured results

- Workload: 100 requests = 80 unique tasks + 20 exact repeats (seed 42)
- Tasks: 30 SST-2 sentiment, 25 AG News topic, 25 GSM8K math (public validation/test splits)
- Models: strong = Qwen2.5-3B-Instruct Q4_K_M (CPU, llama.cpp); cheap = Qwen2.5-1.5B-Instruct Q4_K_M
- Costs are **shadow prices** ($2/$8 per 1M tokens strong, $0.15/$0.60 cheap); local inference is not billed per token.
- Decoding: temperature 0, max_tokens 420 math / 8 classification; sequential requests; cold cache except routed+cache.

## Headline table

| Policy | Accuracy | Correct/requests | Total shadow cost | Avg cost/request | Cost per correct answer | Mean latency (s) | p95 latency (s) | Cache hits | Strong/cheap/cache requests |
|---|---|---|---|---|---|---|---|---|---|
| always_strong | 83.0% | 83/100 | $0.065380 | $0.000654 | $0.00079 | 3.94 | 14.59 | 0 | 100/0/0 |
| always_cheap | 69.0% | 69/100 | $0.005090 | $0.000051 | $0.00007 | 2.29 | 9.34 | 0 | 0/100/0 |
| routed | 82.0% | 82/100 | $0.053664 | $0.000537 | $0.00065 | 6.53 | 28.39 | 0 | 33/67/0 |
| routed_cache | 80.0% | 80/100 | $0.044049 | $0.000440 | $0.00055 | 2.88 | 12.65 | 20 | 27/53/20 |

## Accuracy by category (request slots; includes exact repeats)

| Policy | Sentiment (40) | Topic (30) | Math (30) | Sentiment cost | Topic cost | Math cost |
|---|---|---|---|---|---|---|
| always_strong | 87.5% (35/40) | 73.3% (22/30) | 86.7% (26/30) | $0.00539 | $0.00775 | $0.05224 |
| always_cheap | 87.5% (35/40) | 66.7% (20/30) | 46.7% (14/30) | $0.00040 | $0.00058 | $0.00410 |
| routed | 87.5% (35/40) | 66.7% (20/30) | 90.0% (27/30) | $0.00040 | $0.00176 | $0.05150 |
| routed_cache | 87.5% (35/40) | 66.7% (20/30) | 83.3% (25/30) | $0.00031 | $0.00135 | $0.04239 |

## Cost savings vs always-strong (same workload and models)

- **always_strong**: saves 0.0% of shadow cost vs always-strong; accuracy 83.0% vs 83.0% (delta +0.0 pp).
- **always_cheap**: saves 92.2% of shadow cost vs always-strong; accuracy 69.0% vs 83.0% (delta -14.0 pp).
- **routed**: saves 17.9% of shadow cost vs always-strong; accuracy 82.0% vs 83.0% (delta -1.0 pp).
- **routed_cache**: saves 32.6% of shadow cost vs always-strong; accuracy 80.0% vs 83.0% (delta -3.0 pp).

## Uncertainty

- always_strong accuracy 95% bootstrap CI: [76.0%, 90.0%] (n=100, 2000 resamples).
- always_cheap accuracy 95% bootstrap CI: [60.0%, 78.0%] (n=100, 2000 resamples).
- routed accuracy 95% bootstrap CI: [74.0%, 89.0%] (n=100, 2000 resamples).
- routed_cache accuracy 95% bootstrap CI: [72.0%, 87.0%] (n=100, 2000 resamples).
- Routed - always-cheap accuracy difference: +13.0 pp, 95% CI [+6.0, +20.0] pp (paired bootstrap, 100 slots).
- Routed - always-strong accuracy difference: -1.0 pp, 95% CI [-6.0, +4.0] pp (paired bootstrap, 100 slots).

## Reproducibility

- Commands and environment: see `llm-gateway/README.md` (Eval section).
- Raw rows: `llm-gateway/results/routing_requests.jsonl`; summary: `routing_summary.json`; generated: 2026-12-19T10:03:43Z.
