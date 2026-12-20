"""Ingest Spider schema documents and train-only few-shot examples into Project 2 (hybrid-rag).

Project 3 never imports Project 2 internals: documents are POSTed to the RAG
service's public HTTP ingestion endpoint (`/v1/collections/{name}/ingest`).

Collections created:
  * `spider_schema`   - one whole-document chunk per database (166 docs): DB name,
                        table names and CREATE TABLE DDL straight from SQLite.
  * `spider_examples` - 7,000 Spider *train* question/SQL pairs (never validation
                        or test), one whole-document chunk per pair.

Usage (from the workspace root, with hybrid-rag serving on :8002):
    .\\.venv\\Scripts\\python.exe data-analyst\\scripts\\ingest_spider.py
    .\\.venv\\Scripts\\python.exe data-analyst\\scripts\\ingest_spider.py --schema-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyst.config import AnalystConfig  # noqa: E402
from analyst.spider import SpiderCatalog, example_docs  # noqa: E402


def _post_ingest(
    client: httpx.Client,
    base_url: str,
    collection: str,
    documents: list[dict],
    *,
    strategy: str,
    source: str,
    timeout_s: float,
) -> dict:
    if not documents:
        raise ValueError(f"no documents for collection {collection}")
    # Keep request bodies bounded so a single huge JSON payload cannot stall the
    # server; collections are replaced by repeated ingest calls per chunk batch?
    # No: ingest replaces the collection, so it must be one call. 7k short docs
    # (~2.5 MB JSON) is well within uvicorn's limits.
    r = client.post(
        f"{base_url.rstrip('/')}/v1/collections/{collection}/ingest",
        json={
            "documents": documents,
            "strategy": strategy,
            "window_tokens": 512,
            "overlap_tokens": 0,
            "source": source,
        },
        timeout=timeout_s,
    )
    if r.status_code != 200:
        raise RuntimeError(f"ingest {collection} failed ({r.status_code}): {r.text[:500]}")
    return r.json()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--rag-base-url", default=None)
    parser.add_argument("--skip-schema", action="store_true")
    parser.add_argument("--skip-examples", action="store_true")
    parser.add_argument("--examples-limit", type=int, default=None, help="debug only: cap train examples")
    parser.add_argument("--timeout-s", type=float, default=1800.0)
    args = parser.parse_args()

    cfg = AnalystConfig.from_yaml(args.config)
    base_url = args.rag_base_url or cfg.rag.base_url
    spider_dir = cfg.spider_path
    if not (spider_dir / "spider_data" / "database").exists():
        sys.exit(f"Spider databases not found under {spider_dir}; set SPIDER_DIR or run scripts/bootstrap.py")

    with httpx.Client() as client:
        try:
            health = client.get(f"{base_url.rstrip('/')}/health", timeout=5.0).json()
        except Exception as exc:  # noqa: BLE001
            sys.exit(f"hybrid-rag is not reachable at {base_url}: {exc}. Start it first (see hybrid-rag/README.md).")
        print(f"connected to {health.get('service')} at {base_url}; collections={[c['name'] for c in health.get('collections', [])]}")

        summary: dict = {"rag_base_url": base_url, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}

        if not args.skip_schema:
            catalog = SpiderCatalog(spider_dir)
            docs = catalog.schema_docs()
            t0 = time.perf_counter()
            res = _post_ingest(
                client,
                base_url,
                cfg.rag.schema_collection,
                docs,
                strategy="whole",
                source="spider_schema",
                timeout_s=args.timeout_s,
            )
            meta = res.get("meta", {})
            summary["schema"] = {
                "collection": cfg.rag.schema_collection,
                "num_docs": meta.get("num_docs"),
                "num_chunks": meta.get("num_chunks"),
                "strategy": meta.get("strategy"),
                "avg_chunk_tokens": meta.get("avg_chunk_tokens"),
                "seconds": round(time.perf_counter() - t0, 2),
            }
            print(f"[schema] {cfg.rag.schema_collection}: {summary['schema']}", flush=True)

        if not args.skip_examples:
            t0 = time.perf_counter()
            docs = example_docs(spider_dir)
            if args.examples_limit:
                docs = docs[: args.examples_limit]
            print(f"[examples] built {len(docs)} train-only example docs in {time.perf_counter() - t0:.1f}s; embedding...", flush=True)
            t1 = time.perf_counter()
            res = _post_ingest(
                client,
                base_url,
                cfg.rag.examples_collection,
                docs,
                strategy="whole",
                source="spider_train_examples",
                timeout_s=args.timeout_s,
            )
            meta = res.get("meta", {})
            summary["examples"] = {
                "collection": cfg.rag.examples_collection,
                "num_docs": meta.get("num_docs"),
                "num_chunks": meta.get("num_chunks"),
                "strategy": meta.get("strategy"),
                "avg_chunk_tokens": meta.get("avg_chunk_tokens"),
                "seconds": round(time.perf_counter() - t1, 2),
            }
            print(f"[examples] {cfg.rag.examples_collection}: {summary['examples']}", flush=True)

        collections = client.get(f"{base_url.rstrip('/')}/v1/collections", timeout=30.0).json()
        summary["collections"] = [
            c for c in collections.get("collections", []) if c in {cfg.rag.schema_collection, cfg.rag.examples_collection}
        ]
        summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        out_dir = ROOT / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ingest_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
