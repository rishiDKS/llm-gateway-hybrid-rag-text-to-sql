"""RagService: retrieval + answers + dynamic collection ingestion."""

from __future__ import annotations

import re
import time
from typing import Any

from .answer import (
    generate_answer,
    judge_record,
    make_gateway_client,
    rewrite_query,
)
from .config import RagConfig
from .embedder import Embedder, Reranker
from .index import build_plain_collection, read_collection_meta
from .retrieval import RetrievalEngine

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
REWRITE_MODES = {"hybrid_rerank", "hybrid_rerank_rewrite"}


class RagService:
    def __init__(
        self,
        cfg: RagConfig | None = None,
        *,
        engine: RetrievalEngine | None = None,
    ) -> None:
        self.cfg = cfg or RagConfig.from_yaml()
        self.engine = engine or RetrievalEngine(self.cfg)
        self.started_at = time.time()

    # ---------- retrieval ----------
    def retrieve(
        self,
        query: str,
        *,
        collection: str | None = None,
        mode: str = "hybrid_rerank",
        top_k: int | None = None,
        candidate_k: int | None = None,
        rerank_k: int | None = None,
        filters: dict[str, Any] | None = None,
        rewrite: bool | None = None,
    ) -> dict[str, Any]:
        do_rewrite = mode == "hybrid_rerank_rewrite" or bool(rewrite)
        if do_rewrite and mode not in REWRITE_MODES:
            raise ValueError("rewrite is only supported with hybrid_rerank / hybrid_rerank_rewrite")
        if do_rewrite and mode == "hybrid_rerank":
            mode = "hybrid_rerank_rewrite"
        variants: list[str] = []
        rewrite_info: dict[str, Any] | None = None
        if do_rewrite:
            client = make_gateway_client(self.cfg)
            variants, rewrite_info = rewrite_query(client, query, model=self.cfg.gateway.rewrite_model)
        result = self.engine.retrieve(
            query,
            collection=collection or self.cfg.default_collection,
            mode=mode,
            top_k=top_k,
            candidate_k=candidate_k,
            rerank_k=rerank_k,
            filters=filters,
            rewritten_queries=variants if do_rewrite else None,
            rewrite_info=rewrite_info,
        )
        if rewrite_info is not None:
            result["latency_ms"]["rewrite_ms"] = rewrite_info["latency_ms"]
            result["latency_ms"]["total_ms"] = round(
                result["latency_ms"]["total_ms"] + result["latency_ms"].get("rewrite_ms", 0.0), 2
            )
            result["rewrite_info"] = rewrite_info
        return result

    # ---------- answers ----------
    def answer(
        self,
        query: str,
        *,
        collection: str | None = None,
        mode: str = "hybrid_rerank",
        top_k: int = 4,
        rewrite: bool | None = None,
        model: str | None = None,
        max_tokens: int = 180,
        citation_retry: bool = True,
    ) -> dict[str, Any]:
        retrieval = self.retrieve(
            query,
            collection=collection,
            mode=mode,
            top_k=top_k,
            rewrite=rewrite,
        )
        hits = retrieval["hits"]
        client = make_gateway_client(self.cfg)
        answer_model = model or self.cfg.gateway.answer_model
        generated = generate_answer(
            client,
            query,
            hits,
            model=answer_model,
            max_tokens=max_tokens,
            citation_retry=citation_retry,
        )
        rewrite_cost = 0.0
        if retrieval.get("rewrite_info"):
            rewrite_cost = float(retrieval["rewrite_info"].get("cost_usd") or 0.0)
        answer_cost = float((generated.get("gateway") or {}).get("cost_usd") or 0.0)
        total_latency = retrieval["latency_ms"]["total_ms"] + float(generated.get("llm_latency_ms") or 0.0)
        return {
            "query": query,
            "collection": retrieval["collection"],
            "mode": retrieval["mode"],
            "top_k": top_k,
            "rewrite": retrieval["rewrite"],
            "queries": retrieval["queries"],
            "rewrite_info": retrieval.get("rewrite_info"),
            "answer": generated["answer"],
            "raw_answer": generated.get("raw_answer", ""),
            "refused": generated["refused"],
            "citation_ids": generated["citation_ids"],
            "citations": generated["citations"],
            "invalid_citation_ids": generated["invalid_citation_ids"],
            "sources": hits,
            "gateway": generated.get("gateway"),
            "citation_repair": generated.get("citation_repair"),
            "error": generated.get("error"),
            "cost_usd": round(rewrite_cost + answer_cost, 8),
            "retrieval_latency_ms": retrieval["latency_ms"]["total_ms"],
            "llm_latency_ms": generated.get("llm_latency_ms", 0.0),
            "total_latency_ms": round(total_latency, 2),
        }

    def judge(self, query: str, answer_record: dict[str, Any], *, model: str | None = None) -> dict[str, Any]:
        # Rubric: a configured refusal has no sources to check and is faithful by
        # definition. Score it by rule (zero cost) instead of asking the judge model.
        if answer_record.get("refused"):
            return {
                "faithful": True,
                "refused": True,
                "reason": "configured refusal (INSUFFICIENT_CONTEXT); faithful by rubric, scored by rule",
                "parse_error": False,
                "parsed_fallback": False,
                "method": "rule",
                "provider": "rule",
                "cost_usd": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "latency_ms": 0.0,
                "raw": "",
                "error": None,
            }
        client = make_gateway_client(self.cfg)
        return judge_record(client, query, answer_record, model=model or self.cfg.gateway.judge_model)

    # ---------- ingestion ----------
    def ingest(
        self,
        name: str,
        documents: list[dict[str, Any]],
        *,
        strategy: str = "fixed",
        window_tokens: int = 220,
        overlap_tokens: int = 40,
        source: str = "api-ingest",
    ) -> dict[str, Any]:
        if not _NAME_RE.match(name):
            raise ValueError("invalid collection name")
        if strategy not in {"fixed", "whole"}:
            raise ValueError("strategy must be 'fixed' or 'whole'")
        if not documents:
            raise ValueError("documents must not be empty")
        for doc in documents:
            if "id" not in doc or "text" not in doc:
                raise ValueError("each document needs id and text")
        self.cfg.index_path.mkdir(parents=True, exist_ok=True)
        meta = build_plain_collection(
            name,
            documents,
            self.engine.embedder,
            index_dir=self.cfg.index_path,
            embedding_model=self.cfg.embedding_model,
            strategy=strategy,
            window_tokens=window_tokens,
            overlap_tokens=overlap_tokens,
            source=source,
        )
        self.engine.invalidate(name)
        return meta

    # ---------- health ----------
    def health(self) -> dict[str, Any]:
        collections = []
        for name in self.engine.collection_names():
            meta = read_collection_meta(self.cfg.index_path, name) or {}
            collections.append(
                {
                    "name": name,
                    "num_docs": meta.get("num_docs"),
                    "num_chunks": meta.get("num_chunks"),
                    "strategy": meta.get("strategy"),
                    "avg_chunk_tokens": meta.get("avg_chunk_tokens"),
                    "built_at": meta.get("built_at"),
                }
            )
        return {
            "status": "ok",
            "service": "hybrid-rag",
            "collections": collections,
            "default_collection": self.cfg.default_collection,
            "embedding_model": self.cfg.embedding_model,
            "reranker_model": self.cfg.reranker_model,
            "rrf_k": self.cfg.rrf_k,
            "gateway_base_url": self.cfg.gateway.base_url,
            "uptime_s": round(time.time() - self.started_at, 2),
        }
