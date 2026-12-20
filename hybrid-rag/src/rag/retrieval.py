"""Retrieval engine: BM25, dense, RRF fusion, cross-encoder rerank, multi-query."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
from rank_bm25 import BM25Okapi

from .config import RagConfig
from .embedder import Embedder, Reranker
from .index import read_collection_meta

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_SPLIT_RE = re.compile(r"[-_/]+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Tokenizer shared by BM25 indexing and querying.

    Splits camelCase and hyphenated identifiers so `readinessProbe` and
    `readiness probe` match, and `kube-proxy` matches `kube proxy`.
    """
    text = _CAMEL_RE.sub(r"\1 \2", text or "")
    text = _SPLIT_RE.sub(" ", text).lower()
    return [t for t in _TOKEN_RE.findall(text) if len(t) > 1]


def rrf_fuse(ranked_lists: list[list[int]], *, k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: sum 1/(k + rank) with 1-based ranks."""
    scores: dict[int, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, idx in enumerate(ranked, start=1):
            scores[idx] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Collection:
    """Loaded collection: chunk records, normalized embeddings and BM25 index."""

    def __init__(self, name: str, coll_dir: Path) -> None:
        self.name = name
        self.dir = coll_dir
        self.meta = read_collection_meta(coll_dir.parent, name) or {}
        self.chunks: list[dict[str, Any]] = []
        with (coll_dir / "chunks.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.chunks.append(json.loads(line))
        self.embeddings = np.load(coll_dir / "embeddings.npy").astype(np.float32)
        if self.embeddings.shape[0] != len(self.chunks):
            raise ValueError(
                f"collection {name}: {self.embeddings.shape[0]} embeddings for {len(self.chunks)} chunks"
            )
        corpus_tokens = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None
        self.load_s = 0.0

    def __len__(self) -> int:
        return len(self.chunks)

    def matches_filter(self, chunk: dict[str, Any], filters: dict[str, Any] | None) -> bool:
        if not filters:
            return True
        meta = chunk.get("metadata") or {}
        for key, value in filters.items():
            actual = meta.get(key, chunk.get(key))
            if isinstance(value, (list, tuple, set)):
                if actual not in value:
                    return False
            elif actual != value:
                return False
        return True

    def bm25_search(
        self, query: str, limit: int, filters: dict[str, Any] | None = None
    ) -> list[tuple[int, float]]:
        if self.bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        eligible = [i for i in range(len(self.chunks)) if self.matches_filter(self.chunks[i], filters)]
        if not eligible:
            return []
        eligible.sort(key=lambda i: (-float(scores[i]), i))
        return [(i, float(scores[i])) for i in eligible[:limit]]

    def dense_search(
        self,
        query_vec: np.ndarray,
        limit: int,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[int, float]]:
        if not len(self.chunks):
            return []
        scores = self.embeddings @ query_vec.astype(np.float32)
        eligible = np.array(
            [i for i in range(len(self.chunks)) if self.matches_filter(self.chunks[i], filters)], dtype=np.int64
        )
        if eligible.size == 0:
            return []
        sub = scores[eligible]
        k = min(limit, eligible.size)
        # argpartition then sort the selected candidates
        if k < eligible.size:
            top_local = np.argpartition(-sub, k - 1)[:k]
        else:
            top_local = np.arange(eligible.size)
        order = top_local[np.argsort(-sub[top_local], kind="stable")]
        return [(int(eligible[j]), float(sub[j])) for j in order]

    def hybrid_search(
        self,
        query: str,
        query_vec: np.ndarray,
        candidate_k: int,
        *,
        rrf_k: int = 60,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[tuple[int, float]], dict[str, list[tuple[int, float]]]]:
        bm25_hits = self.bm25_search(query, candidate_k, filters)
        dense_hits = self.dense_search(query_vec, candidate_k, filters)
        fused = rrf_fuse([[i for i, _ in bm25_hits], [i for i, _ in dense_hits]], k=rrf_k)
        return fused, {"bm25": bm25_hits, "dense": dense_hits}


class RetrievalEngine:
    def __init__(
        self,
        cfg: RagConfig,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.cfg = cfg
        self.embedder = embedder or Embedder(cfg.embedding_model)
        self.reranker = reranker or Reranker(cfg.reranker_model)
        self._collections: dict[str, Collection] = {}

    def collection_names(self) -> list[str]:
        if not self.cfg.index_path.exists():
            return []
        return sorted(
            p.name for p in self.cfg.index_path.iterdir() if p.is_dir() and (p / "meta.json").exists()
        )

    def get_collection(self, name: str) -> Collection:
        if name not in self._collections:
            coll_dir = self.cfg.index_path / name
            if not (coll_dir / "meta.json").exists():
                raise KeyError(f"collection '{name}' does not exist")
            started = time.perf_counter()
            coll = Collection(name, coll_dir)
            coll.load_s = time.perf_counter() - started
            self._collections[name] = coll
        return self._collections[name]

    def invalidate(self, name: str) -> None:
        self._collections.pop(name, None)

    def _hits(
        self,
        coll: Collection,
        ranked: list[tuple[int, float]],
        *,
        score_kind: str,
    ) -> list[dict[str, Any]]:
        hits = []
        for idx, score in ranked:
            ch = coll.chunks[idx]
            hit = {
                "chunk_id": ch["chunk_id"],
                "doc_id": ch["doc_id"],
                "doc_path": ch["doc_path"],
                "title": ch["title"],
                "section": ch.get("section", ""),
                "text": ch["text"],
                "n_tokens": ch.get("n_tokens", 0),
                "score": round(float(score), 6),
                "score_kind": score_kind,
            }
            if "metadata" in ch:
                hit["metadata"] = ch["metadata"]
            hits.append(hit)
        return hits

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
        rewritten_queries: list[str] | None = None,
        rewrite_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        query = (query or "").strip()
        if not query:
            raise ValueError("query must not be empty")
        name = collection or self.cfg.default_collection
        allowed_modes = {"bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_rewrite"}
        if mode not in allowed_modes:
            raise ValueError(f"unknown retrieval mode {mode!r}; expected one of {sorted(allowed_modes)}")
        top_k = max(1, int(top_k or self.cfg.top_k))
        candidate_k = max(1, int(candidate_k or self.cfg.candidate_k))
        rerank_k = max(1, int(rerank_k or self.cfg.rerank_k))
        coll = self.get_collection(name)
        do_rewrite = mode == "hybrid_rerank_rewrite" or bool(rewritten_queries)
        base_mode = "hybrid_rerank" if mode == "hybrid_rerank_rewrite" else mode
        queries = [query]
        if do_rewrite and rewritten_queries:
            seen = {query.lower()}
            for alt in rewritten_queries:
                alt = str(alt).strip()
                if alt and alt.lower() not in seen:
                    seen.add(alt.lower())
                    queries.append(alt)
        timings: dict[str, float] = {}
        started = time.perf_counter()

        def embed(q: str) -> np.ndarray:
            if not self.embedder.model_name:
                raise RuntimeError("dense retrieval requires an embedding model")
            return self.embedder.embed_query(q, instruction=self.cfg.query_instruction)

        if base_mode == "bm25":
            t0 = time.perf_counter()
            ranked = coll.bm25_search(query, top_k, filters)
            timings["bm25_ms"] = (time.perf_counter() - t0) * 1000
            hits = self._hits(coll, ranked, score_kind="bm25")
            pool_size = len(ranked)
        elif base_mode == "dense":
            t0 = time.perf_counter()
            qvec = embed(query)
            t1 = time.perf_counter()
            ranked = coll.dense_search(qvec, top_k, filters)
            timings["embed_ms"] = (t1 - t0) * 1000
            timings["dense_ms"] = (time.perf_counter() - t1) * 1000
            hits = self._hits(coll, ranked, score_kind="dense")
            pool_size = len(ranked)
        elif base_mode == "hybrid":
            t0 = time.perf_counter()
            qvec = embed(query)
            t1 = time.perf_counter()
            fused, parts = coll.hybrid_search(query, qvec, candidate_k, rrf_k=self.cfg.rrf_k, filters=filters)
            timings["embed_ms"] = (t1 - t0) * 1000
            timings["hybrid_ms"] = (time.perf_counter() - t1) * 1000
            hits = self._hits(coll, fused[:top_k], score_kind="rrf")
            pool_size = len(parts["bm25"]) + len(parts["dense"])
        else:  # hybrid_rerank or hybrid_rerank_rewrite
            t0 = time.perf_counter()
            # Fuse candidate lists from every query (original first).
            per_query_lists: list[list[int]] = []
            qvecs: list[np.ndarray] = []
            t_embed = 0.0
            for q in queries:
                te = time.perf_counter()
                qvecs.append(embed(q))
                t_embed += time.perf_counter() - te
            timings["embed_ms"] = t_embed * 1000
            for q, qvec in zip(queries, qvecs):
                fused_q, _ = coll.hybrid_search(q, qvec, candidate_k, rrf_k=self.cfg.rrf_k, filters=filters)
                per_query_lists.append([i for i, _ in fused_q[:candidate_k]])
            if len(per_query_lists) == 1:
                fused = [(i, 1.0 / (self.cfg.rrf_k + rank)) for rank, i in enumerate(per_query_lists[0], start=1)]
            else:
                fused = rrf_fuse(per_query_lists, k=self.cfg.rrf_k)
            pool_size = len(fused)
            rerank_pool = fused[:rerank_k]
            t_rr = time.perf_counter()
            passages = [coll.chunks[i]["text"] for i, _ in rerank_pool]
            rr_scores = self.reranker.score(query, passages)
            timings["rerank_ms"] = (time.perf_counter() - t_rr) * 1000
            order = sorted(range(len(rerank_pool)), key=lambda j: (-rr_scores[j], rerank_pool[j][0]))
            hits = []
            for j in order[:top_k]:
                idx, rrf_score = rerank_pool[j]
                hit = self._hits(coll, [(idx, rrf_score)], score_kind="rerank")[0]
                hit["rerank_score"] = round(float(rr_scores[j]), 6)
                hit["score"] = round(float(rr_scores[j]), 6)
                hits.append(hit)

        timings["total_ms"] = (time.perf_counter() - started) * 1000
        result: dict[str, Any] = {
            "query": query,
            "queries": queries,
            "collection": name,
            "mode": mode,
            "rewrite": do_rewrite,
            "filters": filters or {},
            "hits": hits,
            "pool_size": pool_size,
            "latency_ms": {k: round(v, 2) for k, v in timings.items()},
            "collection_size": len(coll),
            "embedding_model": self.cfg.embedding_model,
            "reranker_model": self.cfg.reranker_model if "rerank" in base_mode else None,
            "rrf_k": self.cfg.rrf_k,
        }
        if rewrite_info:
            result["rewrite_info"] = rewrite_info
        return result
