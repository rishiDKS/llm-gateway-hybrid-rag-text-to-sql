"""Retrieval engine tests: tokenizer, RRF, BM25/dense/hybrid/rerank, filters."""
from __future__ import annotations

import numpy as np
import pytest

from rag.retrieval import Collection, rrf_fuse, tokenize


def test_tokenize_splits_camel_case_hyphens_and_drops_single_chars():
    assert tokenize("readinessProbe kube-proxy foo_bar a") == [
        "readiness",
        "probe",
        "kube",
        "proxy",
        "foo",
        "bar",
    ]
    assert tokenize("") == []


def test_rrf_fuse_rewards_agreement_across_rankers():
    fused = rrf_fuse([[1, 2, 3], [2, 3, 1]], k=60)
    order = [idx for idx, _ in fused]
    assert order[0] == 2  # rank 2 then rank 1 -> highest combined score
    assert set(order) == {1, 2, 3}
    scores = [score for _, score in fused]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == pytest.approx(1 / 62 + 1 / 61)


def test_bm25_finds_explicit_keyword_match(cfg, engine):
    res = engine.retrieve("liveness probe restart container", collection="test_docs", mode="bm25", top_k=3)
    assert res["hits"][0]["doc_id"] == "doc-probes"
    assert res["hits"][0]["score_kind"] == "bm25"
    assert res["latency_ms"]["total_ms"] >= 0
    assert res["pool_size"] == 3


def test_dense_retrieval_uses_embedder_and_returns_similar_docs(cfg, engine, fake_embedder):
    res = engine.retrieve("sensitive password token stored in etcd", collection="test_docs", mode="dense", top_k=2)
    assert res["hits"][0]["doc_id"] == "doc-secrets"
    assert res["hits"][0]["score_kind"] == "dense"
    assert fake_embedder.query_calls == 1
    assert "embed_ms" in res["latency_ms"]


def test_hybrid_rrf_combines_both_retrievers(cfg, engine):
    res = engine.retrieve("service expose pods network", collection="test_docs", mode="hybrid", top_k=3)
    assert res["hits"][0]["doc_id"] == "doc-services"
    assert res["hits"][0]["score_kind"] == "rrf"
    assert res["mode"] == "hybrid"
    assert res["reranker_model"] is None


def test_hybrid_rerank_passes_top_candidates_to_cross_encoder(cfg, engine, fake_reranker):
    res = engine.retrieve("container restart probe", collection="test_docs", mode="hybrid_rerank", top_k=2)
    assert fake_reranker.calls, "reranker must be invoked"
    query, passages = fake_reranker.calls[0]
    assert query == "container restart probe"
    assert len(passages) == 4  # rerank_k/collection size
    assert res["reranker_model"] == "fake-rerank"
    assert res["hits"][0]["score_kind"] == "rerank"
    assert "rerank_ms" in res["latency_ms"]
    assert all("rerank_score" in h for h in res["hits"])
    # rerank scores are sorted descending
    scores = [h["rerank_score"] for h in res["hits"]]
    assert scores == sorted(scores, reverse=True)


def test_filters_restrict_candidates_for_all_modes(cfg, engine):
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        res = engine.retrieve("pod container service secret", collection="test_docs", mode=mode, top_k=5, filters={"kind": "workload"})
        assert res["hits"], mode
        assert {h["doc_id"] for h in res["hits"]} <= {"doc-pods", "doc-probes"}, mode
        assert res["hits"][0]["metadata"]["kind"] == "workload" or "metadata" in res["hits"][0]
    res = engine.retrieve("anything", collection="test_docs", mode="bm25", filters={"kind": "nonexistent"})
    assert res["hits"] == []


def test_rewritten_queries_are_deduped_and_fused(cfg, engine):
    single = engine.retrieve("probe container restart", collection="test_docs", mode="hybrid_rerank", top_k=4)
    multi = engine.retrieve(
        "probe container restart",
        collection="test_docs",
        mode="hybrid_rerank_rewrite",
        top_k=4,
        rewritten_queries=["PROBE CONTAINER RESTART", "kubelet readiness liveness check", "probe container restart"],
    )
    assert multi["queries"] == ["probe container restart", "kubelet readiness liveness check"]
    assert multi["rewrite"] is True
    assert multi["mode"] == "hybrid_rerank_rewrite"
    # fusing more queries can surface candidates that a single query missed; pool is at least as large
    assert multi["pool_size"] >= single["pool_size"]
    assert len(engine.reranker.calls) == 2
    # the reranker always scores against the ORIGINAL query
    assert engine.reranker.calls[1][0] == "probe container restart"


def test_retrieval_validation_errors(cfg, engine):
    with pytest.raises(ValueError, match="query must not be empty"):
        engine.retrieve("   ", collection="test_docs")
    with pytest.raises(ValueError, match="unknown retrieval mode"):
        engine.retrieve("pods", collection="test_docs", mode="magic")
    with pytest.raises(KeyError):
        engine.retrieve("pods", collection="does_not_exist")


def test_collection_reloads_from_disk_and_detects_corrupt_index(cfg, tmp_path, fake_embedder):
    from rag.index import build_plain_collection

    build_plain_collection(
        "disk_coll",
        [{"id": "a", "text": "alpha beta gamma", "metadata": {"k": "v"}}],
        fake_embedder,
        index_dir=cfg.index_path,
        embedding_model="fake-embed",
        strategy="fixed",
        window_tokens=16,
        overlap_tokens=2,
    )
    coll = Collection("disk_coll", cfg.index_path / "disk_coll")
    assert len(coll) >= 1
    assert coll.chunks[0]["metadata"]["k"] == "v"
    # Corrupting the embedding count must be rejected loudly, not silently misaligned.
    np.save(cfg.index_path / "disk_coll" / "embeddings.npy", np.zeros((len(coll) + 1, 64), dtype=np.float32))
    with pytest.raises(ValueError, match="embeddings for"):
        Collection("disk_coll", cfg.index_path / "disk_coll")
