"""RagService behaviour and FastAPI surface tests (LLM calls stubbed)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import rag.service as service_mod
from rag.app import create_app
from rag.service import RagService


@pytest.fixture
def stub_llm(monkeypatch):
    """Replace gateway-backed helpers with deterministic stubs."""
    calls = {"generate": [], "judge": [], "rewrite": []}

    def fake_rewrite(client, query, *, model, n=2, max_tokens=120):
        calls["rewrite"].append({"query": query, "model": model})
        return ["pods lifecycle stages", "kubernetes pod phases"], {
            "model": model,
            "variants": ["pods lifecycle stages", "kubernetes pod phases"],
            "error": None,
            "cost_usd": 0.000012,
            "latency_ms": 40.0,
            "prompt_tokens": 50,
            "completion_tokens": 20,
        }

    def fake_generate(client, query, hits, *, model, max_tokens=180, citation_retry=True):
        calls["generate"].append(
            {
                "query": query,
                "model": model,
                "hits": hits,
                "max_tokens": max_tokens,
                "citation_retry": citation_retry,
            }
        )
        if not hits:
            return {
                "answer": "INSUFFICIENT_CONTEXT",
                "raw_answer": "INSUFFICIENT_CONTEXT",
                "refused": False,
                "citation_ids": [],
                "citations": [],
                "invalid_citation_ids": [],
                "error": None,
                "llm_latency_ms": 12.0,
                "gateway": {"cost_usd": 0.0002},
            }
        top = hits[0]
        return {
            "answer": f"{top['text'][:60]} [S1]",
            "raw_answer": f"{top['text'][:60]} [S1]",
            "refused": False,
            "citation_ids": ["S1"],
            "citations": [
                {
                    "id": "S1",
                    "chunk_id": top["chunk_id"],
                    "doc_id": top["doc_id"],
                    "doc_path": top["doc_path"],
                    "title": top["title"],
                    "section": top.get("section", ""),
                    "text": top["text"],
                }
            ],
            "invalid_citation_ids": [],
            "error": None,
            "llm_latency_ms": 120.0,
            "gateway": {"provider": "strong", "cost_usd": 0.0005, "cache_hit": False, "fallback_used": False},
        }

    def fake_judge(client, query, answer_record, *, model):
        calls["judge"].append({"query": query, "model": model, "answer": answer_record.get("answer")})
        return {"faithful": True, "refused": False, "reason": "supported", "cost_usd": 0.0001, "latency_ms": 30.0}

    monkeypatch.setattr(service_mod, "rewrite_query", fake_rewrite)
    monkeypatch.setattr(service_mod, "generate_answer", fake_generate)
    monkeypatch.setattr(service_mod, "judge_record", fake_judge)
    return calls


def test_service_retrieve_uses_engine_and_default_top_k(service, fake_reranker):
    res = service.retrieve("liveness probe restarts container", mode="hybrid_rerank")
    assert res["collection"] == "test_docs"
    assert res["mode"] == "hybrid_rerank"
    assert len(res["hits"]) == 3
    assert res["hits"][0]["doc_id"] == "doc-probes"
    assert fake_reranker.calls


def test_rewrite_flag_switches_mode_and_adds_variants(service, stub_llm):
    res = service.retrieve("pod lifecycle", mode="hybrid_rerank", rewrite=True, top_k=2)
    assert res["mode"] == "hybrid_rerank_rewrite"
    assert res["rewrite"] is True
    assert res["queries"] == ["pod lifecycle", "pods lifecycle stages", "kubernetes pod phases"]
    info = res["rewrite_info"]
    assert info["cost_usd"] == 0.000012 and info["error"] is None
    # total latency includes the rewrite call
    assert res["latency_ms"]["rewrite_ms"] == 40.0
    assert res["latency_ms"]["total_ms"] >= 40.0
    assert stub_llm["rewrite"][0] == {"query": "pod lifecycle", "model": "cheap"}


def test_rewrite_rejected_for_non_rerank_modes(service):
    with pytest.raises(ValueError, match="rewrite is only supported"):
        service.retrieve("pods", mode="bm25", rewrite=True)


def test_answer_aggregates_citations_cost_and_latency(service, stub_llm):
    out = service.answer("What is a Pod?", mode="hybrid_rerank", top_k=2)
    assert out["refused"] is False
    assert out["citation_ids"] == ["S1"]
    assert out["citations"][0]["doc_id"] in {"doc-pods", "doc-probes", "doc-services", "doc-secrets"}
    assert out["sources"] and len(out["sources"]) == 2
    assert out["cost_usd"] == pytest.approx(0.0005)
    assert out["llm_latency_ms"] == 120.0
    assert out["total_latency_ms"] == pytest.approx(out["retrieval_latency_ms"] + 120.0)
    assert out["gateway"]["provider"] == "strong"
    assert stub_llm["generate"][0]["model"] == "strong"
    assert stub_llm["generate"][0]["max_tokens"] == 180
    assert stub_llm["generate"][0]["citation_retry"] is True


def test_answer_with_rewrite_adds_rewrite_cost(service, stub_llm):
    out = service.answer("What is a Pod?", mode="hybrid_rerank_rewrite", top_k=2)
    assert out["rewrite"] is True
    assert out["cost_usd"] == pytest.approx(0.000512)
    assert out["retrieval_latency_ms"] >= 40.0


def test_judge_delegates_to_gateway_judge(service, stub_llm):
    rec = {"answer": "Pods run containers [S1].", "citations": []}
    v = service.judge("What is a Pod?", rec)
    assert v["faithful"] is True
    assert stub_llm["judge"][0]["model"] == "strong"


def test_judge_scores_configured_refusal_by_rule_without_llm_call(service, stub_llm):
    rec = {"answer": "I don't know based on the provided Kubernetes documentation.", "citations": [], "refused": True}
    v = service.judge("What is a Pod?", rec)
    assert v["faithful"] is True and v["refused"] is True
    assert v["method"] == "rule" and v["cost_usd"] == 0.0
    assert stub_llm["judge"] == []


def test_ingest_validates_inputs_and_invalidates_cache(service, engine):
    with pytest.raises(ValueError, match="invalid collection name"):
        service.ingest("../evil", [{"id": "a", "text": "b"}])
    with pytest.raises(ValueError, match="strategy must be"):
        service.ingest("ok_name", [{"id": "a", "text": "b"}], strategy="structure")
    with pytest.raises(ValueError, match="documents must not be empty"):
        service.ingest("ok_name", [])
    with pytest.raises(ValueError, match="each document needs id and text"):
        service.ingest("ok_name", [{"id": "a"}])
    # pre-load a collection into the engine cache, then re-ingest under the same name
    engine.get_collection("test_docs")
    assert "test_docs" in engine._collections
    meta = service.ingest(
        "test_docs",
        [{"id": "new", "text": "A Deployment manages replicas of Pods.", "metadata": {"kind": "workload"}}],
        strategy="whole",
    )
    assert meta["num_docs"] == 1 and meta["num_chunks"] == 1
    assert "test_docs" not in engine._collections  # invalidated so next read reloads from disk
    res = service.retrieve("deployment replicas", mode="hybrid_rerank", top_k=1)
    assert res["hits"][0]["doc_id"] == "new"


def test_health_lists_collections_with_metadata(service):
    h = service.health()
    assert h["status"] == "ok" and h["service"] == "hybrid-rag"
    names = {c["name"] for c in h["collections"]}
    assert "test_docs" in names
    det = next(c for c in h["collections"] if c["name"] == "test_docs")
    assert det["num_docs"] == 4 and det["num_chunks"] == 4
    assert h["rrf_k"] == 60


def test_http_api_retrieve_answer_judge_and_errors(service, stub_llm):
    client = TestClient(create_app(service.cfg, service=service))
    assert client.get("/").status_code == 200
    h = client.get("/health")
    assert h.status_code == 200 and h.json()["service"] == "hybrid-rag"

    cols = client.get("/v1/collections").json()
    assert "test_docs" in cols["collections"] and cols["default"] == "test_docs"

    r = client.post("/v1/retrieve", json={"query": "container restart probe", "mode": "hybrid_rerank", "top_k": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "hybrid_rerank" and len(body["hits"]) == 2
    assert body["hits"][0]["doc_id"] == "doc-probes"

    r = client.post("/v1/answer", json={"query": "What is a Pod?", "top_k": 2})
    assert r.status_code == 200
    ans = r.json()
    assert ans["citation_ids"] == ["S1"] and ans["citations"] and ans["cost_usd"] > 0

    r = client.post("/v1/judge", json={"query": "What is a Pod?", "answer_record": {"answer": "x [S1]", "citations": []}})
    assert r.status_code == 200 and r.json()["faithful"] is True

    # validation -> 400, unknown collection -> 404, validation schema -> 422
    r = client.post("/v1/retrieve", json={"query": "pods", "mode": "nonsense"})
    assert r.status_code == 400 and "unknown retrieval mode" in r.json()["error"]["message"]
    r = client.post("/v1/retrieve", json={"query": "pods", "collection": "missing"})
    assert r.status_code == 404 and "does not exist" in r.json()["error"]["message"]
    r = client.post("/v1/retrieve", json={"query": ""})
    assert r.status_code == 422


def test_http_ingest_endpoint_and_retrieval(service):
    client = TestClient(create_app(service.cfg, service=service))
    payload = {
        "documents": [
            {"id": "tbl_singer", "text": "CREATE TABLE singer (id INT, name TEXT, country TEXT)", "metadata": {"db": "music", "kind": "ddl"}},
            {"id": "q1", "text": "Question: How many singers? SQL: SELECT count(*) FROM singer", "metadata": {"db": "music", "kind": "example"}},
        ],
        "strategy": "whole",
        "source": "unit-test",
    }
    r = client.post("/v1/collections/spider_schema_test/ingest", json=payload)
    assert r.status_code == 200
    meta = r.json()["meta"]
    assert r.json()["collection"] == "spider_schema_test"
    assert meta["num_docs"] == 2 and meta["num_chunks"] == 2 and meta["source"] == "unit-test"
    r = client.post(
        "/v1/retrieve",
        json={"query": "how many singers", "collection": "spider_schema_test", "mode": "hybrid_rerank", "top_k": 1, "filters": {"kind": "example"}},
    )
    assert r.status_code == 200
    hit = r.json()["hits"][0]
    assert hit["doc_id"] == "q1" and hit["metadata"]["kind"] == "example"
    r = client.post("/v1/collections/bad name/ingest", json=payload)
    assert r.status_code in (400, 404, 422)
    r = client.post("/v1/collections/empty_test/ingest", json={"documents": []})
    assert r.status_code == 400
