"""Shared fixtures for hybrid-rag unit tests (no model downloads, no network)."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.config import RagConfig  # noqa: E402
from rag.embedder import Embedder, Reranker  # noqa: E402
from rag.retrieval import RetrievalEngine  # noqa: E402
from rag.service import RagService  # noqa: E402

DIM = 256
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def hash_vector(text: str) -> np.ndarray:
    """Deterministic bag-of-tokens embedding: shared words -> similar vectors."""
    vec = np.zeros(DIM, dtype=np.float32)
    for tok in _TOKEN_RE.findall((text or "").lower()):
        idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % DIM
        vec[idx] = 1.0 if vec[idx] == 0.0 else vec[idx] + 1.0
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm else vec


class FakeEmbedder(Embedder):
    def __init__(self) -> None:
        self.model_name = "fake-embed"
        self.batch_size = 32
        self.document_calls = 0
        self.query_calls = 0

    def embed_documents(self, texts, *, batch_size=None):
        self.document_calls += 1
        return np.stack([hash_vector(t) for t in texts]) if texts else np.zeros((0, DIM), dtype=np.float32)

    def embed_query(self, query, *, instruction=""):
        self.query_calls += 1
        return hash_vector(instruction + " " + query)


class FakeReranker(Reranker):
    def __init__(self) -> None:
        self.model_name = "fake-rerank"
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query, passages):
        self.calls.append((query, list(passages)))
        q = set(_TOKEN_RE.findall(query.lower()))
        out = []
        for p in passages:
            words = set(_TOKEN_RE.findall(p.lower()))
            out.append(float(len(q & words)) + 0.001 * min(len(p), 1000) / 1000.0)
        return out


SAMPLE_DOCS = [
    {
        "id": "doc-pods",
        "title": "Pods",
        "text": "A Pod is the smallest deployable unit in Kubernetes. A Pod contains one or more containers that share storage and network resources. Containers in a Pod are always co-located and co-scheduled.",
        "metadata": {"kind": "workload", "source": "test"},
    },
    {
        "id": "doc-probes",
        "title": "Liveness and readiness probes",
        "text": "A liveness probe tells the kubelet when to restart a container. A readiness probe tells the kubelet when a container is ready to accept traffic. Probes can be http, tcp or exec checks.",
        "metadata": {"kind": "workload", "source": "test"},
    },
    {
        "id": "doc-services",
        "title": "Services",
        "text": "A Service is an abstract way to expose an application running on a set of Pods as a network service. kube-proxy implements Service load balancing across healthy endpoints.",
        "metadata": {"kind": "network", "source": "test"},
    },
    {
        "id": "doc-secrets",
        "title": "Secrets",
        "text": "A Secret contains a small amount of sensitive data such as a password, a token, or a key. Secrets are stored in etcd and can be mounted as volumes or exposed as environment variables.",
        "metadata": {"kind": "security", "source": "test"},
    },
]


@pytest.fixture
def cfg(tmp_path) -> RagConfig:
    c = RagConfig(
        index_dir=str(tmp_path / "index"),
        corpus_dir=str(tmp_path / "corpus"),
        embedding_model="fake-embed",
        reranker_model="fake-rerank",
        default_collection="test_docs",
        top_k=3,
        candidate_k=8,
        rerank_k=6,
    )
    c.gateway.base_url = "http://127.0.0.1:9/v1"
    c.gateway.api_key = "sk-test"
    return c


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def fake_reranker() -> FakeReranker:
    return FakeReranker()


@pytest.fixture
def engine(cfg, fake_embedder, fake_reranker) -> RetrievalEngine:
    eng = RetrievalEngine(cfg, embedder=fake_embedder, reranker=fake_reranker)
    # Index the sample docs once so retrieval tests can query straight away.
    RagService(cfg, engine=eng).ingest("test_docs", SAMPLE_DOCS, strategy="whole")
    return eng


@pytest.fixture
def service(cfg, engine) -> RagService:
    return RagService(cfg, engine=engine)
