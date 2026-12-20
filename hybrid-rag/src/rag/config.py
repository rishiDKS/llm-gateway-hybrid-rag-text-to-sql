"""Configuration for the hybrid RAG service."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from platform_shared.paths import find_repo_root


def project_root() -> Path:
    """Root of the hybrid-rag project folder (found via pyproject.toml + configs/)."""
    return find_repo_root(Path(__file__))


def _resolve_config_path(explicit_path: str | os.PathLike[str] | None, *, root: Path) -> Path:
    """Resolve a config path from cwd or the project folder, preferring an existing file.

    Defaults to ``<project>/configs/rag.yaml``. Relative ``path`` / ``RAG_CONFIG``
    values work from the project folder, its parent workspace root and the
    workspace root itself (e.g. ``hybrid-rag/configs/rag.yaml``).
    """
    raw_arg = explicit_path if explicit_path is not None else os.environ.get("RAG_CONFIG")
    if not raw_arg:
        return root / "configs" / "rag.yaml"
    raw = Path(raw_arg)
    if raw.is_absolute():
        return raw
    candidates = [Path.cwd() / raw, root / raw]
    if raw.parts and raw.parts[0] == root.name:
        candidates.append(root.parent / raw)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if raw.parts and raw.parts[0] == root.name:
        return root.parent / raw
    return root / raw


@dataclass
class ChunkingConfig:
    structure_target_tokens: int = 380
    structure_max_tokens: int = 480
    structure_overlap_tokens: int = 60
    fixed_window_tokens: int = 320
    fixed_overlap_tokens: int = 64


@dataclass
class GatewayConfig:
    base_url: str = "http://127.0.0.1:8001/v1"
    api_key: str = "sk-local-dev"
    rewrite_model: str = "cheap"
    answer_model: str = "strong"
    judge_model: str = "strong"
    timeout_s: float = 180.0


@dataclass
class RagConfig:
    host: str = "127.0.0.1"
    port: int = 8002
    corpus_dir: str = "data/corpus"
    index_dir: str = "data/index"
    default_collection: str = "k8s_docs"
    k8s_docs_collection: str = "k8s_docs"
    k8s_fixed_collection: str = "k8s_docs_fixed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    query_instruction: str = "Represent this sentence for searching relevant passages: "
    rrf_k: int = 60
    top_k: int = 5
    candidate_k: int = 30
    rerank_k: int = 20
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    gateway: GatewayConfig = field(default_factory=GatewayConfig)
    root: Path = field(default_factory=project_root)

    def resolve(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else self.root / p

    @property
    def corpus_path(self) -> Path:
        return self.resolve(self.corpus_dir)

    @property
    def index_path(self) -> Path:
        return self.resolve(self.index_dir)

    def apply_env_overrides(self) -> None:
        if os.environ.get("RAG_HOST"):
            self.host = os.environ["RAG_HOST"]
        if os.environ.get("RAG_PORT"):
            self.port = int(os.environ["RAG_PORT"])
        if os.environ.get("RAG_INDEX_DIR"):
            self.index_dir = os.environ["RAG_INDEX_DIR"]
        if os.environ.get("RAG_CORPUS_DIR"):
            self.corpus_dir = os.environ["RAG_CORPUS_DIR"]
        if os.environ.get("GATEWAY_BASE_URL"):
            self.gateway.base_url = os.environ["GATEWAY_BASE_URL"]
        if os.environ.get("GATEWAY_API_KEY"):
            self.gateway.api_key = os.environ["GATEWAY_API_KEY"]
        if os.environ.get("RAG_EMBEDDING_MODEL"):
            self.embedding_model = os.environ["RAG_EMBEDDING_MODEL"]
        if os.environ.get("RAG_RERANKER_MODEL"):
            self.reranker_model = os.environ["RAG_RERANKER_MODEL"]

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, root: Path | None = None) -> "RagConfig":
        ch = data.get("chunking") or {}
        st = ch.get("structure") or {}
        fx = ch.get("fixed") or {}
        gw = data.get("gateway") or {}
        cfg = cls(
            host=data.get("host", "127.0.0.1"),
            port=int(data.get("port", 8002)),
            corpus_dir=data.get("corpus_dir", "data/corpus"),
            index_dir=data.get("index_dir", "data/index"),
            default_collection=data.get("default_collection", "k8s_docs"),
            k8s_docs_collection=data.get("k8s_docs_collection", "k8s_docs"),
            k8s_fixed_collection=data.get("k8s_fixed_collection", "k8s_docs_fixed"),
            embedding_model=data.get("embedding_model", "BAAI/bge-small-en-v1.5"),
            reranker_model=data.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            query_instruction=data.get(
                "query_instruction", "Represent this sentence for searching relevant passages: "
            ),
            rrf_k=int(data.get("rrf_k", 60)),
            top_k=int(data.get("top_k", 5)),
            candidate_k=int(data.get("candidate_k", 30)),
            rerank_k=int(data.get("rerank_k", 20)),
            chunking=ChunkingConfig(
                structure_target_tokens=int(st.get("target_tokens", 380)),
                structure_max_tokens=int(st.get("max_tokens", 480)),
                structure_overlap_tokens=int(st.get("overlap_tokens", 60)),
                fixed_window_tokens=int(fx.get("window_tokens", 320)),
                fixed_overlap_tokens=int(fx.get("overlap_tokens", 64)),
            ),
            gateway=GatewayConfig(
                base_url=gw.get("base_url", "http://127.0.0.1:8001/v1"),
                api_key=gw.get("api_key", "sk-local-dev"),
                rewrite_model=gw.get("rewrite_model", "cheap"),
                answer_model=gw.get("answer_model", "strong"),
                judge_model=gw.get("judge_model", "strong"),
                timeout_s=float(gw.get("timeout_s", 180.0)),
            ),
            root=root or project_root(),
        )
        cfg.apply_env_overrides()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | os.PathLike[str] | None = None) -> "RagConfig":
        root = project_root()
        cfg_path = _resolve_config_path(path, root=root)
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        return cls.from_dict(data)
