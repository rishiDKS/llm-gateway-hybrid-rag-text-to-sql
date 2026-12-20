"""Persisted collection indexes (chunks + dense embeddings + build metadata)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config import RagConfig
from .corpus import chunk_documents, chunk_plain_documents, count_tokens, load_k8s_documents
from .embedder import Embedder


def write_collection(
    name: str,
    chunks: list[dict[str, Any]],
    embeddings: np.ndarray,
    *,
    index_dir: Path,
    strategy: str,
    embedding_model: str,
    source: str,
    num_docs: int | None = None,
    chunk_params: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    coll_dir = index_dir / name
    coll_dir.mkdir(parents=True, exist_ok=True)
    with (coll_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")
    np.save(coll_dir / "embeddings.npy", embeddings.astype(np.float32))
    meta = {
        "name": name,
        "strategy": strategy,
        "num_chunks": len(chunks),
        "num_docs": num_docs if num_docs is not None else len({c["doc_id"] for c in chunks}),
        "embedding_model": embedding_model,
        "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": source,
        "chunk_params": chunk_params or {},
        "avg_chunk_tokens": round(sum(c["n_tokens"] for c in chunks) / len(chunks), 1) if chunks else 0.0,
        "total_chunk_tokens": int(sum(c["n_tokens"] for c in chunks)),
    }
    if extra_meta:
        meta.update(extra_meta)
    (coll_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def build_k8s_collection(
    cfg: RagConfig,
    embedder: Embedder,
    *,
    strategy: str = "structure",
    collection_name: str | None = None,
) -> dict[str, Any]:
    docs = load_k8s_documents(cfg.corpus_path)
    if strategy == "structure":
        params = {
            "target_tokens": cfg.chunking.structure_target_tokens,
            "max_tokens": cfg.chunking.structure_max_tokens,
            "overlap_tokens": cfg.chunking.structure_overlap_tokens,
        }
        name = collection_name or cfg.k8s_docs_collection
    elif strategy == "fixed":
        params = {
            "window_tokens": cfg.chunking.fixed_window_tokens,
            "overlap_tokens": cfg.chunking.fixed_overlap_tokens,
        }
        name = collection_name or cfg.k8s_fixed_collection
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    chunks = [c.to_dict() for c in chunk_documents(docs, strategy, **params)]
    print(f"[{name}] {len(docs)} docs -> {len(chunks)} chunks; embedding {len(chunks)} chunks ...", flush=True)
    embeddings = embedder.embed_documents([c["text"] for c in chunks])
    manifest_path = cfg.corpus_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return write_collection(
        name,
        chunks,
        embeddings,
        index_dir=cfg.index_path,
        strategy=strategy,
        embedding_model=cfg.embedding_model,
        source=f"kubernetes/website@{manifest['commit']}: content/en/docs/concepts",
        num_docs=len(docs),
        chunk_params=params,
        extra_meta={"commit": manifest["commit"], "corpus_docs": len(docs)},
    )


def build_plain_collection(
    name: str,
    documents: Iterable[dict[str, Any]],
    embedder: Embedder,
    *,
    index_dir: Path,
    embedding_model: str,
    strategy: str = "fixed",
    window_tokens: int = 220,
    overlap_tokens: int = 40,
    source: str = "api-ingest",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    documents = list(documents)
    if strategy == "whole":
        chunks = chunk_plain_documents(documents, strategy="whole")
        params: dict[str, Any] = {"strategy": "whole"}
    else:
        chunks = chunk_plain_documents(
            documents, strategy="fixed", window_tokens=window_tokens, overlap_tokens=overlap_tokens
        )
        params = {"window_tokens": window_tokens, "overlap_tokens": overlap_tokens}
    embeddings = embedder.embed_documents([c["text"] for c in chunks])
    return write_collection(
        name,
        chunks,
        embeddings,
        index_dir=index_dir,
        strategy=strategy,
        embedding_model=embedding_model,
        source=source,
        num_docs=len(documents),
        chunk_params=params,
        extra_meta=extra_meta,
    )


def read_collection_meta(index_dir: Path, name: str) -> dict[str, Any] | None:
    meta_path = index_dir / name / "meta.json"
    if not meta_path.exists():
        return None
    return json.loads(meta_path.read_text(encoding="utf-8"))


def list_collection_names(index_dir: Path) -> list[str]:
    if not index_dir.exists():
        return []
    return sorted(p.name for p in index_dir.iterdir() if p.is_dir() and (p / "meta.json").exists())
