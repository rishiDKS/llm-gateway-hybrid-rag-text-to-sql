"""CPU embedding and cross-encoder reranking wrappers."""

from __future__ import annotations

from typing import Sequence

import numpy as np


class Embedder:
    """SentenceTransformer dense encoder with normalized outputs."""

    def __init__(self, model_name: str, *, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def embed_documents(self, texts: Sequence[str], *, batch_size: int | None = None) -> np.ndarray:
        model = self._load()
        arr = model.encode(
            list(texts),
            batch_size=batch_size or self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(arr, dtype=np.float32)

    def embed_query(self, query: str, *, instruction: str = "") -> np.ndarray:
        model = self._load()
        arr = model.encode(
            [instruction + query],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        vec = np.asarray(arr, dtype=np.float32)[0]
        return vec


class Reranker:
    """Cross-encoder reranker (lazy-loaded, CPU)."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None
        self.load_s = 0.0

    def _load(self):
        if self._model is None:
            import time

            from sentence_transformers import CrossEncoder

            started = time.perf_counter()
            self._model = CrossEncoder(self.model_name, device="cpu")
            self.load_s = time.perf_counter() - started
        return self._model

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        model = self._load()
        pairs = [(query, p) for p in passages]
        scores = model.predict(pairs, batch_size=16, show_progress_bar=False)
        return [float(s) for s in np.asarray(scores).reshape(-1)]
