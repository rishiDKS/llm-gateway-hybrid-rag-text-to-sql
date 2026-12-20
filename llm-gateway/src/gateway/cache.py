"""Exact-match cache, optional Redis backend, and opt-in semantic cache.

Design choices:
- Cache only deterministic requests (temperature == 0 by default). Caching a
  sampled response under the same prompt is surprising and unsafe.
- Exact cache is always checked first. Exact hits are free and safe.
- Semantic cache is OFF by default. It is only useful for repeated FAQ traffic,
  and every near-hit is a risk of returning an answer for a subtly different
  question, so it requires a tuned similarity threshold (default 0.93) and is
  only queried on exact misses for deterministic requests.
- Streaming requests bypass the cache.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from .config import CacheConfig
from .schemas import ChatCompletionRequest


@dataclass
class CachedCompletion:
    content: str
    upstream_model: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    provider: str
    route_reason: str = ""
    created_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CachedCompletion":
        return cls(**data)


@dataclass
class CacheHit:
    entry: CachedCompletion
    match_type: str = "exact"  # exact | semantic
    similarity: float | None = None


def _normalize_content(content: Any) -> Any:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for block in content:
            if isinstance(block, dict):
                out.append({"type": block.get("type"), "text": block.get("text", block.get("content", ""))})
            else:
                out.append(str(block))
        return out
    return content


def normalize_request_for_cache(request: ChatCompletionRequest, requested_model: str | None = None) -> dict[str, Any]:
    """Canonical request representation. Excludes fields that do not affect the answer."""
    extras = {}
    for key in sorted((request.model_extra or {}).keys()):
        if key.startswith("x_gateway"):
            continue
        extras[key] = request.model_extra[key]
    return {
        "v": 1,
        "requested_model": requested_model or request.model,
        "messages": [
            {"role": m.role, "content": _normalize_content(m.content), "name": m.name}
            for m in request.messages
        ],
        "temperature": request.temperature,
        "top_p": request.top_p,
        "max_tokens": request.effective_max_tokens(),
        "stop": request.stop,
        "seed": request.seed,
        "presence_penalty": request.presence_penalty,
        "frequency_penalty": request.frequency_penalty,
        "response_format": request.response_format,
        "extras": extras,
    }


def cache_key(request: ChatCompletionRequest, requested_model: str | None = None) -> str:
    canonical = json.dumps(
        normalize_request_for_cache(request, requested_model), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def last_user_text(request: ChatCompletionRequest) -> str:
    for m in reversed(request.messages):
        if m.role == "user":
            content = m.content
            if isinstance(content, list):
                return " ".join(
                    str(block.get("text", "")) if isinstance(block, dict) else str(block) for block in content
                )
            return str(content or "")
    return ""


class Embedder(Protocol):
    async def embed(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Lazy CPU embedder used only when semantic caching is enabled."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # imported lazily

            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    async def embed(self, text: str) -> list[float]:
        def _encode() -> list[float]:
            vec = self._get_model().encode(text, normalize_embeddings=True, show_progress_bar=False)
            return [float(x) for x in vec]

        return await asyncio.to_thread(_encode)


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class MemoryExactCache:
    def __init__(self, *, ttl_s: int = 3600, max_entries: int = 4096) -> None:
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._data: "OrderedDict[str, tuple[float, CachedCompletion]]" = OrderedDict()
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> CachedCompletion | None:
        async with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            expires_at, entry = item
            if expires_at <= time.time():
                self._data.pop(key, None)
                return None
            self._data.move_to_end(key)
            return entry

    async def set(self, key: str, entry: CachedCompletion) -> None:
        async with self._lock:
            self._data[key] = (time.time() + self.ttl_s, entry)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    async def clear(self) -> None:
        async with self._lock:
            self._data.clear()

    async def count(self) -> int:
        async with self._lock:
            now = time.time()
            return sum(1 for expires_at, _ in self._data.values() if expires_at > now)


class RedisExactCache:
    """Exact cache backed by Redis when GATEWAY_CACHE_BACKEND=redis."""

    def __init__(self, redis_url: str, *, ttl_s: int = 3600) -> None:
        self.redis_url = redis_url
        self.ttl_s = ttl_s
        self._client = None

    def _get_client(self):
        if self._client is None:
            import redis.asyncio as aioredis

            self._client = aioredis.from_url(self.redis_url, decode_responses=True)
        return self._client

    async def get(self, key: str) -> CachedCompletion | None:
        try:
            raw = await self._get_client().get(f"gw:exact:{key}")
        except Exception:
            return None
        if not raw:
            return None
        try:
            return CachedCompletion.from_dict(json.loads(raw))
        except Exception:
            return None

    async def set(self, key: str, entry: CachedCompletion) -> None:
        try:
            await self._get_client().set(f"gw:exact:{key}", json.dumps(entry.to_dict()), ex=self.ttl_s)
        except Exception:
            return None

    async def clear(self) -> None:
        try:
            client = self._get_client()
            async for key in client.scan_iter(match="gw:exact:*"):
                await client.delete(key)
        except Exception:
            return None

    async def count(self) -> int:
        return -1

    async def aclose(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                pass
            self._client = None


class SemanticCache:
    """Opt-in near-duplicate cache with an explicit similarity threshold.

    It is intentionally conservative: entries expire, the cache is bounded, and
    a hit is only returned when cosine similarity >= threshold. Every hit
    reports the similarity score so wrong hits can be audited.
    """

    def __init__(self, *, threshold: float = 0.93, ttl_s: int = 3600, max_entries: int = 1024) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("semantic cache threshold must be in (0, 1]")
        self.threshold = threshold
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._entries: "OrderedDict[str, tuple[float, list[float], CachedCompletion]]" = OrderedDict()
        self._lock = asyncio.Lock()

    async def lookup(self, embedding: list[float]) -> CacheHit | None:
        async with self._lock:
            now = time.time()
            expired = [k for k, (exp, _, _) in self._entries.items() if exp <= now]
            for k in expired:
                self._entries.pop(k, None)
            best_key = None
            best_sim = -1.0
            for key, (_, vec, _) in self._entries.items():
                sim = _cosine(embedding, vec)
                if sim > best_sim:
                    best_sim = sim
                    best_key = key
            if best_key is not None and best_sim >= self.threshold:
                entry = self._entries[best_key][2]
                self._entries.move_to_end(best_key)
                return CacheHit(entry=entry, match_type="semantic", similarity=round(best_sim, 4))
            return None

    async def add(self, key: str, embedding: list[float], entry: CachedCompletion) -> None:
        async with self._lock:
            self._entries[key] = (time.time() + self.ttl_s, embedding, entry)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    async def clear(self) -> None:
        async with self._lock:
            self._entries.clear()

    async def count(self) -> int:
        async with self._lock:
            return len(self._entries)


class GatewayCache:
    """Facade combining eligibility, exact cache and optional semantic cache."""

    def __init__(
        self,
        config: CacheConfig,
        *,
        redis_url: str = "redis://127.0.0.1:6379/0",
        embedder: Embedder | None = None,
    ) -> None:
        self.config = config
        self.redis_url = redis_url
        self.stats = {"lookups": 0, "exact_hits": 0, "semantic_hits": 0, "misses": 0, "skipped": 0, "stores": 0}
        if not config.enabled:
            self.exact = None
        elif config.backend == "redis":
            self.exact = RedisExactCache(redis_url, ttl_s=config.ttl_s)
        else:
            self.exact = MemoryExactCache(ttl_s=config.ttl_s, max_entries=config.max_entries)
        self.semantic: SemanticCache | None = None
        self.embedder: Embedder | None = None
        if config.enabled and config.semantic.enabled:
            if embedder is None:
                embedder = SentenceTransformerEmbedder(config.semantic.model)
            self.embedder = embedder
            self.semantic = SemanticCache(
                threshold=config.semantic.threshold,
                ttl_s=config.ttl_s,
                max_entries=config.semantic.max_entries,
            )

    def is_eligible(self, request: ChatCompletionRequest) -> bool:
        if not self.config.enabled or self.exact is None:
            return False
        if request.stream:
            return False
        if self.config.only_temperature_zero:
            temperature = request.temperature if request.temperature is not None else 1.0
            if temperature != 0.0:
                return False
        return True

    async def lookup(self, request: ChatCompletionRequest, key: str) -> CacheHit | None:
        if not self.is_eligible(request):
            self.stats["skipped"] += 1
            return None
        self.stats["lookups"] += 1
        assert self.exact is not None
        entry = await self.exact.get(key)
        if entry is not None:
            self.stats["exact_hits"] += 1
            return CacheHit(entry=entry, match_type="exact")
        if self.semantic is not None and self.embedder is not None:
            text = last_user_text(request).strip()
            if text:
                embedding = await self.embedder.embed(text)
                semantic_hit = await self.semantic.lookup(embedding)
                if semantic_hit is not None:
                    self.stats["semantic_hits"] += 1
                    return semantic_hit
        self.stats["misses"] += 1
        return None

    async def store(self, request: ChatCompletionRequest, key: str, entry: CachedCompletion) -> None:
        if not self.is_eligible(request):
            return
        assert self.exact is not None
        await self.exact.set(key, entry)
        if self.semantic is not None and self.embedder is not None:
            text = last_user_text(request).strip()
            if text:
                embedding = await self.embedder.embed(text)
                await self.semantic.add(key, embedding, entry)
        self.stats["stores"] += 1

    async def clear(self) -> None:
        if self.exact is not None:
            await self.exact.clear()
        if self.semantic is not None:
            await self.semantic.clear()

    async def aclose(self) -> None:
        if hasattr(self.exact, "aclose"):
            await self.exact.aclose()  # type: ignore[union-attr]
