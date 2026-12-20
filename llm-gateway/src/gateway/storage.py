"""Request logging stores: SQLite (default), Postgres (Docker/production), Null."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from .config import StorageConfig


@dataclass
class RequestLog:
    request_id: str
    api_key_id: str
    requested_model: str
    resolved_provider: str | None = None
    upstream_model: str | None = None
    route_reason: str = ""
    status: str = "ok"  # ok | error | partial | rate_limited | budget_exceeded | auth_error
    http_status: int = 200
    error_type: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    cache_hit: bool = False
    cache_match: str | None = None
    fallback_used: bool = False
    attempts: int = 0
    stream: bool = False
    attempt_trace: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="milliseconds"))

    def to_row(self) -> dict[str, Any]:
        row = asdict(self)
        row["attempt_trace"] = json.dumps(self.attempt_trace, ensure_ascii=False)
        return row


_COLUMNS = [
    "request_id",
    "api_key_id",
    "requested_model",
    "resolved_provider",
    "upstream_model",
    "route_reason",
    "status",
    "http_status",
    "error_type",
    "prompt_tokens",
    "completion_tokens",
    "cost_usd",
    "latency_ms",
    "ttft_ms",
    "cache_hit",
    "cache_match",
    "fallback_used",
    "attempts",
    "stream",
    "attempt_trace",
    "created_at",
]

_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS request_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    api_key_id TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    resolved_provider TEXT,
    upstream_model TEXT,
    route_reason TEXT,
    status TEXT NOT NULL,
    http_status INTEGER NOT NULL,
    error_type TEXT,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,
    latency_ms REAL NOT NULL DEFAULT 0,
    ttft_ms REAL,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    cache_match TEXT,
    fallback_used INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    stream INTEGER NOT NULL DEFAULT 0,
    attempt_trace TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_request_logs_created_at ON request_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_request_logs_key ON request_logs(api_key_id, created_at);
"""

_POSTGRES_SCHEMA = """
CREATE TABLE IF NOT EXISTS request_logs (
    id BIGSERIAL PRIMARY KEY,
    request_id TEXT NOT NULL,
    api_key_id TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    resolved_provider TEXT,
    upstream_model TEXT,
    route_reason TEXT,
    status TEXT NOT NULL,
    http_status INTEGER NOT NULL,
    error_type TEXT,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    ttft_ms DOUBLE PRECISION,
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    cache_match TEXT,
    fallback_used BOOLEAN NOT NULL DEFAULT FALSE,
    attempts INTEGER NOT NULL DEFAULT 0,
    stream BOOLEAN NOT NULL DEFAULT FALSE,
    attempt_trace JSONB,
    created_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_request_logs_created_at ON request_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_request_logs_key ON request_logs(api_key_id, created_at);
"""


class RequestStore(Protocol):
    async def log(self, record: RequestLog) -> None: ...
    def recent(self, limit: int = 50) -> list[dict[str, Any]]: ...
    def summary(self) -> dict[str, Any]: ...
    async def aclose(self) -> None: ...


class NullStore:
    async def log(self, record: RequestLog) -> None:
        return None

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        return []

    def summary(self) -> dict[str, Any]:
        return {"total_requests": 0}

    async def aclose(self) -> None:
        return None


class SQLiteStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SQLITE_SCHEMA)
            self._conn.commit()

    def _log_sync(self, record: RequestLog) -> None:
        row = record.to_row()
        placeholders = ",".join("?" for _ in _COLUMNS)
        values = [row[c] for c in _COLUMNS]
        with self._lock:
            self._conn.execute(
                f"INSERT INTO request_logs ({','.join(_COLUMNS)}) VALUES ({placeholders})", values
            )
            self._conn.commit()

    async def log(self, record: RequestLog) -> None:
        await asyncio.to_thread(self._log_sync, record)

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM request_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["cache_hit"] = bool(d["cache_hit"])
            d["fallback_used"] = bool(d["fallback_used"])
            d["stream"] = bool(d["stream"])
            try:
                d["attempt_trace"] = json.loads(d["attempt_trace"] or "[]")
            except Exception:
                d["attempt_trace"] = []
            out.append(d)
        return out

    def summary(self) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS total_requests,
                       SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok_requests,
                       COALESCE(SUM(cost_usd), 0) AS total_cost_usd,
                       COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
                       SUM(CASE WHEN cache_hit = 1 THEN 1 ELSE 0 END) AS cache_hits,
                       SUM(CASE WHEN fallback_used = 1 THEN 1 ELSE 0 END) AS fallbacks
                FROM request_logs
                """
            ).fetchone()
        return {k: row[k] for k in row.keys()}

    async def aclose(self) -> None:
        with self._lock:
            self._conn.close()


class PostgresStore:
    """Postgres request log store using a lazily-opened psycopg connection.

    Cluster mode is deliberately left for a managed store/queue; this is the
    straightforward single-writer version used by docker-compose and documented
    as the first thing to scale (see root ARCHITECTURE.md).
    """

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self._lock = threading.Lock()
        self._conn = None

    def _connect(self):
        if self._conn is None or getattr(self._conn, "closed", False):
            import psycopg

            self._conn = psycopg.connect(self.dsn, autocommit=True)
            with self._conn.cursor() as cur:
                cur.execute(_POSTGRES_SCHEMA)
        return self._conn

    def _log_sync(self, record: RequestLog) -> None:
        row = record.to_row()
        placeholders = ",".join(["%s"] * len(_COLUMNS))
        values = [row[c] for c in _COLUMNS]
        # JSONB accepts a JSON string; booleans and timestamptz are inferred.
        with self._lock:
            conn = self._connect()
            with conn.cursor() as cur:
                cur.execute(
                    f"INSERT INTO request_logs ({','.join(_COLUMNS)}) VALUES ({placeholders})", values
                )

    async def log(self, record: RequestLog) -> None:
        await asyncio.to_thread(self._log_sync, record)

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {','.join(_COLUMNS)} FROM request_logs ORDER BY id DESC LIMIT %s", (limit,)
                )
                rows = cur.fetchall()
        return [dict(zip(_COLUMNS, row)) for row in rows]

    def summary(self) -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*) AS total_requests,
                           SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok_requests,
                           COALESCE(SUM(cost_usd), 0) AS total_cost_usd,
                           COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
                           SUM(CASE WHEN cache_hit THEN 1 ELSE 0 END) AS cache_hits,
                           SUM(CASE WHEN fallback_used THEN 1 ELSE 0 END) AS fallbacks
                    FROM request_logs
                    """
                )
                row = cur.fetchone()
                cols = [d.name for d in cur.description]
        return dict(zip(cols, row))

    async def aclose(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None


def create_store(config: StorageConfig, repo_root: Path) -> RequestStore:
    backend = (config.backend or "sqlite").lower()
    if backend == "null":
        return NullStore()
    if backend == "postgres":
        if not config.postgres_dsn:
            raise ValueError("storage.backend=postgres requires storage.postgres_dsn or GATEWAY_POSTGRES_DSN")
        return PostgresStore(config.postgres_dsn)
    path = Path(config.sqlite_path)
    if not path.is_absolute():
        path = repo_root / path
    return SQLiteStore(path)
