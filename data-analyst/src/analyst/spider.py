"""Spider dataset access: deterministic subset sampling, schema DDL and RAG docs.

The benchmark lives outside the project folder (shared raw data) and is never
modified. Every SQLite connection opened here is read-only.
"""

from __future__ import annotations

import json
import math
import random
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import sqlglot
from sqlglot import exp

DB_ID_RE = re.compile(r"^[A-Za-z0-9_]+$")


# ---------------------------------------------------------------------------
# SQL feature extraction (used for sampling strata, reporting and order checks)
# ---------------------------------------------------------------------------
def sql_features(sql: str) -> dict[str, Any]:
    """Compute coarse structural features of a SQL query. Never raises."""
    out: dict[str, Any] = {
        "joins": 0,
        "has_group": False,
        "has_having": False,
        "has_nested": False,
        "has_set_op": False,
        "has_order": False,
        "has_limit": False,
        "has_distinct": False,
        "parse_ok": False,
    }
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:  # noqa: BLE001
        return out
    out["parse_ok"] = True
    out["joins"] = sum(1 for _ in tree.find_all(exp.Join))
    out["has_group"] = any(True for _ in tree.find_all(exp.Group))
    out["has_having"] = any(True for _ in tree.find_all(exp.Having))
    out["has_nested"] = len(list(tree.find_all(exp.Select))) > 1
    out["has_set_op"] = any(isinstance(n, (exp.Union, exp.Intersect, exp.Except)) for n in tree.walk())
    out["has_order"] = tree.args.get("order") is not None
    out["has_limit"] = tree.args.get("limit") is not None
    out["has_distinct"] = any(True for _ in tree.find_all(exp.Distinct))
    return out


def classify_complexity(sql: str) -> str:
    """Heuristic strata (we do not have official Spider hardness labels in the parquet).

    simple  : single SELECT over one table, no GROUP BY / HAVING / nested query
    complex : >=2 joins, set operations, join+group/having, or nested query with join
    medium  : everything in between (one join, GROUP BY, HAVING, or a nested query)
    """
    f = sql_features(sql)
    if not f["parse_ok"]:
        return "unknown"
    joins = f["joins"]
    if joins >= 2 or f["has_set_op"] or (joins >= 1 and (f["has_group"] or f["has_having"])) or (
        f["has_nested"] and joins >= 1
    ):
        return "complex"
    if joins == 1 or f["has_group"] or f["has_having"] or f["has_nested"]:
        return "medium"
    return "simple"


def is_order_sensitive(sql: str) -> bool:
    """Spider convention: ordering matters when the gold query has a top-level ORDER BY."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:  # noqa: BLE001
        return False
    return tree.args.get("order") is not None


# ---------------------------------------------------------------------------
# Deterministic stratified sampling
# ---------------------------------------------------------------------------
def _allocate(counts: dict[str, int], n: int, min_per_db: int = 2) -> dict[str, int]:
    dbs = sorted(counts)
    if n >= sum(counts.values()):
        return {db: counts[db] for db in dbs}
    total = sum(counts.values())
    alloc = {db: min(min_per_db, counts[db]) for db in dbs}
    remaining = n - sum(alloc.values())
    if remaining < 0:
        raise ValueError(f"sample size {n} is smaller than min_per_db * #dbs")
    # Largest-remainder proportional allocation of the remaining slots.
    quotas = {db: remaining * counts[db] / total for db in dbs}
    floors = {db: min(int(math.floor(quotas[db])), counts[db] - alloc[db]) for db in dbs}
    for db in dbs:
        alloc[db] += floors[db]
    leftover = n - sum(alloc.values())
    order = sorted(dbs, key=lambda db: (-(quotas[db] - math.floor(quotas[db])), db))
    i = 0
    while leftover > 0:
        db = order[i % len(order)]
        if alloc[db] < counts[db]:
            alloc[db] += 1
            leftover -= 1
        i += 1
    return alloc


def sample_validation(
    val_df: pd.DataFrame,
    *,
    n: int = 150,
    seed: int = 20261219,
) -> list[dict[str, Any]]:
    """Deterministically sample n validation questions.

    Stratified by database (proportional with at least 2 questions per database)
    and within each database round-robin across complexity buckets so easy and
    multi-join questions are both represented. Independent of row order.
    """
    df = val_df.reset_index().rename(columns={"index": "original_index"})
    counts = {str(k): int(v) for k, v in df["db_id"].value_counts().items()}
    alloc = _allocate(counts, n, min_per_db=2)
    selected: list[dict[str, Any]] = []
    for db in sorted(counts):
        sub = df[df["db_id"] == db].sort_values("original_index")
        buckets: dict[str, list[Any]] = {}
        for _, row in sub.iterrows():
            sql = str(row["query"])
            bucket = classify_complexity(sql)
            buckets.setdefault(bucket, []).append(row)
        db_rng = random.Random(f"{seed}:{db}")
        bucket_order = sorted(buckets)
        for b in bucket_order:
            db_rng.shuffle(buckets[b])
        # Rotate which bucket goes first using the seeded RNG for extra neutrality.
        if bucket_order:
            shift = db_rng.randrange(len(bucket_order))
            bucket_order = bucket_order[shift:] + bucket_order[:shift]
        picks = []
        max_len = max((len(buckets[b]) for b in bucket_order), default=0)
        for i in range(max_len):
            for b in bucket_order:
                if i < len(buckets[b]) and len(picks) < alloc[db]:
                    picks.append(buckets[b][i])
        for row in picks:
            sql = str(row["query"]).strip()
            orig_idx = int(row["original_index"])
            feats = sql_features(sql)
            selected.append(
                {
                    "id": f"spider_v_{orig_idx + 1:04d}",
                    "original_index": orig_idx,
                    "db_id": str(row["db_id"]),
                    "question": str(row["question"]).strip(),
                    "gold_sql": sql,
                    "complexity": classify_complexity(sql),
                    "order_sensitive": is_order_sensitive(sql),
                    "features": {
                        "joins": feats["joins"],
                        "has_group": feats["has_group"],
                        "has_nested": feats["has_nested"],
                        "has_set_op": feats["has_set_op"],
                    },
                }
            )
    selected.sort(key=lambda r: (r["db_id"], r["original_index"]))
    assert len(selected) == n, f"expected {n} sampled questions, got {len(selected)}"
    assert len({r["id"] for r in selected}) == n, "duplicate ids in sample"
    return selected


def build_eval_subset(
    spider_dir: Path,
    out_path: Path,
    *,
    n: int = 150,
    seed: int = 20261219,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    val_df = pd.read_parquet(spider_dir / "validation.parquet")
    items = sample_validation(val_df, n=n, seed=seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    stats = {
        "n": len(items),
        "seed": seed,
        "source": "validation.parquet",
        "db_counts": dict(sorted(Counter(i["db_id"] for i in items).items())),
        "complexity_counts": dict(sorted(Counter(i["complexity"] for i in items).items())),
        "order_sensitive": sum(1 for i in items if i["order_sensitive"]),
        "unique_dbs": len({i["db_id"] for i in items}),
    }
    return items, stats


# ---------------------------------------------------------------------------
# Spider catalog: read-only DB access + schema documents
# ---------------------------------------------------------------------------
class SpiderCatalog:
    """Read-only access to Spider SQLite databases and schema metadata."""

    def __init__(self, spider_dir: str | Path) -> None:
        self.spider_dir = Path(spider_dir)
        self.database_dir = self.spider_dir / "spider_data" / "database"
        self._schema_cache: dict[str, str] = {}
        self._tables_cache: dict[str, list[str]] = {}

    # -- discovery ---------------------------------------------------------
    def db_ids(self) -> list[str]:
        if not self.database_dir.exists():
            return []
        return sorted(p.name for p in self.database_dir.iterdir() if p.is_dir() and self.db_path(p.name).exists())

    def db_path(self, db_id: str) -> Path:
        if not DB_ID_RE.match(db_id or ""):
            raise ValueError(f"invalid db_id: {db_id!r}")
        return self.database_dir / db_id / f"{db_id}.sqlite"

    def validate_db_id(self, db_id: str) -> str:
        if not DB_ID_RE.match(db_id or "") or not self.db_path(db_id).exists():
            raise ValueError(f"unknown Spider database: {db_id!r}")
        return db_id

    # -- metadata ----------------------------------------------------------
    def _ro_connection(self, db_id: str) -> sqlite3.Connection:
        path = self.db_path(db_id)
        if not path.exists():
            raise FileNotFoundError(f"Spider database not found: {path}")
        uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
        con = sqlite3.connect(uri, uri=True)
        con.execute("PRAGMA query_only = ON")
        return con

    def tables(self, db_id: str) -> list[str]:
        if db_id not in self._tables_cache:
            with self._ro_connection(db_id) as con:
                rows = con.execute(
                    "SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            self._tables_cache[db_id] = [str(r[0]) for r in rows]
        return list(self._tables_cache[db_id])

    def schema_ddl(self, db_id: str) -> str:
        """Compact CREATE TABLE statements (authoritative, straight from SQLite)."""
        if db_id not in self._schema_cache:
            with self._ro_connection(db_id) as con:
                rows = con.execute(
                    "SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL "
                    "AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            parts = []
            for name, sql in rows:
                clean = re.sub(r"\s+", " ", str(sql)).strip()
                if not clean.endswith(";"):
                    clean += ";"
                parts.append(clean)
            self._schema_cache[db_id] = "\n".join(parts)
        return self._schema_cache[db_id]

    def schema_doc(self, db_id: str) -> dict[str, Any]:
        tables = self.tables(db_id)
        ddl = self.schema_ddl(db_id)
        text = f"Database: {db_id}\nNumber of tables: {len(tables)}\nTable names: {', '.join(tables)}\n\nDDL:\n{ddl}"
        return {
            "id": f"schema::{db_id}",
            "title": f"Spider database schema: {db_id}",
            "text": text,
            "metadata": {"db_id": db_id, "kind": "schema", "num_tables": len(tables)},
        }

    def schema_docs(self) -> list[dict[str, Any]]:
        return [self.schema_doc(db_id) for db_id in self.db_ids()]

    def table_info(self, db_id: str, table: str) -> list[dict[str, Any]]:
        with self._ro_connection(db_id) as con:
            rows = con.execute(f'PRAGMA table_info("{table.replace(chr(34), chr(34) * 2)}")').fetchall()
        return [{"name": r[1], "type": r[2], "notnull": bool(r[3]), "pk": bool(r[5])} for r in rows]


def load_eval_subset(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def example_docs(spider_dir: Path) -> list[dict[str, Any]]:
    """Few-shot bank built ONLY from Spider train.parquet (never validation/test)."""
    train = pd.read_parquet(Path(spider_dir) / "train.parquet")
    docs: list[dict[str, Any]] = []
    for idx, row in train.reset_index(drop=True).iterrows():
        q = str(row["question"]).strip()
        sql = str(row["query"]).strip()
        if not q or not sql:
            continue
        docs.append(
            {
                "id": f"train::{idx:04d}",
                "title": f"Train example ({row['db_id']})",
                "text": f"Question: {q}\nSQL: {sql}",
                "metadata": {
                    "db_id": str(row["db_id"]),
                    "kind": "example",
                    "complexity": classify_complexity(sql),
                },
            }
        )
    return docs
