"""Shared fixtures: synthetic Spider-shaped SQLite databases (no raw data needed)."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from platform_shared.clients import LLMResponse  # noqa: E402

from analyst.agent import AnalystAgent  # noqa: E402
from analyst.config import AnalystConfig  # noqa: E402


def _make_db(path: Path, statements: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    try:
        for stmt in statements:
            con.execute(stmt)
        con.commit()
    finally:
        con.close()


@pytest.fixture(scope="session")
def spider_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("spider")
    db_root = root / "spider_data" / "database"
    _make_db(
        db_root / "concert_singer" / "concert_singer.sqlite",
        [
            "CREATE TABLE singer (Singer_ID INTEGER PRIMARY KEY, Name TEXT, Country TEXT, Age INTEGER, Famous_Title TEXT)",
            "CREATE TABLE concert (concert_ID INTEGER PRIMARY KEY, concert_Name TEXT, Stadium_ID INTEGER, Year INTEGER)",
            "CREATE TABLE stadium (Stadium_ID INTEGER PRIMARY KEY, Location TEXT, Name TEXT, Capacity INTEGER)",
            "INSERT INTO singer VALUES (1, 'Joe Sharp', 'Netherlands', 52, 'Born So Bright'), (2, 'Tim Ash', 'France', 38, 'Learning To Fly'), (3, 'John Nizinik', 'France', 60, 'The Winding Road')",
            "INSERT INTO concert VALUES (1, 'Auditorium 1', 1, 2014), (2, 'Auditorium 2', 1, 2015), (3, 'Festival', 2, 2016)",
            "INSERT INTO stadium VALUES (1, 'Raith Rovers', 'Bayview Stadium', 2000), (2, 'Rome', 'Stadio Olimpico', 70000)",
        ],
    )
    _make_db(
        db_root / "hr_db" / "hr_db.sqlite",
        [
            "CREATE TABLE employee (id INTEGER PRIMARY KEY, name TEXT, salary REAL, dept_id INTEGER)",
            "CREATE TABLE department (id INTEGER PRIMARY KEY, name TEXT)",
            "INSERT INTO employee VALUES (1, 'Ann', 100.0, 1), (2, 'Bob', 80.0, 1), (3, 'Cid', 90.0, 2)",
            "INSERT INTO department VALUES (1, 'Eng'), (2, 'Ops')",
        ],
    )
    return root


@pytest.fixture()
def config(spider_dir: Path) -> AnalystConfig:
    cfg = AnalystConfig()
    cfg.data.spider_dir = str(spider_dir)
    cfg.safety.max_rows = 500
    cfg.safety.timeout_s = 1.0
    cfg.model.name = "coder"
    cfg.model.max_tokens = 300
    return cfg


@pytest.fixture()
def catalog(spider_dir: Path):
    from analyst.spider import SpiderCatalog

    return SpiderCatalog(spider_dir)


class FakeGateway:
    """Scripted GatewayClient stand-in (records every chat call)."""

    def __init__(self, script: list[object] | None = None, default: str = "```sql\nSELECT count(*) FROM singer;\n```"):
        self.script = list(script or [])
        self.default = default
        self.calls: list[dict] = []

    def chat(self, messages, *, model="auto", temperature=0.0, max_tokens=512, stop=None, extra=None, timeout_s=None):
        self.calls.append({"messages": list(messages), "model": model, "temperature": temperature, "max_tokens": max_tokens})
        item = self.script.pop(0) if self.script else self.default
        if isinstance(item, Exception):
            raise item
        return LLMResponse(
            content=str(item),
            model=model,
            provider="coder",
            served_by="coder",
            usage={"prompt_tokens": 120, "completion_tokens": 18},
            latency_ms=4.0,
            cost_usd=0.00006,
            attempts=1,
            route_reason="explicit_model",
        )


class FakeRetriever:
    def __init__(self, schema_db: str = "concert_singer", schema_text: str | None = None, examples: list[dict] | None = None):
        self.schema_db = schema_db
        self.schema_text = schema_text or "CREATE TABLE singer (Singer_ID INTEGER PRIMARY KEY, Name TEXT, Age INTEGER);"
        self.examples = examples if examples is not None else [
            {"doc_id": "train::0001", "title": "Train example (other_db)", "text": "Question: How many rows?\nSQL: SELECT count(*) FROM items;", "metadata": {"db_id": "other_db", "kind": "example"}, "score": 0.5, "rerank_score": 1.2},
        ]
        self.calls: list[dict] = []

    def retrieve(self, query, *, collection="k8s_docs", mode="hybrid_rerank", top_k=5, candidate_k=30, rerank_k=20, rewrite=None, extra=None):
        self.calls.append({"query": query, "collection": collection, "mode": mode, "top_k": top_k, "candidate_k": candidate_k, "rerank_k": rerank_k, "extra": extra})
        if collection == "spider_schema":
            hits = [
                {
                    "doc_id": f"schema::{self.schema_db}",
                    "chunk_id": "c0",
                    "title": f"Spider database schema: {self.schema_db}",
                    "text": f"Database: {self.schema_db}\nNumber of tables: 1\nTable names: singer\n\nDDL:\n{self.schema_text}",
                    "metadata": {"db_id": self.schema_db, "kind": "schema"},
                    "score": 0.9,
                }
            ]
            return {"hits": hits[:top_k], "mode": mode, "latency_ms": {"total_ms": 12.5}, "collection": collection}
        hits = [{**ex, "chunk_id": f"c{i}"} for i, ex in enumerate(self.examples)]
        return {"hits": hits[:top_k], "mode": mode, "latency_ms": {"total_ms": 45.0}, "collection": collection}


@pytest.fixture()
def fake_retriever() -> FakeRetriever:
    return FakeRetriever()


@pytest.fixture()
def fake_gateway() -> FakeGateway:
    return FakeGateway()


@pytest.fixture()
def agent(config: AnalystConfig, catalog, fake_gateway: FakeGateway, fake_retriever: FakeRetriever) -> AnalystAgent:
    return AnalystAgent(config, gateway=fake_gateway, retriever=fake_retriever, catalog=catalog)
