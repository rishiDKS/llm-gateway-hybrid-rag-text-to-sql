"""FastAPI application for hybrid-rag."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .config import RagConfig
from .service import RagService


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1)
    collection: str | None = None
    mode: str = "hybrid_rerank"
    top_k: int | None = Field(default=None, ge=1, le=50)
    candidate_k: int | None = Field(default=None, ge=1, le=200)
    rerank_k: int | None = Field(default=None, ge=1, le=100)
    rewrite: bool | None = None
    filters: dict[str, Any] | None = None


class AnswerRequest(BaseModel):
    query: str = Field(min_length=1)
    collection: str | None = None
    mode: str = "hybrid_rerank"
    top_k: int = Field(default=4, ge=1, le=10)
    rewrite: bool | None = None
    model: str | None = None
    max_tokens: int = Field(default=180, ge=32, le=512)


class IngestRequest(BaseModel):
    documents: list[dict[str, Any]]
    strategy: str = "fixed"
    window_tokens: int = Field(default=220, ge=32, le=1024)
    overlap_tokens: int = Field(default=40, ge=0, le=256)
    source: str = "api-ingest"


class JudgeRequest(BaseModel):
    query: str
    answer_record: dict[str, Any]
    model: str | None = None


def create_app(cfg: RagConfig | None = None, *, service: RagService | None = None) -> FastAPI:
    config = cfg or (service.cfg if service is not None else RagConfig.from_yaml())
    svc = service or RagService(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield

    app = FastAPI(
        title="Hybrid RAG",
        version="0.1.0",
        description="BM25 + dense retrieval with RRF fusion, cross-encoder reranking, query rewriting and cited answers.",
        lifespan=lifespan,
    )
    app.state.config = config
    app.state.service = svc
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _error(status: int, message: str) -> JSONResponse:
        return JSONResponse(status_code=status, content={"error": {"message": message}})

    @app.exception_handler(ValueError)
    async def _value_error(request: Request, exc: ValueError) -> JSONResponse:
        return _error(400, str(exc))

    @app.exception_handler(KeyError)
    async def _key_error(request: Request, exc: KeyError) -> JSONResponse:
        return _error(404, str(exc).strip("'"))

    @app.get("/")
    async def root() -> dict[str, Any]:
        return {
            "service": "hybrid-rag",
            "endpoints": ["/health", "/v1/collections", "/v1/retrieve", "/v1/answer", "/v1/collections/{name}/ingest"],
        }

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return svc.health()

    @app.get("/v1/collections")
    async def collections() -> dict[str, Any]:
        return {
            "collections": svc.engine.collection_names(),
            "details": svc.health()["collections"],
            "default": svc.cfg.default_collection,
        }

    @app.post("/v1/retrieve")
    async def retrieve(req: RetrieveRequest) -> dict[str, Any]:
        return svc.retrieve(
            req.query,
            collection=req.collection,
            mode=req.mode,
            top_k=req.top_k,
            candidate_k=req.candidate_k,
            rerank_k=req.rerank_k,
            filters=req.filters,
            rewrite=req.rewrite,
        )

    @app.post("/v1/answer")
    async def answer(req: AnswerRequest) -> dict[str, Any]:
        return svc.answer(
            req.query,
            collection=req.collection,
            mode=req.mode,
            top_k=req.top_k,
            rewrite=req.rewrite,
            model=req.model,
            max_tokens=req.max_tokens,
        )

    @app.post("/v1/judge")
    async def judge(req: JudgeRequest) -> dict[str, Any]:
        return svc.judge(req.query, req.answer_record, model=req.model)

    @app.post("/v1/collections/{name}/ingest")
    async def ingest(name: str, req: IngestRequest) -> dict[str, Any]:
        meta = svc.ingest(
            name,
            req.documents,
            strategy=req.strategy,
            window_tokens=req.window_tokens,
            overlap_tokens=req.overlap_tokens,
            source=req.source,
        )
        return {"status": "ok", "collection": name, "meta": meta}

    return app


def app() -> FastAPI:  # uvicorn factory: `uvicorn rag.app:app --factory`
    return create_app()
