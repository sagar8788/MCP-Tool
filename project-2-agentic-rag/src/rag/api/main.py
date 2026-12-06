"""FastAPI service: POST /query, GET /health, GET /metrics.

Run:  uv run rag-serve        (or: uvicorn rag.api.main:create_app --factory)
"""

from __future__ import annotations

import os
import statistics
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool

from ..agent import AgentConfig, RagAgent
from ..cache import SemanticCache
from ..config import get_settings
from .schemas import Citation, HealthResponse, MetricsResponse, QueryRequest, QueryResponse

MAX_LATENCIES = 2000


class Stats:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests = 0
        self.errors = 0
        self.declined = 0
        self.latencies: list[float] = []

    def record(self, ms: float, declined: bool) -> None:
        with self.lock:
            self.requests += 1
            self.declined += int(declined)
            self.latencies = (self.latencies + [ms])[-MAX_LATENCIES:]

    def pct(self, p: float) -> float | None:
        with self.lock:
            if not self.latencies:
                return None
            s = sorted(self.latencies)
            return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


def build_agent() -> RagAgent:
    from ..llm import get_llm
    from ..retrieval.hybrid import Retriever

    cfg = AgentConfig(
        mode=os.environ.get("RETRIEVAL_MODE", "hybrid"),
        gate=os.environ.get("GATE", "dense_top"),
        min_score=float(os.environ.get("MIN_SCORE", "0.757")),
    )
    return RagAgent(Retriever(rerank_n=10, rerank_heading=True), get_llm(), cfg)


def create_app(
    agent: RagAgent | None = None,
    cache: SemanticCache | None = None,
    embed: Callable[[str], np.ndarray] | None = None,
) -> FastAPI:
    """Build the app. Arguments are injectable so tests can run without models or Qdrant."""
    state: dict = {}
    stats = Stats()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["agent"] = agent if agent is not None else build_agent()
        # `is not None`, not truthiness: an empty SemanticCache has len() == 0 and is falsy.
        state["cache"] = (
            cache
            if cache is not None
            else SemanticCache(
                threshold=float(os.environ.get("CACHE_THRESHOLD", "0.95"))
            )  # threshold from evals/cache_eval.py
        )
        if embed is None:
            from ..models import embed_query

            state["embed"] = embed_query
        else:
            state["embed"] = embed
        yield

    app = FastAPI(title="Python docs RAG", version="0.1.0", lifespan=lifespan)

    def config_hash() -> str:
        a: RagAgent = state["agent"]
        model = getattr(a.llm, "model_name", None) or getattr(a.llm, "model", "llm")
        return f"{a.cfg.mode}|{model}|{get_settings().collection}|{a.cfg.min_score}|{a.cfg.top_k}"

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", collection=get_settings().collection)

    @app.get("/metrics", response_model=MetricsResponse)
    def metrics() -> MetricsResponse:
        c: SemanticCache = state["cache"]
        return MetricsResponse(
            requests=stats.requests,
            errors=stats.errors,
            declined=stats.declined,
            cache_entries=len(c),
            cache_hit_rate=c.hit_rate,
            latency_p50_ms=stats.pct(0.5),
            latency_p95_ms=stats.pct(0.95),
            latency_mean_ms=statistics.fmean(stats.latencies) if stats.latencies else None,
        )

    @app.post("/query", response_model=QueryResponse)
    async def query(req: QueryRequest) -> QueryResponse:
        t0 = time.perf_counter()
        try:
            return await run_in_threadpool(_answer, req, t0)
        except HTTPException:
            raise
        except Exception as exc:  # surface a clean error, keep the server alive
            stats.errors += 1
            raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}") from exc

    def _answer(req: QueryRequest, t0: float) -> QueryResponse:
        a: RagAgent = state["agent"]
        c: SemanticCache = state["cache"]
        key = config_hash()
        vec = state["embed"](req.question)
        look = c.lookup(vec, key) if req.use_cache else None
        if look and look.hit:
            payload = look.value.model_copy(deep=True)
            payload.cache_hit = True
            payload.cache_similarity = look.similarity
            payload.latency_ms = (time.perf_counter() - t0) * 1000
            stats.record(payload.latency_ms, payload.declined)
            return payload

        res = a.run(req.question)
        cites = [
            Citation(
                n=i,
                chunk_id=h.chunk_id,
                doc_id=h.doc_id,
                section=h.section,
                score=h.score,
                snippet=" ".join(h.text.split())[:200],
            )
            for i, h in enumerate(res.hits, 1)
            if i in res.answer.cited
        ]
        payload = QueryResponse(
            answer=res.answer.text,
            declined=res.answer.declined,
            citations=cites,
            retrieval_mode=a.cfg.mode,
            queries=res.queries,
            cache_hit=False,
            latency_ms=(time.perf_counter() - t0) * 1000,
            timings_ms=res.timings_ms,
        )
        if req.use_cache:
            c.store(req.question, vec, payload.model_copy(deep=True), key)
        stats.record(payload.latency_ms, payload.declined)
        return payload

    return app


def main() -> None:
    import uvicorn

    uvicorn.run(
        "rag.api.main:create_app",
        factory=True,
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
    )


if __name__ == "__main__":
    main()
