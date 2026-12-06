from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    use_cache: bool = True


class Citation(BaseModel):
    n: int
    chunk_id: str
    doc_id: str
    section: str
    score: float
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    declined: bool
    citations: list[Citation]
    retrieval_mode: str
    queries: list[str]
    cache_hit: bool = False
    cache_similarity: float | None = None
    latency_ms: float
    timings_ms: dict[str, float] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    collection: str


class MetricsResponse(BaseModel):
    requests: int
    errors: int
    declined: int
    cache_entries: int
    cache_hit_rate: float
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    latency_mean_ms: float | None
