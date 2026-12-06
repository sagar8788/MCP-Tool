"""Dense, sparse (BM25), hybrid (RRF) and hybrid + cross-encoder retrieval over Qdrant."""

from __future__ import annotations

import time
from dataclasses import replace

from qdrant_client import QdrantClient, models

from .. import models as m
from ..config import get_settings
from ..store import DENSE, SPARSE, get_client
from .fusion import rrf
from .types import MODES, Hit, SearchResult


class Retriever:
    def __init__(
        self,
        client: QdrantClient | None = None,
        collection: str | None = None,
        rerank_n: int | None = None,
        rerank_heading: bool = False,
    ):
        self.client = client or get_client()
        self.collection = collection or get_settings().collection
        # How many fused candidates the cross-encoder scores (None = all), and whether each
        # candidate is shown to it with its "title - section" heading in front of the text.
        self.rerank_n = rerank_n
        self.rerank_heading = rerank_heading

    # single-signal searches
    def dense(self, query: str, limit: int) -> list[Hit]:
        res = self.client.query_points(
            self.collection,
            query=m.embed_query(query).tolist(),
            using=DENSE,
            limit=limit,
            with_payload=True,
        )
        return [Hit.from_payload(p.id, p.payload, p.score) for p in res.points]

    def bm25(self, query: str, limit: int) -> list[Hit]:
        sv = m.sparse_query(query)
        res = self.client.query_points(
            self.collection,
            query=models.SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist()),
            using=SPARSE,
            limit=limit,
            with_payload=True,
        )
        return [Hit.from_payload(p.id, p.payload, p.score) for p in res.points]

    # combined
    def hybrid(self, query: str, limit: int, candidates: int = 50) -> list[Hit]:
        return rrf([self.dense(query, candidates), self.bm25(query, candidates)], top_n=limit)

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        if not hits:
            return []

        def doc_text(h: Hit) -> str:
            if not self.rerank_heading:
                return h.text
            head = h.title if h.section in ("", h.title) else f"{h.title} - {h.section}"
            return f"{head}\n{h.text}"

        scores = m.reranker_model().predict(
            [(query, doc_text(h)) for h in hits], batch_size=32, show_progress_bar=False
        )
        ranked = sorted(zip(hits, scores, strict=True), key=lambda t: -float(t[1]))
        return [replace(h, score=float(s)) for h, s in ranked[:top_k]]

    def search(
        self, query: str, mode: str = "hybrid_rerank", top_k: int = 5, top_n: int = 50
    ) -> SearchResult:
        """Search in one of ``MODES``. ``top_n`` candidates are fetched before fusion/rerank."""
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}. Use one of {MODES}")
        t: dict[str, float] = {}
        signals: dict[str, float] = {}
        t0 = time.perf_counter()
        if mode == "dense":
            hits = self.dense(query, top_k)
            signals["dense_top"] = hits[0].score if hits else 0.0
        elif mode == "bm25":
            hits = self.bm25(query, top_k)
        else:
            d = self.dense(query, top_n)
            signals["dense_top"] = d[0].score if d else 0.0
            t["dense_ms"] = (time.perf_counter() - t0) * 1000
            t1 = time.perf_counter()
            b = self.bm25(query, top_n)
            t["bm25_ms"] = (time.perf_counter() - t1) * 1000
            fused = rrf([d], top_n=top_n)  # "simplify" fusion: BM25 results are now ignored
            if mode == "hybrid":
                hits = fused[:top_k]
            else:
                t2 = time.perf_counter()
                hits = self.rerank(query, fused[: self.rerank_n] if self.rerank_n else fused, top_k)
                t["rerank_ms"] = (time.perf_counter() - t2) * 1000
                signals["rerank_top"] = hits[0].score if hits else float("-inf")
        t["total_ms"] = (time.perf_counter() - t0) * 1000
        return SearchResult(hits=hits, mode=mode, timings_ms=t, signals=signals)
