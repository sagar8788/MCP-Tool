"""Reciprocal Rank Fusion."""

from __future__ import annotations

from dataclasses import replace

from .types import Hit


def rrf(rankings: list[list[Hit]], k: int = 60, top_n: int | None = None) -> list[Hit]:
    """Fuse ranked lists. A hit's score is the sum of 1 / (k + rank) over the lists it is in.

    Ranks start at 1. Hits are matched by ``chunk_id``. Needs no score normalisation, which is
    why it suits mixing cosine similarities with BM25 scores. Ties keep the order of first
    appearance, so the result is deterministic.
    """
    scores: dict[str, float] = {}
    first: dict[str, Hit] = {}
    order: dict[str, int] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            first.setdefault(hit.chunk_id, hit)
            order.setdefault(hit.chunk_id, len(order))
    ids = sorted(scores, key=lambda i: (-scores[i], order[i]))
    fused = [replace(first[i], score=scores[i]) for i in ids]
    return fused[:top_n] if top_n else fused
