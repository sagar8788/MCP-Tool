from __future__ import annotations

from dataclasses import dataclass, field

MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    chunk_index: int
    char_start: int
    char_end: int
    score: float = 0.0

    @classmethod
    def from_payload(cls, chunk_id: str, payload: dict, score: float) -> Hit:
        return cls(
            chunk_id=str(chunk_id),
            doc_id=payload["doc_id"],
            title=payload["title"],
            section=payload["section"],
            text=payload["text"],
            chunk_index=payload["chunk_index"],
            char_start=payload["char_start"],
            char_end=payload["char_end"],
            score=float(score),
        )


@dataclass
class SearchResult:
    hits: list[Hit]
    mode: str
    timings_ms: dict[str, float] = field(default_factory=dict)
    # Scores usable to decide whether the question is answerable: dense_top (cosine similarity of
    # the best dense match) and, when reranked, rerank_top (cross-encoder score).
    signals: dict[str, float] = field(default_factory=dict)
