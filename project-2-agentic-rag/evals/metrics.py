"""Retrieval metrics: recall@k, MRR and nDCG@k with span-based relevance.

A gold item is a span ``{doc_id, char_start, char_end}`` inside an original document. A
retrieved chunk is relevant to a gold item when it is from the same document and its
character range overlaps the gold span. Spans refer to the source text, not to chunk ids, so
the gold labels stay valid if the chunking strategy changes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    doc_id: str
    char_start: int
    char_end: int


def overlaps(hit: Span, gold: Span) -> bool:
    return (
        hit.doc_id == gold.doc_id
        and hit.char_start < gold.char_end
        and gold.char_start < hit.char_end
    )


def relevance(hits: Sequence[Span], gold: Sequence[Span]) -> list[bool]:
    """True for each ranked hit that overlaps at least one gold span."""
    return [any(overlaps(h, g) for g in gold) for h in hits]


def recall_at_k(hits: Sequence[Span], gold: Sequence[Span], k: int) -> float:
    """Share of gold spans covered by the top-k hits. Multi-hop questions need every span."""
    if not gold:
        raise ValueError("recall is undefined without gold spans")
    top = hits[:k]
    return sum(any(overlaps(h, g) for h in top) for g in gold) / len(gold)


def reciprocal_rank(hits: Sequence[Span], gold: Sequence[Span], k: int | None = None) -> float:
    rel = relevance(hits[:k] if k else hits, gold)
    for rank, is_rel in enumerate(rel, start=1):
        if is_rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(hits: Sequence[Span], gold: Sequence[Span], k: int) -> float:
    """Binary-relevance nDCG. Each gold span can be credited once, by its best-ranked hit.

    Crediting a gold span only once stops several overlapping chunks of the same passage from
    inflating the score, and keeps nDCG within [0, 1].
    """
    if not gold:
        raise ValueError("nDCG is undefined without gold spans")
    credited: set[int] = set()
    dcg = 0.0
    for rank, h in enumerate(hits[:k], start=1):
        new = [i for i, g in enumerate(gold) if i not in credited and overlaps(h, g)]
        if new:
            credited.add(new[0])
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(gold), k) + 1))
    return dcg / ideal


def aggregate(per_question: list[dict[str, float]]) -> dict[str, float]:
    """Mean of every metric over questions."""
    if not per_question:
        return {}
    keys = per_question[0].keys()
    return {k: sum(q[k] for q in per_question) / len(per_question) for k in keys}
