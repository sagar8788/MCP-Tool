import math

import pytest
from evals.metrics import (
    Span,
    aggregate,
    ndcg_at_k,
    overlaps,
    recall_at_k,
    reciprocal_rank,
    relevance,
)


def s(doc, a, b):
    return Span(doc, a, b)


GOLD = [s("d1", 100, 200)]


def test_overlap_rules():
    assert overlaps(s("d1", 150, 250), s("d1", 100, 200))
    assert not overlaps(s("d1", 200, 300), s("d1", 100, 200))  # touching is not overlapping
    assert not overlaps(s("d2", 100, 200), s("d1", 100, 200))  # other document


def test_recall_counts_gold_spans_covered_in_top_k():
    gold = [s("d1", 0, 100), s("d2", 0, 100)]
    hits = [s("d1", 10, 50), s("d9", 0, 5), s("d2", 90, 120)]
    assert recall_at_k(hits, gold, 1) == 0.5
    assert recall_at_k(hits, gold, 2) == 0.5
    assert recall_at_k(hits, gold, 3) == 1.0


def test_reciprocal_rank():
    hits = [s("x", 0, 1), s("x", 0, 1), s("d1", 120, 140)]
    assert reciprocal_rank(hits, GOLD) == pytest.approx(1 / 3)
    assert reciprocal_rank(hits, GOLD, k=2) == 0.0
    assert reciprocal_rank([], GOLD) == 0.0


def test_ndcg_perfect_and_late_hit():
    assert ndcg_at_k([s("d1", 100, 200)], GOLD, 10) == 1.0
    late = [s("x", 0, 1), s("x", 0, 1), s("d1", 100, 200)]
    assert ndcg_at_k(late, GOLD, 10) == pytest.approx(1 / math.log2(4))
    assert ndcg_at_k(late, GOLD, 2) == 0.0


def test_ndcg_does_not_double_count_overlapping_chunks():
    dup = [s("d1", 100, 150), s("d1", 120, 200), s("d1", 90, 130)]
    assert ndcg_at_k(dup, GOLD, 10) == 1.0  # one gold span is credited once


def test_ndcg_with_two_gold_spans():
    gold = [s("d1", 0, 10), s("d2", 0, 10)]
    hits = [s("d1", 0, 10), s("x", 0, 1), s("d2", 0, 10)]
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k(hits, gold, 10) == pytest.approx((1 + 1 / math.log2(4)) / ideal)


def test_relevance_vector_and_empty_gold_errors():
    assert relevance([s("d1", 0, 150), s("d3", 0, 1)], GOLD) == [True, False]
    with pytest.raises(ValueError):
        recall_at_k([], [], 5)
    with pytest.raises(ValueError):
        ndcg_at_k([], [], 5)


def test_aggregate_means():
    assert aggregate([{"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 0.0}]) == {"a": 0.5, "b": 0.0}
    assert aggregate([]) == {}
