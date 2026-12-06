import numpy as np
import pytest

from rag.cache import SemanticCache


def unit(*v):
    a = np.array(v, dtype=np.float32)
    return a / np.linalg.norm(a)


def make(**kw):
    return SemanticCache(dim=3, **kw)


def test_hit_when_similar_enough_and_miss_when_not():
    c = make(threshold=0.95)
    c.store("sort json keys", unit(1, 0, 0), "ANSWER", "cfg")
    near = unit(1, 0.1, 0)  # cosine about 0.995
    far = unit(1, 1, 0)  # cosine about 0.707
    assert c.lookup(near, "cfg").hit is True
    miss = c.lookup(far, "cfg")
    assert miss.hit is False and miss.similarity == pytest.approx(0.707, abs=0.01)


def test_value_and_matched_query_returned():
    c = make()
    c.store("q1", unit(0, 1, 0), {"answer": "x"}, "cfg")
    r = c.lookup(unit(0, 1, 0), "cfg")
    assert (
        r.value == {"answer": "x"}
        and r.matched_query == "q1"
        and r.similarity == pytest.approx(1.0)
    )


def test_different_config_never_hits():
    c = make()
    c.store("q", unit(1, 0, 0), "A", "mode=dense")
    assert c.lookup(unit(1, 0, 0), "mode=hybrid").hit is False


def test_expired_entries_are_ignored():
    c = make(ttl_s=10)
    c.store("q", unit(1, 0, 0), "A", "cfg", now=1000)
    assert c.lookup(unit(1, 0, 0), "cfg", now=1005).hit is True
    assert c.lookup(unit(1, 0, 0), "cfg", now=1011).hit is False


def test_stale_best_match_does_not_hide_a_valid_second_match():
    c = make(ttl_s=10)
    c.store("old", unit(1, 0, 0), "OLD", "cfg", now=0)
    c.store("new", unit(1, 0.05, 0), "NEW", "cfg", now=100)
    r = c.lookup(unit(1, 0, 0), "cfg", now=105)
    assert r.hit and r.value == "NEW"


def test_eviction_invalidate_and_hit_rate():
    c = make(max_entries=2)
    for i, v in enumerate([unit(1, 0, 0), unit(0, 1, 0), unit(0, 0, 1)]):
        c.store(f"q{i}", v, i, "cfg")
    assert len(c) == 2 and c.lookup(unit(1, 0, 0), "cfg").hit is False  # oldest evicted
    assert c.lookup(unit(0, 0, 1), "cfg").hit is True
    assert c.hit_rate == 0.5
    c.invalidate()
    assert len(c) == 0 and c.lookup(unit(0, 0, 1), "cfg").hit is False


def test_empty_cache_and_bad_threshold():
    assert make().lookup(unit(1, 0, 0), "cfg").hit is False
    with pytest.raises(ValueError):
        make(threshold=0)
