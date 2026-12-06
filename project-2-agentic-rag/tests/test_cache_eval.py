from evals.cache_eval import near_miss_pairs, pick_threshold, sweep


def test_sweep_computes_hit_and_false_hit_rates():
    rows = sweep([0.95, 0.9, 0.8], [0.93, 0.7], [0.85, 0.92, 0.99])
    assert [(r["hit_rate"], r["false_hit_rate"]) for r in rows] == [
        (2 / 3, 0.5),
        (1 / 3, 0.5),
        (0.0, 0.0),
    ]


def test_sweep_handles_empty_inputs():
    assert sweep([], [], [0.9]) == [{"threshold": 0.9, "hit_rate": 0.0, "false_hit_rate": 0.0}]


def test_pick_threshold_is_lowest_that_meets_the_false_hit_limit():
    rows = [
        {"threshold": 0.8, "hit_rate": 0.9, "false_hit_rate": 0.2},
        {"threshold": 0.9, "hit_rate": 0.7, "false_hit_rate": 0.01},
        {"threshold": 0.95, "hit_rate": 0.4, "false_hit_rate": 0.0},
    ]
    assert pick_threshold(rows, 0.01) == 0.9
    assert pick_threshold(rows, 0.0) == 0.95
    assert pick_threshold([{"threshold": 0.8, "hit_rate": 1, "false_hit_rate": 0.5}], 0.01) is None


def q(i, doc, type="single_hop"):
    return {
        "id": i,
        "type": type,
        "question": f"q{i}",
        "gold": [{"doc_id": doc, "char_start": 0, "char_end": 1}],
    }


def test_near_miss_pairs_share_a_document_and_differ_in_question():
    qs = [
        q("a", "d1"),
        q("b", "d1"),
        q("c", "d2"),
        q("d", "d2"),
        q("e", "d3"),
        q("u", "x", "unanswerable"),
    ]
    pairs = near_miss_pairs(qs, 10)
    assert len(pairs) == 2  # (a,b) and (c,d); d3 has one question, unanswerable ignored
    assert all(
        a["gold"][0]["doc_id"] == b["gold"][0]["doc_id"] and a["id"] != b["id"] for a, b in pairs
    )
    assert len(near_miss_pairs(qs, 1)) == 1
