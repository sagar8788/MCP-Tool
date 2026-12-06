from evals.gate import GATED, compare, flat, render


def report():
    base = {
        "retrieval": {
            "hybrid": {"recall@5": 0.9, "recall@10": 0.95, "mrr@10": 0.85, "ndcg@10": 0.87}
        },
        "decline": {"threshold": 0.757, "answerable_kept": 0.95, "unanswerable_declined": 0.8},
    }
    return base


def test_identical_reports_pass():
    rows, ok = compare(report(), report())
    assert ok and all(r["passed"] for r in rows) and len(rows) == len(GATED)


def test_small_drop_within_tolerance_passes_and_large_drop_fails():
    cur = report()
    cur["retrieval"]["hybrid"]["mrr@10"] = 0.82  # drop 0.03 <= 0.05
    assert compare(cur, report())[1]
    cur["retrieval"]["hybrid"]["mrr@10"] = 0.70  # drop 0.15
    rows, ok = compare(cur, report())
    assert not ok
    assert [r["metric"] for r in rows if not r["passed"]] == ["hybrid.mrr@10"]


def test_improvements_never_fail():
    cur = report()
    cur["retrieval"]["hybrid"]["recall@5"] = 1.0
    assert compare(cur, report())[1]


def test_decline_regression_is_gated():
    cur = report()
    cur["decline"]["unanswerable_declined"] = 0.4
    rows, ok = compare(cur, report())
    assert not ok and [r["metric"] for r in rows if not r["passed"]] == [
        "decline.unanswerable_declined"
    ]


def test_flat_and_render():
    f = flat(report())
    assert f["hybrid.ndcg@10"] == 0.87 and f["decline.answerable_kept"] == 0.95
    cur = report()
    cur["retrieval"]["hybrid"]["ndcg@10"] = 0.5
    assert "**FAIL**" in render(compare(cur, report())[0])
