import json

import pytest
from evals import review_cli as rc


def row(i, t="single_hop"):
    return {
        "id": i,
        "type": t,
        "question": f"q {i}",
        "reference_answer": "a",
        "gold": [],
        "source": "x",
    }


def test_pending_skips_accepted_and_rejected():
    cands = [row("a"), row("b"), row("c")]
    assert [c["id"] for c in rc.pending(cands, [row("a")], [{"id": "c"}])] == ["b"]
    assert rc.pending([], [], []) == []


def test_freeze_writes_sorted_questions_and_version(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "QUESTIONS", tmp_path / "questions.jsonl")
    monkeypatch.setattr(rc, "VERSION", tmp_path / "VERSION.json")
    info = rc.freeze([row("s-2"), row("m-1", "multi_hop"), row("s-1")])
    lines = (tmp_path / "questions.jsonl").read_text("utf-8").splitlines()
    assert [json.loads(x)["id"] for x in lines] == ["m-1", "s-1", "s-2"]
    assert info["n_questions"] == 3 and info["by_type"] == {"multi_hop": 1, "single_hop": 2}
    assert json.loads((tmp_path / "VERSION.json").read_text("utf-8"))["sha256"] == info["sha256"]


def test_freeze_is_deterministic(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "QUESTIONS", tmp_path / "q.jsonl")
    monkeypatch.setattr(rc, "VERSION", tmp_path / "v.json")
    rows = [row("b"), row("a")]
    assert rc.freeze(rows)["sha256"] == rc.freeze(list(reversed(rows)))["sha256"]


def test_freeze_rejects_duplicate_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "QUESTIONS", tmp_path / "q.jsonl")
    monkeypatch.setattr(rc, "VERSION", tmp_path / "v.json")
    with pytest.raises(SystemExit):
        rc.freeze([row("a"), row("a")])


def test_jsonl_helpers_roundtrip(tmp_path):
    p = tmp_path / "x.jsonl"
    assert rc.read_jsonl(p) == []
    rc.append_jsonl(p, {"id": "é", "n": 1})
    rc.append_jsonl(p, {"id": "b"})
    assert [r["id"] for r in rc.read_jsonl(p)] == ["é", "b"]
