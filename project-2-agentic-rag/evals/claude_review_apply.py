"""Apply the recorded AI review decisions to the candidate questions.

The decisions in ``dataset/claude_decisions.jsonl`` were made by Claude (an AI model) after
reading each candidate next to its source passage. This script turns them into
``reviewed.jsonl`` with ``reviewer: "claude"`` so the provenance stays explicit. It does not
claim human review. A human can re-review with ``uv run rag-review``.

Decision fields: id, action (a=accept, e=edit and accept, r=reject), optional question and
answer overrides, ``gold_keep`` (indices of the gold spans to keep, 0-based) and ``type``.
"""

from __future__ import annotations

import json

from .review_cli import CANDIDATES, DIR, REJECTED, REVIEWED, UNANSWERABLE, read_jsonl

DECISIONS = DIR / "claude_decisions.jsonl"
EXTRA = (
    DIR / "claude_written.jsonl"
)  # questions written by Claude (multi-hop pairs), already checked
REVIEWER = "claude"


def apply() -> dict[str, int]:
    cands = {c["id"]: c for c in read_jsonl(CANDIDATES)}
    decisions = {}
    for d in read_jsonl(DECISIONS):
        decisions[d["id"]] = d  # a later decision for the same id wins
    unknown = set(decisions) - set(cands)
    if unknown:
        raise SystemExit(f"Decisions for unknown ids: {sorted(unknown)}")

    accepted, rejected = [], []
    for cid, c in cands.items():
        d = decisions.get(cid)
        if d is None:
            continue  # undecided
        if d["action"] == "r":
            rejected.append({"id": cid, "question": c["question"]})
            continue
        row = dict(c)
        if d.get("question"):
            row["question"] = d["question"]
        if d.get("answer"):
            row["reference_answer"] = d["answer"]
        if d.get("gold_keep") is not None:
            row["gold"] = [row["gold"][i] for i in d["gold_keep"]]
        if d.get("type"):
            row["type"] = d["type"]
        if d["action"] == "e":
            row["edited"] = True
        accepted.append({**row, "reviewed": True, "reviewer": REVIEWER})

    for u in read_jsonl(UNANSWERABLE):
        accepted.append({**u, "reviewed": True, "reviewer": REVIEWER})
    for x in read_jsonl(EXTRA):
        accepted.append({**x, "reviewed": True, "reviewer": REVIEWER})

    for path, rows in ((REVIEWED, accepted), (REJECTED, rejected)):
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
    undecided = [cid for cid in cands if cid not in decisions]
    counts: dict[str, int] = {}
    for r in accepted:
        counts[r["type"]] = counts.get(r["type"], 0) + 1
    return {
        "accepted": len(accepted),
        "rejected": len(rejected),
        "undecided": len(undecided),
        **counts,
    }


if __name__ == "__main__":
    print(json.dumps(apply(), indent=2))
