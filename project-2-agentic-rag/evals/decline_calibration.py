"""Choose the signal and threshold the agent uses to decline unanswerable questions.

  uv run python -m evals.decline_calibration --name decline

For every question we record the top retrieval score from three signals: dense cosine
similarity, BM25 score, and the cross-encoder score of the best reranked chunk. AUC says how
well each signal separates answerable from unanswerable questions. The threshold is chosen on
the dev half and its error rates are reported on the test half.
"""

from __future__ import annotations

import argparse
import json
import sys

from rag.config import ROOT
from rag.retrieval.hybrid import Retriever

from .retrieval_eval import QUESTIONS, split_of


def top_score(hits: list) -> float:
    return hits[0].score if hits else 0.0


def auc(pos: list[float], neg: list[float]) -> float:
    """P(score of a random answerable question > score of a random unanswerable one)."""
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def best_threshold(pos: list[float], neg: list[float], min_keep: float = 0.9) -> float:
    """Highest threshold that still answers at least ``min_keep`` of answerable questions.

    Declining more unanswerable questions is better, but never at the price of refusing
    answerable ones, so the recall constraint comes first.
    """
    candidates = sorted(set(pos + neg))
    ok = [t for t in candidates if sum(p >= t for p in pos) / len(pos) >= min_keep]
    return max(ok) if ok else min(candidates)


def rates(pos: list[float], neg: list[float], t: float) -> dict[str, float]:
    return {
        "answerable_kept": sum(p >= t for p in pos) / len(pos),
        "unanswerable_declined": sum(n < t for n in neg) / len(neg),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="decline")
    ap.add_argument("--min-keep", type=float, default=0.9)
    args = ap.parse_args()

    rows = [json.loads(ln) for ln in QUESTIONS.read_text("utf-8").splitlines() if ln.strip()]
    r = Retriever(rerank_n=10, rerank_heading=True)
    r.search("warm up", mode="hybrid_rerank", top_k=1)
    recs = []
    for i, q in enumerate(rows, 1):
        recs.append(
            {
                "id": q["id"],
                "answerable": q["type"] != "unanswerable",
                "split": split_of(q["id"]),
                "dense": top_score(r.dense(q["question"], 1)),
                "bm25": top_score(r.bm25(q["question"], 1)),
                "rerank": r.search(q["question"], mode="hybrid_rerank", top_k=1, top_n=50)
                .hits[0]
                .score,
            }
        )
        if i % 25 == 0:
            print(f"{i}/{len(rows)}", flush=True)

    out = {"signals": {}}
    lines = [
        "# Decline calibration",
        "",
        f"Answerable: {sum(x['answerable'] for x in recs)}, unanswerable: {sum(not x['answerable'] for x in recs)}",
        "",
        "| Signal | AUC (all) | threshold (from dev) | kept (dev) | declined (dev) | kept (test) | declined (test) |",
        "|---|---|---|---|---|---|---|",
    ]
    for sig in ("dense", "bm25", "rerank"):

        def split_scores(split: str, ans: bool, sig=sig) -> list[float]:
            return [
                x[sig]
                for x in recs
                if x["answerable"] == ans and (split == "all" or x["split"] == split)
            ]

        a = auc(split_scores("all", True), split_scores("all", False))
        t = best_threshold(split_scores("dev", True), split_scores("dev", False), args.min_keep)
        dev = rates(split_scores("dev", True), split_scores("dev", False), t)
        test = rates(split_scores("test", True), split_scores("test", False), t)
        out["signals"][sig] = {"auc": a, "threshold": t, "dev": dev, "test": test}
        lines.append(
            f"| {sig} | {a:.3f} | {t:.3f} | {dev['answerable_kept']:.2f} | {dev['unanswerable_declined']:.2f} "
            f"| {test['answerable_kept']:.2f} | {test['unanswerable_declined']:.2f} |"
        )
    md = "\n".join(lines) + "\n"
    print(md)
    d = ROOT / "reports" / args.name
    d.mkdir(parents=True, exist_ok=True)
    (d / "decline.md").write_text(md, encoding="utf-8")
    (d / "decline.json").write_text(
        json.dumps({**out, "records": recs}, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
