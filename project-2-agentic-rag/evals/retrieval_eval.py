"""Retrieval evaluation: recall@k, MRR and nDCG for each retrieval mode.

uv run python -m evals.retrieval_eval --name baseline
uv run python -m evals.retrieval_eval --modes dense hybrid_rerank --limit 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

from rag.config import ROOT
from rag.retrieval.hybrid import Retriever
from rag.retrieval.types import MODES

from .metrics import Span, aggregate, ndcg_at_k, recall_at_k, reciprocal_rank

QUESTIONS = Path(__file__).parent / "dataset" / "questions.jsonl"
KS = (1, 5, 10)


def split_of(question_id: str) -> str:
    """Deterministic dev/test split. Tune on dev only and report test."""
    return "dev" if int(hashlib.sha256(question_id.encode()).hexdigest(), 16) % 2 == 0 else "test"


def load_questions(
    path: Path = QUESTIONS, limit: int | None = None, split: str = "all"
) -> list[dict]:
    rows = [json.loads(ln) for ln in path.read_text("utf-8").splitlines() if ln.strip()]
    rows = [r for r in rows if r["type"] != "unanswerable" and r["gold"]]
    if split != "all":
        rows = [r for r in rows if split_of(r["id"]) == split]
    return rows[:limit] if limit else rows


def percentile(values: list[float], p: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


def evaluate_mode(retriever: Retriever, questions: list[dict], mode: str, top_n: int = 50) -> dict:
    per_q, lat = [], []
    for q in questions:
        res = retriever.search(q["question"], mode=mode, top_k=max(KS), top_n=top_n)
        lat.append(res.timings_ms["total_ms"])
        hits = [Span(h.doc_id, h.char_start, h.char_end) for h in res.hits]
        gold = [Span(g["doc_id"], g["char_start"], g["char_end"]) for g in q["gold"]]
        m = {f"recall@{k}": recall_at_k(hits, gold, k) for k in KS}
        m["mrr@10"] = reciprocal_rank(hits, gold, 10)
        m["ndcg@10"] = ndcg_at_k(hits, gold, 10)
        per_q.append({"id": q["id"], "type": q["type"], **m})
    metric_keys = [k for k in per_q[0] if k not in ("id", "type")]
    strip = lambda rows: [{k: r[k] for k in metric_keys} for r in rows]  # noqa: E731
    by_type = {
        t: aggregate(strip([r for r in per_q if r["type"] == t]))
        for t in sorted({r["type"] for r in per_q})
    }
    return {
        "mode": mode,
        "n": len(per_q),
        "overall": aggregate(strip(per_q)),
        "by_type": by_type,
        "latency_ms": {"p50": statistics.median(lat), "p95": percentile(lat, 0.95)},
        "per_question": per_q,
    }


def to_markdown(report: dict) -> str:
    cols = ["recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10"]
    lines = [
        f"# Retrieval eval: {report['name']}",
        "",
        f"- Questions: {report['n_questions']} (answerable only), collection `{report['collection']}`",
        f"- Candidates per signal before fusion/rerank: {report['top_n']}",
        "",
        "| Mode | " + " | ".join(cols) + " | p50 ms | p95 ms |",
        "|---|" + "---|" * (len(cols) + 2),
    ]
    for r in report["modes"]:
        o, lat = r["overall"], r["latency_ms"]
        lines.append(
            f"| {r['mode']} | "
            + " | ".join(f"{o[c]:.3f}" for c in cols)
            + f" | {lat['p50']:.0f} | {lat['p95']:.0f} |"
        )
    for r in report["modes"]:
        lines += [
            "",
            f"### {r['mode']} by question type",
            "| Type | " + " | ".join(cols) + " |",
            "|---|" + "---|" * len(cols),
        ]
        for t, o in r["by_type"].items():
            lines.append(f"| {t} | " + " | ".join(f"{o[c]:.3f}" for c in cols) + " |")
    return "\n".join(lines) + "\n"


def run(modes: list[str], questions: list[dict], top_n: int, name: str) -> dict:
    retriever = Retriever()
    retriever.search("warm up", mode="hybrid_rerank", top_k=1)  # load models before timing
    results = []
    for mode in modes:
        t0 = time.perf_counter()
        results.append(evaluate_mode(retriever, questions, mode, top_n))
        print(f"{mode}: done in {time.perf_counter() - t0:.0f}s", flush=True)
    return {
        "name": name,
        "collection": retriever.collection,
        "top_n": top_n,
        "n_questions": len(questions),
        "modes": results,
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--questions", type=Path, default=QUESTIONS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--split", choices=["all", "dev", "test"], default="all")
    ap.add_argument("--top-n", type=int, default=50)
    ap.add_argument("--name", default=time.strftime("retrieval-%Y%m%d-%H%M%S"))
    args = ap.parse_args()

    questions = load_questions(args.questions, args.limit, args.split)
    report = run(args.modes, questions, args.top_n, args.name)
    out = ROOT / "reports" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "retrieval.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    md = to_markdown(report)
    (out / "retrieval.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
