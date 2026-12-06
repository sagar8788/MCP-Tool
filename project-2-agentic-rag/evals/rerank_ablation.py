"""Compare reranker settings on one split of the questions.

  uv run python -m evals.rerank_ablation --split dev --name rerank-dev
  uv run python -m evals.rerank_ablation --split test --variants B C   # confirm the winner once

Choose settings on ``dev``. Report ``test`` only for the chosen setting, so the number is not
tuned on the questions it is measured on.
"""

from __future__ import annotations

import argparse
import json
import sys

from rag.config import ROOT
from rag.retrieval.hybrid import Retriever

from .retrieval_eval import evaluate_mode, load_questions

# name -> (candidates scored by the cross-encoder, show the heading to the cross-encoder)
VARIANTS = {
    "A": (None, False),  # baseline: all 50 fused candidates, chunk text only
    "B": (None, True),  # 50 candidates, with "title - section" heading
    "C": (20, True),
    "D": (10, True),
}
COLS = ["recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    questions = load_questions(split=args.split)
    retriever = Retriever()
    retriever.search("warm up", mode="hybrid_rerank", top_k=1)
    rows = [("hybrid (no rerank)", evaluate_mode(retriever, questions, "hybrid"))]
    print(f"hybrid: done ({len(questions)} questions, split={args.split})", flush=True)
    for name in args.variants:
        n, heading = VARIANTS[name]
        retriever.rerank_n, retriever.rerank_heading = n, heading
        res = evaluate_mode(retriever, questions, "hybrid_rerank")
        rows.append((f"{name}: rerank top-{n or 50}, heading={heading}", res))
        print(f"{name}: done", flush=True)

    lines = [
        f"# Rerank ablation, split={args.split}, n={len(questions)}",
        "",
        "| Setting | " + " | ".join(COLS) + " | p50 ms |",
        "|---|" + "---|" * (len(COLS) + 1),
    ]
    for label, r in rows:
        o = r["overall"]
        lines.append(
            f"| {label} | "
            + " | ".join(f"{o[c]:.3f}" for c in COLS)
            + f" | {r['latency_ms']['p50']:.0f} |"
        )
    md = "\n".join(lines) + "\n"
    print(md)
    if args.name:
        out = ROOT / "reports" / args.name
        out.mkdir(parents=True, exist_ok=True)
        (out / "rerank_ablation.md").write_text(md, encoding="utf-8")
        (out / "rerank_ablation.json").write_text(
            json.dumps(
                [
                    {"setting": lbl, **{k: v for k, v in r.items() if k != "per_question"}}
                    for lbl, r in rows
                ],
                indent=1,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
