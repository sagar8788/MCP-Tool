"""Can the faithfulness judge tell a supported answer from one with a planted false claim?

  uv run python -m evals.judge_check --name gen-v1 --n 12

For N answered questions it judges two versions with the same passages:
  original : the agent's answer
  planted  : the same answer plus one fabricated sentence that the passages do not support
A useful judge scores the planted version lower. We report how often it does (and by how much).
This is a sanity check with planted errors, not a calibration against human labels.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

from rag.config import ROOT
from rag.llm import get_judge_llm, model_id

from .gen_metrics import judge_faithfulness
from .generation_eval import read_jsonl, reparse

# Fabrications that sound like documentation but are not in the Python docs.
PLANTED = [
    "This behaviour was removed in Python 3.12 and now raises a DeprecationWarning.",
    "It is thread-safe and releases the GIL for the whole call.",
    "On Windows this requires administrator rights.",
    "The default value changed to 1024 in Python 3.11.",
    "It is implemented in pure Python and is about ten times slower than the C version.",
    "It also accepts a timeout argument, which defaults to 30 seconds.",
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="gen-v1")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--version", choices=["v1", "v2", "v3"], default="v3")
    args = ap.parse_args()

    out_dir = ROOT / "reports" / args.name
    answers = [reparse(a) for a in read_jsonl(out_dir / "answers.jsonl") if not a["declined"]][
        : args.n
    ]
    llm = get_judge_llm()
    rows = []
    for i, a in enumerate(answers):
        passages = [h["text"] for h in a["hits"]]
        planted = f"{a['answer']} {PLANTED[i % len(PLANTED)]}"
        orig = judge_faithfulness(llm, a["question"], a["answer"], passages, args.version)
        bad = judge_faithfulness(llm, a["question"], planted, passages, args.version)
        for r in (orig, bad):
            if r["status"].startswith("error"):
                raise SystemExit(f"Judge call failed ({r['status']}). Is Ollama running?")
        rows.append(
            {
                "id": a["id"],
                "original": orig["score"],
                "planted": bad["score"],
                "planted_claim_flagged": any(not c["supported"] for c in bad["claims"]),
            }
        )
        print(
            f"[{i + 1}/{len(answers)}] {a['id']} original={orig['score']} planted={bad['score']}",
            flush=True,
        )

    valid = [r for r in rows if r["original"] is not None and r["planted"] is not None]
    lower = sum(r["planted"] < r["original"] for r in valid)
    summary = {
        "judge": model_id(llm),
        "version": args.version,
        "n": len(valid),
        "planted_scored_lower": lower,
        "planted_scored_lower_rate": lower / len(valid) if valid else None,
        "mean_original": statistics.fmean(r["original"] for r in valid) if valid else None,
        "mean_planted": statistics.fmean(r["planted"] for r in valid) if valid else None,
        "rows": rows,
    }
    (out_dir / f"judge_check_{args.version}.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
