"""Choose the semantic cache similarity threshold.

  uv run python -m evals.cache_eval paraphrases     # write paraphrases with the local LLM (once)
  uv run python -m evals.cache_eval evaluate        # threshold sweep, tuned on dev, reported on test

A cache hit is wrong when it returns the answer to a *different* question. The costly error is
therefore a false hit on a near-miss (same module, different fact), not a missed paraphrase.
Positives are paraphrases of real questions. Negatives are pairs of different questions about
the same document. The threshold is the lowest one whose false-hit rate on dev is at most
``--max-false-hit``; its hit rate and false-hit rate are then reported on the test half.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np

from rag.config import ROOT

from .gen_metrics import parse_json_object
from .retrieval_eval import QUESTIONS, split_of

PARAPHRASES = Path(__file__).parent / "dataset" / "paraphrases.jsonl"

PROMPT = """Rewrite each question below in two different ways. Keep the exact same meaning and the same
specific module, function and terms, but change the wording and sentence structure. Do not add or remove details.

{numbered}

Reply with JSON only, mapping each number to a list of two rewrites:
{{"1": ["rewrite a", "rewrite b"], "2": ["...", "..."]}}"""


def sweep(pos: list[float], neg: list[float], thresholds: list[float]) -> list[dict]:
    """Hit rate on paraphrases and false-hit rate on near-misses for each threshold."""
    return [
        {
            "threshold": t,
            "hit_rate": sum(p >= t for p in pos) / len(pos) if pos else 0.0,
            "false_hit_rate": sum(n >= t for n in neg) / len(neg) if neg else 0.0,
        }
        for t in thresholds
    ]


def pick_threshold(rows: list[dict], max_false_hit: float) -> float | None:
    """Lowest threshold whose false-hit rate does not exceed ``max_false_hit``."""
    ok = [r["threshold"] for r in rows if r["false_hit_rate"] <= max_false_hit]
    return min(ok) if ok else None


def near_miss_pairs(questions: list[dict], limit: int, seed: int = 0) -> list[tuple[dict, dict]]:
    """Different questions that point at the same document."""
    by_doc: dict[str, list[dict]] = {}
    for q in questions:
        if q["type"] != "unanswerable" and q["gold"]:
            by_doc.setdefault(q["gold"][0]["doc_id"], []).append(q)
    pairs = [p for qs in by_doc.values() for p in itertools.combinations(qs, 2)]
    random.Random(seed).shuffle(pairs)
    return pairs[:limit]


def make_paraphrases(n_questions: int = 60, batch: int = 6) -> None:
    from rag.llm import get_llm

    rows = [json.loads(ln) for ln in QUESTIONS.read_text("utf-8").splitlines() if ln.strip()]
    pool = [r for r in rows if r["type"] != "unanswerable"]
    random.Random(1).shuffle(pool)
    chosen = sorted(pool[:n_questions], key=lambda r: r["id"])
    llm = get_llm("ollama", "qwen2.5:7b", temperature=0.4, use_cache=True)
    done = (
        {json.loads(ln)["id"] for ln in PARAPHRASES.read_text("utf-8").splitlines()}
        if PARAPHRASES.exists()
        else set()
    )
    todo = [q for q in chosen if q["id"] not in done]
    with PARAPHRASES.open("a", encoding="utf-8") as out:
        for i in range(0, len(todo), batch):
            group = todo[i : i + batch]
            numbered = "\n".join(f"{n}. {q['question']}" for n, q in enumerate(group, 1))
            obj = parse_json_object(llm.invoke(PROMPT.format(numbered=numbered)).content) or {}
            for n, q in enumerate(group, 1):
                alts = obj.get(str(n))
                if isinstance(alts, list):
                    alts = [
                        a.strip()
                        for a in alts
                        if isinstance(a, str) and a.strip() and a.strip() != q["question"]
                    ]
                    if alts:
                        out.write(
                            json.dumps(
                                {"id": q["id"], "question": q["question"], "paraphrases": alts},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
            out.flush()
            print(f"{min(i + batch, len(todo))}/{len(todo)}", flush=True)


def evaluate(max_false_hit: float, name: str) -> None:
    from rag.models import embed_query

    paras = [json.loads(ln) for ln in PARAPHRASES.read_text("utf-8").splitlines() if ln.strip()]
    questions = [json.loads(ln) for ln in QUESTIONS.read_text("utf-8").splitlines() if ln.strip()]
    cos = lambda a, b: float(np.dot(embed_query(a), embed_query(b)))  # noqa: E731

    pos = [(split_of(p["id"]), cos(p["question"], alt)) for p in paras for alt in p["paraphrases"]]
    neg = [
        (split_of(a["id"]), cos(a["question"], b["question"]))
        for a, b in near_miss_pairs(questions, 400)
    ]
    thresholds = [round(x, 3) for x in np.arange(0.70, 1.0001, 0.01)]

    def part(rows, split):
        return [s for sp, s in rows if split == "all" or sp == split]

    dev = sweep(part(pos, "dev"), part(neg, "dev"), thresholds)
    chosen = pick_threshold(dev, max_false_hit)
    test = {r["threshold"]: r for r in sweep(part(pos, "test"), part(neg, "test"), thresholds)}
    allr = {r["threshold"]: r for r in sweep(part(pos, "all"), part(neg, "all"), thresholds)}
    lines = [
        "# Semantic cache threshold",
        "",
        f"Paraphrase pairs: {len(pos)} (dev {len(part(pos, 'dev'))}, test {len(part(pos, 'test'))}). "
        f"Near-miss pairs: {len(neg)} (dev {len(part(neg, 'dev'))}, test {len(part(neg, 'test'))}).",
        f"Median similarity: paraphrases {np.median(part(pos, 'all')):.3f}, near-misses {np.median(part(neg, 'all')):.3f}.",
        f"Rule: lowest threshold with dev false-hit rate <= {max_false_hit:.0%}. **Chosen: {chosen}**",
        "",
        "| Threshold | hit rate (dev) | false-hit (dev) | hit rate (test) | false-hit (test) |",
        "|---|---|---|---|---|",
    ]
    for r in dev:
        if (
            r["threshold"] in (0.8, 0.85, 0.88, 0.9, 0.92, 0.94, 0.95, 0.96, 0.98)
            or r["threshold"] == chosen
        ):
            t = test[r["threshold"]]
            mark = " **<- chosen**" if r["threshold"] == chosen else ""
            lines.append(
                f"| {r['threshold']:.2f}{mark} | {r['hit_rate']:.2f} | {r['false_hit_rate']:.3f} | {t['hit_rate']:.2f} | {t['false_hit_rate']:.3f} |"
            )
    md = "\n".join(lines) + "\n"
    print(md)
    out = ROOT / "reports" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache.md").write_text(md, encoding="utf-8")
    (out / "cache.json").write_text(
        json.dumps(
            {"chosen": chosen, "dev": dev, "test": list(test.values()), "all": list(allr.values())},
            indent=1,
        ),
        encoding="utf-8",
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("paraphrases")
    e = sub.add_parser("evaluate")
    e.add_argument("--max-false-hit", type=float, default=0.01)
    e.add_argument("--name", default="cache")
    args = ap.parse_args()
    if args.cmd == "paraphrases":
        make_paraphrases()
    else:
        evaluate(args.max_false_hit, args.name)


if __name__ == "__main__":
    main()
