"""Measure the running API: latency with and without the cache, hit rate and cache correctness.

  uv run rag-serve                                  # in another terminal (needs Qdrant and an LLM key)
  uv run python -m evals.api_bench --n 15

Pass 1 sends N original questions (all cache misses). Pass 2 sends one paraphrase of each:
a hit there is a correct reuse. Pass 3 sends N near-miss questions (a different question about
the same document as a pass-1 question): a hit there is a wrong answer served from the cache.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

import httpx

from rag.config import ROOT

from .cache_eval import PARAPHRASES, near_miss_pairs
from .retrieval_eval import QUESTIONS, percentile


def ask(client: httpx.Client, url: str, question: str) -> dict:
    t0 = time.perf_counter()
    r = client.post(f"{url}/query", json={"question": question})
    wall = (time.perf_counter() - t0) * 1000
    body = r.json() if r.status_code == 200 else {"error": r.text[:200]}
    return {"status": r.status_code, "wall_ms": wall, **body}


def stats(rows: list[dict]) -> dict:
    lat = [r["wall_ms"] for r in rows if r["status"] == 200]
    return {
        "n": len(rows),
        "errors": sum(r["status"] != 200 for r in rows),
        "cache_hits": sum(bool(r.get("cache_hit")) for r in rows),
        "p50_ms": round(statistics.median(lat)) if lat else None,
        "p95_ms": round(percentile(lat, 0.95)) if lat else None,
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--name", default="api-bench")
    args = ap.parse_args()

    paras = {
        p["id"]: p
        for p in (
            json.loads(ln) for ln in PARAPHRASES.read_text("utf-8").splitlines() if ln.strip()
        )
    }
    questions = {
        q["id"]: q
        for q in (json.loads(ln) for ln in QUESTIONS.read_text("utf-8").splitlines() if ln.strip())
    }
    originals = [questions[i] for i in sorted(paras)][: args.n]
    ids = {q["id"] for q in originals}
    # near misses: pairs whose first question was asked in pass 1 and whose second was not
    nm = [
        (a, b)
        for a, b in near_miss_pairs(list(questions.values()), 1000)
        if a["id"] in ids and b["id"] not in ids
    ]
    nm += [
        (b, a)
        for a, b in near_miss_pairs(list(questions.values()), 1000)
        if b["id"] in ids and a["id"] not in ids
    ]
    seen, near = set(), []
    for _, b in nm:
        if b["id"] not in seen:
            seen.add(b["id"])
            near.append(b)
    near = near[: args.n]

    with httpx.Client(timeout=180) as client:
        if client.get(f"{args.url}/health").status_code != 200:
            raise SystemExit("API not healthy")
        p1 = [ask(client, args.url, q["question"]) for q in originals]
        print("pass 1 done", flush=True)
        p2 = [ask(client, args.url, paras[q["id"]]["paraphrases"][0]) for q in originals]
        print("pass 2 done", flush=True)
        p3 = [ask(client, args.url, q["question"]) for q in near]
        metrics = client.get(f"{args.url}/metrics").json()

    result = {
        "pass1_originals": stats(p1),
        "pass2_paraphrases": stats(p2),
        "pass3_near_misses": stats(p3),
        "server_metrics": metrics,
        "false_hits": [
            {"question": q["question"], "matched": r.get("answer", "")[:120]}
            for q, r in zip(near, p3, strict=True)
            if r.get("cache_hit")
        ],
    }
    out = ROOT / "reports" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "api_bench.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "false_hits"}, indent=1))
    print(f"false hits: {len(result['false_hits'])}")


if __name__ == "__main__":
    main()
