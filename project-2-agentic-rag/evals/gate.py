"""Retrieval regression gate for CI.

  uv run python -m evals.gate                    # run the gate; exit 1 on regression
  uv run python -m evals.gate --update-baseline  # accept the current numbers as the new baseline

The gate runs on a small, deterministic corpus so it fits in a CI job: the documents behind a
fixed set of questions plus fixed distractor documents, indexed in memory. It needs no Docker, no
API key and no LLM. It checks hybrid retrieval quality and whether the decline signal still
separates answerable from unanswerable questions. ``baseline.json`` is committed, and changing it
is an explicit act (``--update-baseline``), so a regression cannot slip in unnoticed.

Environment knobs, used only to demonstrate that the gate can fail:
  CI_CHUNK_CHARS   chunk size in characters (default 1200)
  CI_DISABLE_BM25  set to 1 to make "hybrid" use the dense signal only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from qdrant_client import QdrantClient

from rag.agent import AgentConfig
from rag.config import CORPUS_SECTIONS, get_settings
from rag.ingest.chunking import chunk_document, load_documents
from rag.ingest.indexer import index_chunks
from rag.retrieval.hybrid import Retriever

from .retrieval_eval import QUESTIONS, evaluate_mode

BASELINE = Path(__file__).parent / "baseline.json"
N_SINGLE, N_MULTI, N_UNANSWERABLE, N_DISTRACTOR_DOCS = 30, 10, 12, 30

# metric -> (allowed absolute drop). One question flipping moves recall by about 0.025 here.
GATED = {
    "hybrid.recall@5": 0.05,
    "hybrid.recall@10": 0.05,
    "hybrid.mrr@10": 0.05,
    "hybrid.ndcg@10": 0.05,
    "decline.answerable_kept": 0.10,
    "decline.unanswerable_declined": 0.15,
}


def _order(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())


def ci_questions() -> tuple[list[dict], list[dict]]:
    rows = [json.loads(ln) for ln in QUESTIONS.read_text("utf-8").splitlines() if ln.strip()]
    pick = {"single_hop": N_SINGLE, "multi_hop": N_MULTI, "unanswerable": N_UNANSWERABLE}
    chosen = {t: _order([r for r in rows if r["type"] == t])[:n] for t, n in pick.items()}
    answerable = chosen["single_hop"] + chosen["multi_hop"]
    return answerable, chosen["unanswerable"]


def ci_documents(answerable: list[dict]):
    s = get_settings()
    docs = {d.doc_id: d for d in load_documents(s.corpus_dir, CORPUS_SECTIONS)}
    needed = {g["doc_id"] for q in answerable for g in q["gold"]}
    others = sorted(
        (d for d in docs if d not in needed), key=lambda d: hashlib.sha256(d.encode()).hexdigest()
    )
    keep = needed | set(others[:N_DISTRACTOR_DOCS])
    return [docs[d] for d in sorted(keep)]


def build_retriever(docs) -> Retriever:
    chars = int(os.environ.get("CI_CHUNK_CHARS", "1200"))
    chunks = [
        c for d in docs for c in chunk_document(d, target_chars=chars, max_chars=int(chars * 1.4))
    ]
    client = QdrantClient(":memory:")
    index_chunks(client, "ci", chunks, recreate=True)
    print(f"CI corpus: {len(docs)} documents, {len(chunks)} chunks", flush=True)
    return Retriever(client=client, collection="ci")


def run_gate_metrics() -> dict:
    answerable, unanswerable = ci_questions()
    retriever = build_retriever(ci_documents(answerable))
    if os.environ.get("CI_DISABLE_BM25") == "1":
        retriever.bm25 = lambda query, limit: []  # type: ignore[method-assign]
    modes = {
        m: evaluate_mode(retriever, answerable, m)["overall"] for m in ("dense", "bm25", "hybrid")
    }

    thr = AgentConfig().min_score

    def top(q):
        hits = retriever.dense(q["question"], 1)
        return hits[0].score if hits else 0.0

    a = [top(q) for q in answerable]
    u = [top(q) for q in unanswerable]
    decline = {
        "threshold": thr,
        "answerable_kept": sum(x >= thr for x in a) / len(a),
        "unanswerable_declined": sum(x < thr for x in u) / len(u),
    }
    return {
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "retrieval": modes,
        "decline": decline,
        "config": {
            "chunk_chars": int(os.environ.get("CI_CHUNK_CHARS", "1200")),
            "embed_model": get_settings().embed_model,
        },
    }


def flat(report: dict) -> dict[str, float]:
    out = {f"{m}.{k}": v for m, o in report["retrieval"].items() for k, v in o.items()}
    out.update({f"decline.{k}": v for k, v in report["decline"].items()})
    return out


def compare(current: dict, baseline: dict) -> tuple[list[dict], bool]:
    cur, base = flat(current), flat(baseline)
    rows, ok = [], True
    for metric, tol in GATED.items():
        drop = base[metric] - cur[metric]
        passed = drop <= tol + 1e-9
        ok &= passed
        rows.append(
            {
                "metric": metric,
                "baseline": base[metric],
                "current": cur[metric],
                "drop": drop,
                "tolerance": tol,
                "passed": passed,
            }
        )
    return rows, ok


def render(rows: list[dict]) -> str:
    lines = [
        "| Metric | Baseline | Current | Drop | Allowed | Result |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['metric']} | {r['baseline']:.3f} | {r['current']:.3f} | {r['drop']:+.3f} | {r['tolerance']:.2f} | "
            f"{'pass' if r['passed'] else '**FAIL**'} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--out", default=None, help="write the current report here (JSON)")
    args = ap.parse_args()

    current = run_gate_metrics()
    if args.out:
        Path(args.out).write_text(json.dumps(current, indent=1), encoding="utf-8")
    if args.update_baseline:
        BASELINE.write_text(json.dumps(current, indent=1), encoding="utf-8")
        print(f"Baseline written to {BASELINE}")
        return
    if not BASELINE.exists():
        raise SystemExit("No baseline.json. Run with --update-baseline first.")
    rows, ok = compare(current, json.loads(BASELINE.read_text("utf-8")))
    table = render(rows)
    print(table)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write("## Retrieval gate\n\n" + table)
    if not ok:
        print("GATE FAILED: a gated metric dropped by more than its tolerance.")
        sys.exit(1)
    print("Gate passed.")


if __name__ == "__main__":
    main()
