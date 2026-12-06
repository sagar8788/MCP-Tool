"""End-to-end answer evaluation: run the agent, then score the answers.

  uv run python -m evals.generation_eval answer --subset mini --name gen-v1   # needs GROQ_API_KEY
  uv run python -m evals.generation_eval score  --name gen-v1                 # needs Ollama

Both steps are resumable. Answers go to ``reports/<name>/answers.jsonl`` and judge outputs to
``judgements.jsonl``, one line per question.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

from rag.agent import AgentConfig, RagAgent
from rag.config import ROOT
from rag.generate import clean_text, parse_citations
from rag.llm import get_judge_llm, get_llm, model_id
from rag.retrieval.hybrid import Retriever

from .gen_metrics import cited_relevance, context_precision, judge_faithfulness, judge_relevance
from .metrics import Span
from .retrieval_eval import QUESTIONS, percentile

# subset name -> (single_hop, multi_hop, unanswerable)
SUBSETS = {"mini": (30, 15, 26), "ci": (14, 6, 8), "full": (10_000, 10_000, 10_000)}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text("utf-8").splitlines() if ln.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def select(rows: list[dict], subset: str) -> list[dict]:
    """Deterministic stratified subset: the first N of each type in hash order."""
    n_single, n_multi, n_un = SUBSETS[subset]
    limits = {"single_hop": n_single, "multi_hop": n_multi, "unanswerable": n_un}
    out, taken = [], dict.fromkeys(limits, 0)
    for r in sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest()):
        if taken[r["type"]] < limits[r["type"]]:
            taken[r["type"]] += 1
            out.append(r)
    return sorted(out, key=lambda r: r["id"])


# ----------------------------------------------------------------------------- step 1: answers


def run_answers(subset: str, name: str, provider: str, model: str | None) -> None:
    out_dir = ROOT / "reports" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "answers.jsonl"
    done = {r["id"] for r in read_jsonl(path)}
    questions = select(read_jsonl(QUESTIONS), subset)
    llm = get_llm(provider, model)
    agent = RagAgent(Retriever(), llm, AgentConfig())
    meta = {
        "subset": subset,
        "n": len(questions),
        "llm": model_id(llm),
        "config": agent.cfg.__dict__,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    for i, q in enumerate(questions, 1):
        if q["id"] in done:
            continue
        t0 = time.perf_counter()
        try:
            res = agent.run(q["question"])
        except Exception as exc:  # provider limits: stop cleanly so the run can be resumed
            print(f"stopping at {q['id']}: {type(exc).__name__}: {str(exc)[:200]}")
            return
        append_jsonl(
            path,
            {
                "id": q["id"],
                "type": q["type"],
                "question": q["question"],
                "answer": res.answer.text,
                "declined": res.answer.declined,
                "cited": res.answer.cited,
                "queries": res.queries,
                "attempts": res.attempts,
                "best_score": res.best_score,
                "llm_calls": res.llm_calls,
                "latency_s": round(time.perf_counter() - t0, 2),
                "hits": [
                    {
                        k: getattr(h, k)
                        for k in ("chunk_id", "doc_id", "section", "text", "char_start", "char_end")
                    }
                    for h in res.hits
                ],
            },
        )
        print(
            f"[{i}/{len(questions)}] {q['id']} declined={res.answer.declined} attempts={res.attempts}",
            flush=True,
        )


# ----------------------------------------------------------------------------- step 2: scoring


def run_judge(name: str) -> None:
    from rag.models import embed_passages

    out_dir = ROOT / "reports" / name
    answers = [reparse(a) for a in read_jsonl(out_dir / "answers.jsonl")]
    path = out_dir / "judgements.jsonl"
    done = {r["id"] for r in read_jsonl(path)}
    llm = get_judge_llm()
    todo = [a for a in answers if not a["declined"] and a["id"] not in done]
    print(f"judging {len(todo)} answers with {model_id(llm)}")
    for i, a in enumerate(todo, 1):
        passages = [h["text"] for h in a["hits"]]
        faith = judge_faithfulness(llm, a["question"], a["answer"], passages)
        rel = judge_relevance(llm, embed_passages, a["question"], a["answer"])
        append_jsonl(
            path, {"id": a["id"], "faithfulness": faith, "relevance": rel, "judge": model_id(llm)}
        )
        print(f"[{i}/{len(todo)}] {a['id']} faith={faith['score']} rel={rel['score']}", flush=True)


def mean(xs: list[float]) -> float | None:
    return round(statistics.fmean(xs), 4) if xs else None


def reparse(a: dict) -> dict:
    """Apply the current text cleaning and citation parser to a stored answer."""
    if a["declined"]:
        return a
    text = clean_text(a["answer"])
    return {**a, "answer": text, "cited": parse_citations(text, len(a["hits"]))}


def summarize(name: str) -> dict:
    out_dir = ROOT / "reports" / name
    answers = [reparse(a) for a in read_jsonl(out_dir / "answers.jsonl")]
    judged = {r["id"]: r for r in read_jsonl(out_dir / "judgements.jsonl")}
    gold = {
        q["id"]: [Span(g["doc_id"], g["char_start"], g["char_end"]) for g in q["gold"]]
        for q in read_jsonl(QUESTIONS)
    }

    answerable = [a for a in answers if a["type"] != "unanswerable"]
    unans = [a for a in answers if a["type"] == "unanswerable"]
    answered = [a for a in answers if not a["declined"]]
    spans = lambda a: [Span(h["doc_id"], h["char_start"], h["char_end"]) for h in a["hits"]]  # noqa: E731

    cp = [context_precision(spans(a), gold[a["id"]]) for a in answerable]
    cr = [
        cited_relevance(spans(a), a["cited"], gold[a["id"]])
        for a in answered
        if a["type"] != "unanswerable"
    ]
    faith = [judged[a["id"]]["faithfulness"]["score"] for a in answered if a["id"] in judged]
    rel = [judged[a["id"]]["relevance"]["score"] for a in answered if a["id"] in judged]
    lat = [a["latency_s"] for a in answers]
    by_type = {
        t: {
            "n": sum(a["type"] == t for a in answers),
            "declined": mean([float(a["declined"]) for a in answers if a["type"] == t]),
            "faithfulness": mean(
                [
                    judged[a["id"]]["faithfulness"]["score"]
                    for a in answered
                    if a["type"] == t
                    and a["id"] in judged
                    and judged[a["id"]]["faithfulness"]["score"] is not None
                ]
            ),
        }
        for t in ("single_hop", "multi_hop", "unanswerable")
    }
    return {
        "n_questions": len(answers),
        "n_answered": len(answered),
        "n_judged": len(judged),
        "correct_decline_rate": mean([float(a["declined"]) for a in unans]),
        "wrongful_decline_rate": mean([float(a["declined"]) for a in answerable]),
        "context_precision": mean([x for x in cp if x is not None]),
        "faithfulness": mean([x for x in faith if x is not None]),
        "answer_relevance": mean([x for x in rel if x is not None]),
        "citation_rate": mean([float(bool(a["cited"])) for a in answered]),
        "cited_relevance": mean([x for x in cr if x is not None]),
        "judge_unparseable": sum(
            1
            for j in judged.values()
            if j["faithfulness"]["status"] != "ok" or j["relevance"]["status"] != "ok"
        ),
        "latency_s_p50": round(statistics.median(lat), 1) if lat else None,
        "latency_s_p95": round(percentile(lat, 0.95), 1) if lat else None,
        "mean_llm_calls": mean([a["llm_calls"] for a in answers]),
        "by_type": by_type,
    }


def to_markdown(name: str, s: dict, meta: dict) -> str:
    f = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    return (
        "\n".join(
            [
                f"# Generation eval: {name}",
                "",
                f"- Answer LLM: {meta.get('llm')}, subset `{meta.get('subset')}`, {s['n_questions']} questions "
                f"({s['n_answered']} answered, {s['n_judged']} judged)",
                f"- Judge: {s and 'Ollama qwen2.5:7b (local)'}. Judge outputs that could not be parsed: {s['judge_unparseable']}",
                "",
                "| Metric | Value |",
                "|---|---|",
                f"| Faithfulness (judge) | {f(s['faithfulness'])} |",
                f"| Answer relevance (judge + embeddings) | {f(s['answer_relevance'])} |",
                f"| Context precision (gold spans) | {f(s['context_precision'])} |",
                f"| Correct decline rate (unanswerable) | {f(s['correct_decline_rate'])} |",
                f"| Wrongful decline rate (answerable) | {f(s['wrongful_decline_rate'])} |",
                f"| Citation rate (answered) | {f(s['citation_rate'])} |",
                f"| Cited passages that are gold | {f(s['cited_relevance'])} |",
                f"| Latency p50 / p95 (s, includes LLM pacing) | {s['latency_s_p50']} / {s['latency_s_p95']} |",
                f"| Mean LLM calls per question | {f(s['mean_llm_calls'])} |",
                "",
                "| Type | n | declined | faithfulness |",
                "|---|---|---|---|",
                *[
                    f"| {t} | {v['n']} | {f(v['declined'])} | {f(v['faithfulness'])} |"
                    for t, v in s["by_type"].items()
                ],
            ]
        )
        + "\n"
    )


def write_summary(name: str) -> None:
    out_dir = ROOT / "reports" / name
    meta = (
        json.loads((out_dir / "meta.json").read_text("utf-8"))
        if (out_dir / "meta.json").exists()
        else {}
    )
    s = summarize(name)
    (out_dir / "generation.json").write_text(
        json.dumps({"meta": meta, **s}, indent=1), encoding="utf-8"
    )
    md = to_markdown(name, s, meta)
    (out_dir / "generation.md").write_text(md, encoding="utf-8")
    print(md)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("answer", help="run the agent on the subset")
    a.add_argument("--subset", choices=list(SUBSETS), default="mini")
    a.add_argument("--name", required=True)
    a.add_argument("--provider", default="groq")
    a.add_argument("--model", default="openai/gpt-oss-120b")
    s = sub.add_parser("score", help="judge the answers and write the summary")
    s.add_argument("--name", required=True)
    s.add_argument("--no-judge", action="store_true", help="only the rule-based metrics")
    args = ap.parse_args()
    if args.cmd == "answer":
        run_answers(args.subset, args.name, args.provider, args.model)
    else:
        if not args.no_judge:
            run_judge(args.name)
        write_summary(args.name)


if __name__ == "__main__":
    main()
