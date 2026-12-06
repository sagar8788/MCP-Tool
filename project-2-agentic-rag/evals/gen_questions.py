"""Generate candidate evaluation questions from the corpus with a local LLM.

  uv run python -m evals.gen_questions --n-single 130 --n-multi 50

Candidates go to ``evals/dataset/candidates.jsonl``. They are NOT the evaluation set. Each one
must be reviewed (see ``evals/dataset/README.md``) before it is copied to ``questions.jsonl``.
The script is resumable: ids already present in the file are skipped.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

from rag.config import CORPUS_SECTIONS, get_settings
from rag.ingest.chunking import Chunk, chunk_document, load_documents
from rag.llm import get_llm

OUT = Path(__file__).parent / "dataset" / "candidates.jsonl"
SECTION_WEIGHTS = {
    "library": 0.60,
    "tutorial": 0.12,
    "howto": 0.10,
    "reference": 0.10,
    "faq": 0.04,
    "using": 0.04,
}

SINGLE_PROMPT = """You write test questions for a search system over the official Python documentation.

Passage (from "{title}", section "{section}"):
\"\"\"
{text}
\"\"\"

Write ONE question that this passage answers. Rules:
- The question must make sense on its own. Name the specific module, function or concept; never say "the passage", "this document" or "the text".
- It must be answerable from the passage alone, and be specific enough that the passage is the best place to look.
- Give a short reference answer (1 to 3 sentences) using only facts in the passage.
- If the passage is mostly code or has no clear question to ask, return {{"question": null, "answer": null}}.

Reply with JSON only: {{"question": "...", "answer": "..."}}"""

MULTI_PROMPT = """You write test questions for a search system over the official Python documentation.

Passage A (from "{title_a}", section "{section_a}"):
\"\"\"
{text_a}
\"\"\"

Passage B (from "{title_b}", section "{section_b}"):
\"\"\"
{text_b}
\"\"\"

Write ONE question that can only be answered by combining facts from BOTH passages. Rules:
- It must make sense on its own and name the specific modules, functions or concepts.
- Never say "passage A", "passage B", "the passage" or "the text".
- Give a short reference answer (1 to 3 sentences) using only facts from the two passages.
- If the passages cannot be combined into a natural question, return {{"question": null, "answer": null}}.

Reply with JSON only: {{"question": "...", "answer": "..."}}"""


def prose_ratio(text: str) -> float:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    code = sum(
        1
        for ln in lines
        if ln.lstrip().startswith((">>>", "...", "$", "#")) or ln.startswith("    ")
    )
    return 1 - code / len(lines)


def candidate_chunks(rng: random.Random) -> dict[str, list[Chunk]]:
    s = get_settings()
    by_section: dict[str, list[Chunk]] = {k: [] for k in SECTION_WEIGHTS}
    for doc in load_documents(s.corpus_dir, CORPUS_SECTIONS):
        for c in chunk_document(doc):
            if len(c.text) >= 500 and prose_ratio(c.text) >= 0.6 and c.section:
                by_section[c.doc_id.split("/")[0]].append(c)
    for v in by_section.values():
        rng.shuffle(v)
    return by_section


def parse(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    q, a = d.get("question"), d.get("answer")
    if not isinstance(q, str) or not isinstance(a, str) or len(q) < 15 or len(a) < 10:
        return None
    if re.search(r"\b(passage|the text|this document|section above)\b", q, re.I):
        return None
    return {"question": q.strip(), "answer": a.strip()}


def gold(c: Chunk) -> dict:
    return {
        "doc_id": c.doc_id,
        "section": c.section,
        "char_start": c.char_start,
        "char_end": c.char_end,
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-single", type=int, default=130)
    ap.add_argument("--n-multi", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--provider", default="ollama")
    ap.add_argument("--model", default="qwen2.5:7b")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    pools = candidate_chunks(rng)
    llm = get_llm(args.provider, args.model, temperature=0.3, use_cache=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = (
        {json.loads(ln)["id"] for ln in OUT.read_text("utf-8").splitlines()}
        if OUT.exists()
        else set()
    )

    jobs: list[tuple[str, list[Chunk]]] = []
    for section, weight in SECTION_WEIGHTS.items():
        n = round(args.n_single * weight)
        for i, c in enumerate(pools[section][:n]):
            jobs.append((f"s-{section}-{i:03d}", [c]))
    # Multi-hop: two chunks from different sections of one document, or from two related documents.
    docs: dict[str, list[Chunk]] = {}
    for c in pools["library"] + pools["tutorial"] + pools["howto"]:
        docs.setdefault(c.doc_id, []).append(c)
    multi_docs = [d for d, cs in docs.items() if len({c.section for c in cs}) >= 2]
    rng.shuffle(multi_docs)
    for i, d in enumerate(multi_docs[: args.n_multi]):
        a, b = rng.sample([c for c in docs[d]], 2)
        if a.section == b.section:
            continue
        jobs.append((f"m-{i:03d}", [a, b]))

    print(f"{len(jobs)} jobs, {len(done)} already done")
    with OUT.open("a", encoding="utf-8") as out:
        for n, (jid, cs) in enumerate(jobs, 1):
            if jid in done:
                continue
            if len(cs) == 1:
                c = cs[0]
                prompt = SINGLE_PROMPT.format(title=c.title, section=c.section, text=c.text[:1800])
            else:
                a, b = cs
                prompt = MULTI_PROMPT.format(
                    title_a=a.title,
                    section_a=a.section,
                    text_a=a.text[:1400],
                    title_b=b.title,
                    section_b=b.section,
                    text_b=b.text[:1400],
                )
            res = parse(llm.invoke(prompt).content)
            status = "ok" if res else "skip"
            print(f"[{n}/{len(jobs)}] {jid} {status}", flush=True)
            if not res:
                continue
            rec = {
                "id": jid,
                "type": "single_hop" if len(cs) == 1 else "multi_hop",
                "question": res["question"],
                "reference_answer": res["answer"],
                "gold": [gold(c) for c in cs],
                "source": f"llm:{args.model}",
                "reviewed": False,
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
