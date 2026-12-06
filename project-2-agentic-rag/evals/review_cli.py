"""Human review of candidate evaluation questions.

  uv run rag-review                 # review pending candidates, one at a time
  uv run rag-review --stats         # show progress
  uv run rag-review --freeze        # build questions.jsonl from the accepted ones

For each question you see the source passage(s) from the docs. Judge three things:
  1. Can the question be answered from the shown passage(s) alone?
  2. Does it make sense on its own (no "the passage", names the module or function)?
  3. Is the reference answer correct and supported by the passage?
Keys: [a]ccept  [e]dit then accept  [r]eject  [s]kip  [q]uit.
For unanswerable questions, accept only if the Python docs really do not answer it.
Progress is saved after every decision, so you can quit and resume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from rag.config import get_settings

DIR = Path(__file__).parent / "dataset"
CANDIDATES = DIR / "candidates.jsonl"
UNANSWERABLE = DIR / "unanswerable.jsonl"
REVIEWED = DIR / "reviewed.jsonl"  # accepted by a human
REJECTED = DIR / "rejected.jsonl"
QUESTIONS = DIR / "questions.jsonl"  # frozen evaluation set
VERSION = DIR / "VERSION.json"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text("utf-8").splitlines() if ln.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def pending(candidates: list[dict], reviewed: list[dict], rejected: list[dict]) -> list[dict]:
    decided = {r["id"] for r in reviewed} | {r["id"] for r in rejected}
    return [c for c in candidates if c["id"] not in decided]


def gold_text(g: dict) -> str:
    path = get_settings().corpus_dir / f"{g['doc_id']}.txt"
    text = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    return text[g["char_start"] : g["char_end"]]


def freeze(reviewed: list[dict]) -> dict:
    """Write questions.jsonl from human-accepted rows and return a summary."""
    rows = sorted(reviewed, key=lambda r: r["id"])
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("Duplicate question ids in reviewed.jsonl")
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    QUESTIONS.write_text(body, encoding="utf-8")
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["type"]] = counts.get(r["type"], 0) + 1
    info = {
        "version": "v1",
        "n_questions": len(rows),
        "by_type": counts,
        "sha256": hashlib.sha256(body.encode()).hexdigest(),
        "reviewed_by": sorted({r.get("reviewer", "unknown") for r in rows}),
    }
    VERSION.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def show(c: dict, n: int, total: int) -> None:
    print("\n" + "=" * 78)
    print(f"[{n}/{total}]  {c['id']}   type={c['type']}  source={c['source']}")
    print(f"\nQUESTION : {c['question']}")
    if c["type"] == "unanswerable":
        print("\n(Written to be NOT answerable from the Python docs.)")
        return
    print(f"REFERENCE: {c['reference_answer']}")
    for i, g in enumerate(c["gold"], 1):
        label = f"PASSAGE {i}" if len(c["gold"]) > 1 else "PASSAGE"
        print(f"\n--- {label}: {g['doc_id']} > {g['section']}")
        print(gold_text(g)[:1600])


def ask(prompt: str, allowed: str) -> str:
    while (ans := input(prompt).strip().lower()) not in set(allowed):
        pass
    return ans


def review(limit: int | None) -> None:
    todo = pending(
        read_jsonl(CANDIDATES) + read_jsonl(UNANSWERABLE),
        read_jsonl(REVIEWED),
        read_jsonl(REJECTED),
    )
    print(f"{len(todo)} questions to review.")
    done = 0
    for n, c in enumerate(todo, 1):
        if limit and done >= limit:
            break
        show(c, n, len(todo))
        key = ask("\n[a]ccept  [e]dit  [r]eject  [s]kip  [q]uit > ", "aersq")
        if key == "q":
            break
        if key == "s":
            continue
        if key == "r":
            append_jsonl(REJECTED, {"id": c["id"], "question": c["question"]})
        else:
            if key == "e":
                q = input("New question (enter keeps current):\n> ").strip()
                if q:
                    c["question"] = q
                if c["type"] != "unanswerable":
                    a = input("New reference answer (enter keeps current):\n> ").strip()
                    if a:
                        c["reference_answer"] = a
                c["edited"] = True
            append_jsonl(REVIEWED, {**c, "reviewed": True, "reviewer": "human"})
        done += 1
    print(f"Saved {done} decisions.")
    stats()


def stats() -> None:
    cands = read_jsonl(CANDIDATES) + read_jsonl(UNANSWERABLE)
    rev, rej = read_jsonl(REVIEWED), read_jsonl(REJECTED)
    by_type: dict[str, int] = {}
    for r in rev:
        by_type[r["type"]] = by_type.get(r["type"], 0) + 1
    print(
        f"candidates={len(cands)}  accepted={len(rev)} {by_type}  rejected={len(rej)}  "
        f"pending={len(pending(cands, rev, rej))}"
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    if args.stats:
        stats()
    elif args.freeze:
        print(json.dumps(freeze(read_jsonl(REVIEWED)), indent=2))
    else:
        review(args.limit)


if __name__ == "__main__":
    main()
