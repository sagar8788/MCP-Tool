"""``uv run rag-search "question" --mode hybrid_rerank``"""

from __future__ import annotations

import argparse
import sys

from .hybrid import Retriever
from .types import MODES


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--mode", choices=MODES, default="hybrid_rerank")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()

    res = Retriever().search(args.query, mode=args.mode, top_k=args.k)
    timings = ", ".join(f"{k}={v:.0f}" for k, v in res.timings_ms.items())
    print(f"mode={res.mode}  {timings}\n")
    for i, h in enumerate(res.hits, 1):
        snippet = " ".join(h.text.split())[:150]
        print(f"{i}. [{h.score:.3f}] {h.doc_id} > {h.section or '(intro)'}\n   {snippet}\n")


if __name__ == "__main__":
    main()
