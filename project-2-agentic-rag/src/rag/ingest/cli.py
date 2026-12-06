"""``uv run rag-ingest [--recreate] [--limit N]``: chunk the corpus and build the index."""

from __future__ import annotations

import argparse
import statistics
import sys
import time

from ..config import CORPUS_SECTIONS, get_settings
from ..store import get_client
from .chunking import chunk_document, load_documents
from .indexer import index_chunks


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    ap.add_argument("--limit", type=int, default=None, help="only index the first N documents")
    ap.add_argument("--stats-only", action="store_true", help="chunk but do not embed or index")
    ap.add_argument("--target-chars", type=int, default=1200)
    args = ap.parse_args()

    s = get_settings()
    if not s.corpus_dir.exists():
        raise SystemExit(f"Corpus not found at {s.corpus_dir}. See README for the download step.")

    docs = list(load_documents(s.corpus_dir, CORPUS_SECTIONS))
    if args.limit:
        docs = docs[: args.limit]
    chunks = [c for d in docs for c in chunk_document(d, target_chars=args.target_chars)]
    sizes = [len(c.text) for c in chunks]
    print(
        f"{len(docs)} documents -> {len(chunks)} chunks "
        f"(chars: median {statistics.median(sizes):.0f}, max {max(sizes)}, min {min(sizes)})"
    )
    if args.stats_only:
        return

    t0 = time.perf_counter()
    client = get_client()
    n = index_chunks(
        client,
        s.collection,
        chunks,
        recreate=args.recreate,
        progress=lambda done: print(f"  indexed {done}/{len(chunks)}", end="\r"),
    )
    print(f"\nIndexed {n} chunks into '{s.collection}' in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
