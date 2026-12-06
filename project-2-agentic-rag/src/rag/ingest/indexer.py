"""Embed chunks and upsert them into Qdrant. Re-running is safe: ids are deterministic."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from qdrant_client import QdrantClient, models

from .. import models as m
from ..store import DENSE, SPARSE, ensure_collection
from .chunking import Chunk


def _payload(c: Chunk) -> dict:
    return {
        "doc_id": c.doc_id,
        "title": c.title,
        "section": c.section,
        "text": c.text,
        "chunk_index": c.chunk_index,
        "char_start": c.char_start,
        "char_end": c.char_end,
        "content_hash": c.content_hash,
    }


def index_chunks(
    client: QdrantClient,
    collection: str,
    chunks: Iterable[Chunk],
    batch_size: int = 64,
    recreate: bool = False,
    progress: Callable[[int], None] | None = None,
) -> int:
    ensure_collection(client, collection, recreate=recreate)
    batch: list[Chunk] = []
    total = 0

    def flush() -> None:
        nonlocal total
        if not batch:
            return
        texts = [c.embed_text for c in batch]
        dense = m.embed_passages(texts)
        sparse = m.sparse_passages(texts)
        points = [
            models.PointStruct(
                id=c.chunk_id,
                vector={
                    DENSE: dense[i].tolist(),
                    SPARSE: models.SparseVector(
                        indices=sparse[i].indices.tolist(), values=sparse[i].values.tolist()
                    ),
                },
                payload=_payload(c),
            )
            for i, c in enumerate(batch)
        ]
        client.upsert(collection_name=collection, points=points, wait=True)
        total += len(batch)
        batch.clear()
        if progress:
            progress(total)

    for chunk in chunks:
        batch.append(chunk)
        if len(batch) >= batch_size:
            flush()
    flush()
    return total
