"""Qdrant client factory and collection schema (dense + sparse named vectors)."""

from __future__ import annotations

from qdrant_client import QdrantClient, models

from .config import get_settings

DENSE = "dense"
SPARSE = "bm25"


def get_client() -> QdrantClient:
    s = get_settings()
    if s.qdrant_path:
        return QdrantClient(path=s.qdrant_path)
    return QdrantClient(url=s.qdrant_url, timeout=60)


def ensure_collection(client: QdrantClient, name: str, recreate: bool = False) -> None:
    exists = client.collection_exists(name)
    if exists and recreate:
        client.delete_collection(name)
        exists = False
    if exists:
        return
    client.create_collection(
        collection_name=name,
        vectors_config={
            DENSE: models.VectorParams(
                size=get_settings().embed_dim, distance=models.Distance.COSINE
            )
        },
        # IDF is applied by Qdrant at query time, which is what makes the sparse side BM25-like.
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    client.create_payload_index(name, "doc_id", models.PayloadSchemaType.KEYWORD)
