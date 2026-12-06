"""Lazy, cached loaders for the local embedding, sparse and reranker models."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import ROOT, get_settings

# Keep downloaded models inside the project unless the user chose a location.
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# bge models need this prefix on queries (not on passages) for retrieval.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def dense_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(get_settings().embed_model, device="cpu")


@lru_cache(maxsize=1)
def sparse_model():
    from fastembed import SparseTextEmbedding

    cache = Path(os.environ["HF_HOME"]) / "fastembed"
    return SparseTextEmbedding(model_name=get_settings().sparse_model, cache_dir=str(cache))


@lru_cache(maxsize=1)
def reranker_model():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(get_settings().rerank_model, device="cpu", max_length=512)


def embed_passages(texts: list[str], batch_size: int = 32) -> np.ndarray:
    return dense_model().encode(
        texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
    )


def embed_query(query: str) -> np.ndarray:
    return dense_model().encode(BGE_QUERY_PREFIX + query, normalize_embeddings=True)


def sparse_passages(texts: list[str]):
    """Return a list of fastembed SparseEmbedding (indices, values) for documents."""
    return list(sparse_model().embed(texts))


def sparse_query(query: str):
    return next(iter(sparse_model().query_embed(query)))
