"""Runtime configuration read from environment variables (and ``.env``)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    qdrant_url: str
    qdrant_path: str
    collection: str
    embed_model: str
    rerank_model: str
    sparse_model: str
    corpus_dir: Path

    @property
    def embed_dim(self) -> int:
        return 384  # bge-small-en-v1.5


def get_settings() -> Settings:
    return Settings(
        qdrant_url=os.environ.get("QDRANT_URL", "http://localhost:6333"),
        qdrant_path=os.environ.get("QDRANT_PATH", ""),
        collection=os.environ.get("QDRANT_COLLECTION", "pydocs_v1"),
        embed_model=os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
        rerank_model=os.environ.get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        sparse_model=os.environ.get("SPARSE_MODEL", "Qdrant/bm25"),
        corpus_dir=Path(
            os.environ.get("CORPUS_DIR", str(ROOT / "data" / "raw" / "python-3.13-docs-text"))
        ),
    )


# Sections of the Python docs that are indexed. "whatsnew" is dated and repeats other pages.
CORPUS_SECTIONS = ("library", "tutorial", "howto", "reference", "faq", "using")
