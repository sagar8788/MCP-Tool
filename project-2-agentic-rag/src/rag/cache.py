"""In-process semantic cache keyed by query embedding similarity.

An entry is reused when a new query's embedding has cosine similarity at or above
``threshold`` with a stored query AND was stored under the same ``config_hash`` (retrieval mode,
LLM, index version). Changing any of those therefore never serves a stale answer. Embeddings
must be L2-normalised so that the dot product is the cosine similarity.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class CacheEntry:
    query: str
    value: Any
    config_hash: str
    created_at: float


@dataclass
class CacheLookup:
    hit: bool
    value: Any = None
    similarity: float = 0.0
    matched_query: str | None = None


class SemanticCache:
    def __init__(
        self,
        threshold: float = 0.95,
        ttl_s: float | None = 3600,
        max_entries: int = 5000,
        dim: int = 384,
    ):
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold, self.ttl_s, self.max_entries = threshold, ttl_s, max_entries
        self._vecs = np.zeros((0, dim), dtype=np.float32)
        self._entries: list[CacheEntry] = []
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._entries)

    def _expired(self, e: CacheEntry, now: float) -> bool:
        return self.ttl_s is not None and now - e.created_at > self.ttl_s

    def lookup(
        self, query_vec: np.ndarray, config_hash: str, now: float | None = None
    ) -> CacheLookup:
        now = time.time() if now is None else now
        with self._lock:
            if not self._entries:
                self.misses += 1
                return CacheLookup(False)
            sims = self._vecs @ query_vec.astype(np.float32)
            order = np.argsort(-sims)
            for i in order[
                :10
            ]:  # best few: the best match may belong to another config or be stale
                e = self._entries[int(i)]
                if sims[i] < self.threshold:
                    break
                if e.config_hash == config_hash and not self._expired(e, now):
                    self.hits += 1
                    return CacheLookup(True, e.value, float(sims[i]), e.query)
            self.misses += 1
            best = float(sims[order[0]])
            return CacheLookup(
                False, similarity=best, matched_query=self._entries[int(order[0])].query
            )

    def store(
        self,
        query: str,
        query_vec: np.ndarray,
        value: Any,
        config_hash: str,
        now: float | None = None,
    ) -> None:
        now = time.time() if now is None else now
        with self._lock:
            if len(self._entries) >= self.max_entries:  # evict oldest
                self._vecs, self._entries = self._vecs[1:], self._entries[1:]
            self._vecs = np.vstack([self._vecs, query_vec.astype(np.float32)[None, :]])
            self._entries.append(CacheEntry(query, value, config_hash, now))

    def invalidate(self) -> None:
        """Drop everything, for example after the index is rebuilt."""
        with self._lock:
            self._vecs = np.zeros((0, self._vecs.shape[1]), dtype=np.float32)
            self._entries.clear()

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
