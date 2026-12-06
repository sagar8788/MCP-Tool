"""End-to-end retrieval on a tiny in-memory Qdrant collection (uses the real local models)."""

import pytest
from qdrant_client import QdrantClient

from rag.ingest.chunking import Document, chunk_document
from rag.ingest.indexer import index_chunks
from rag.retrieval.hybrid import Retriever
from rag.retrieval.types import MODES

DOCS = {
    "library/jsonmini": (
        "json mini\n=========\n\nJSON encoder\n------------\n\n"
        "The json.dumps function serializes a dictionary to a string. Pass sort_keys=True to "
        "order the keys alphabetically, and indent to pretty print the output with spaces.\n"
    ),
    "library/heapqmini": (
        "heapq mini\n==========\n\nPriority queues\n---------------\n\n"
        "The heapq module provides a heap queue algorithm. Use heappush and heappop to keep a "
        "list ordered so the smallest element is always at index zero of the heap.\n"
    ),
    "library/zipfilemini": (
        "zipfile mini\n============\n\nReading archives\n----------------\n\n"
        "The zipfile module reads and writes ZIP archives. ZipFile.extractall unpacks every "
        "member of the archive into a directory that you name.\n"
    ),
    "library/randommini": (
        "random mini\n===========\n\nRandom numbers\n--------------\n\n"
        "The random module generates pseudo random numbers. random.choice picks one element "
        "from a non empty sequence and random.shuffle reorders a list in place.\n"
    ),
}


@pytest.fixture(scope="module")
def retriever():
    client = QdrantClient(":memory:")
    chunks = []
    for doc_id, text in DOCS.items():
        chunks += chunk_document(Document(doc_id=doc_id, title=doc_id, text=text, path="x"))
    index_chunks(client, "t", chunks, recreate=True)
    return Retriever(client=client, collection="t")


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_finds_the_right_document_first(retriever, mode):
    res = retriever.search(
        "How do I sort the keys when serializing a dict to JSON?", mode=mode, top_k=2
    )
    assert res.hits[0].doc_id == "library/jsonmini"
    assert res.mode == mode and res.timings_ms["total_ms"] > 0


def test_bm25_finds_exact_rare_term_that_wording_alone_would_not(retriever):
    res = retriever.search("heappop", mode="bm25", top_k=1)
    assert res.hits[0].doc_id == "library/heapqmini"


def test_hybrid_rerank_reports_stage_timings(retriever):
    res = retriever.search("unpack a ZIP archive", mode="hybrid_rerank", top_k=1)
    assert res.hits[0].doc_id == "library/zipfilemini"
    assert {"dense_ms", "bm25_ms", "rerank_ms", "total_ms"} <= set(res.timings_ms)


def test_unknown_mode_is_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.search("x", mode="magic")


def test_reindexing_is_idempotent(retriever):
    before = retriever.client.count("t").count
    chunks = []
    for doc_id, text in DOCS.items():
        chunks += chunk_document(Document(doc_id=doc_id, title=doc_id, text=text, path="x"))
    index_chunks(retriever.client, "t", chunks)
    assert retriever.client.count("t").count == before
