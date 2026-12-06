# Project 2: Design

## 1. Architecture
```
 client --> FastAPI /query
              |
              v
        Semantic cache --hit--> cached answer
              | miss
              v
        LangGraph agent
          retrieve --> grade --(poor)--> rewrite query --> retrieve (max 2 retries)
              |            |(good)
              |            v
              |        generate (with citations) --> answer
              v
   Hybrid retriever
     dense  (bge-small) ----\
                             >-- RRF fusion --> top-50 --> cross-encoder rerank --> top-5
     sparse (BM25 / Qdrant) -/
              |
            Qdrant (named vectors: dense + sparse)

 Offline: ingest CLI -> chunk -> embed -> upsert
 Offline: eval harness -> metrics -> report.json -> compare to baseline.json -> CI gate
```

## 2. Repository layout
```
project-2-agentic-rag/
  pyproject.toml  Makefile  docker-compose.yml  .env.example
  src/rag/
    config.py  llm.py                 # llm.py: get_llm() shared with Project 1
    ingest/{loaders,chunking,indexer}.py
    retrieval/{dense,sparse,fusion,rerank,hybrid}.py
    cache/semantic_cache.py
    agent/{graph,grader,rewriter,generator}.py
    api/{main,schemas}.py
    tracing.py
  evals/
    dataset/{corpus_manifest.json,questions.jsonl,README.md}
    gen_questions.py                  # LLM-assisted generation, then manual review
    retrieval_eval.py                 # recall@k, MRR, nDCG
    generation_eval.py                # RAGAS with Ollama / API judge
    ablation.py
    gate.py                           # compares report vs baseline.json
    baseline.json
  tests/
  .github/workflows/{ci.yml,nightly-eval.yml}
  docs/
```

## 3. Components
### 3.1 Ingestion
- Loaders per file type, then recursive character chunking (start with about 400 tokens, 15% overlap, tuned in ablation).
- Chunk ID is a hash of (doc ID, offset, text). Metadata includes the source, section title and position.
- Qdrant collection with a named dense vector (384-dim, cosine) and a sparse vector (BM25-style, computed with `fastembed` BM25 or `rank_bm25` for a local comparison). Idempotent upserts.

### 3.2 Retrieval
- Dense search and sparse search each return the top-50. They are fused with Reciprocal Rank Fusion (k=60) and cut to the top-N.
- Qdrant's query API can do the fusion server-side, and a client-side RRF implementation is kept for testability and for the eval baselines.
- Cross-encoder reranker scores (query, chunk) pairs on CPU, in batches. The top-k go to the generator.

### 3.3 Semantic cache
- Key: the normalized query embedding. Lookup by cosine similarity at or above a threshold (start at 0.92, tuned on a paraphrase/near-miss set).
- Stored value: answer, citations, config hash (mode, model, index version). An entry is invalid if the config hash changes.
- Backends: an in-process store (default and CI) and Redis (optional).

### 3.4 Agentic layer
- `grade`: an LLM or the reranker score decides if the context is sufficient. A cheap path uses a reranker score threshold, which avoids an LLM call.
- `rewrite`: an LLM rewrites the query (decomposition for multi-hop). Maximum 2 retries.
- `generate`: a prompt that requires citations of chunk IDs and an "I don't know" answer when evidence is missing.
- Everything is traced with Langfuse (optional).

### 3.5 API
Pydantic schemas, request validation, `/query`, `/health`, `/metrics`. Per-stage timings are returned in a debug field.

## 4. Evaluation design
### 4.1 Dataset (150+ questions, frozen)
- Mix: about 60% single-hop, about 25% multi-hop, about 15% unanswerable.
- Generated with an LLM from sampled chunks, then reviewed by hand (at least a 30% sample, and all multi-hop and unanswerable). Each has `question, reference_answer, gold_chunk_ids, type`.
- Gold labels refer to document and section IDs rather than raw chunk hashes, so that a chunking change does not invalidate them. Matching is by overlap with the gold span.
- Frozen with a version tag. Changes need a new version and a new baseline.

### 4.2 Metrics
- Retrieval: recall@{1,5,10}, MRR, nDCG@10, for each mode.
- Generation (RAGAS-style): faithfulness, context precision, answer relevance (embedding-based), and optionally answer correctness against the reference.
- System: latency by stage, cache hit rate, and cache precision.

### 4.3 Ablations
`dense` vs `bm25` vs `hybrid` vs `hybrid+rerank`, plus chunk size and top-N variations. A results table goes in the README.

### 4.4 Gate
`gate.py` loads the current report and `baseline.json` and checks per-metric tolerances (in config). It exits with code 1 and prints a diff table on failure. It uploads the report as a CI artifact, and posts a PR comment with the table.
Updating the baseline requires an explicit commit (`make update-baseline`), so that regressions cannot slip in unseen.

## 5. CI design
- `ci.yml` (PR): lint, unit tests, ingest a small fixture or the full corpus into the Qdrant service container, retrieval gate, and the faithfulness gate on the fixed subset.
- `nightly-eval.yml` (schedule): full 150+ question evaluation and a trend artifact.
- Model caching (`actions/cache`) for the HF models keeps runs fast. Embeddings of the corpus can be cached by corpus hash.

## 6. Key decisions and trade-offs
| Decision | Choice | Why |
|---|---|---|
| Vector DB | Qdrant | Native sparse and dense vectors, and light to run. OpenSearch is heavier. |
| Fusion | RRF | Needs no score normalisation, and has few parameters. |
| Cache default | In-process | No external service in CI. Redis is optional. |
| Gold labels | Doc/section based | Robust when chunking changes. |
| CI judge | API free tier or cached verdicts | Ollama 7B is too slow on runners. |
| Baselines | Per judge model | Different judges produce different absolute scores. |
