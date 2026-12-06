# Project 2: Eval-Gated Agentic RAG with Hybrid Retrieval — Requirements

## 1. Goal
Turn a basic RAG app into a production-style service. It has hybrid retrieval (BM25 plus dense vectors), cross-encoder reranking, semantic caching, and an agentic loop that can rewrite queries and retry retrieval. A GitHub Actions regression gate fails the build when retrieval or faithfulness scores drop.

## 2. Users and use cases
- Primary user: the author, as a portfolio piece.
- API consumers: `POST /query` with a question, returning an answer with citations and timing.
- Reviewer: sees a green or red CI check backed by metrics.

## 3. Scope
### In scope
- Ingestion pipeline: load, clean, chunk, embed (`bge-small-en-v1.5`), and index into Qdrant (dense and sparse).
- Hybrid retrieval with fusion (RRF), then cross-encoder rerank (`ms-marco-MiniLM-L-6-v2`).
- Semantic cache (Redis or local embedding-similarity cache).
- Agentic layer (LangGraph): grade retrieved context, rewrite the query and retry once or twice, or answer "not found".
- FastAPI service with health, query and metrics endpoints.
- Eval suite: 150 or more fixed questions, retrieval metrics, generation metrics (RAGAS-style), ablation table.
- CI regression gate in GitHub Actions.

### Out of scope
- Multi-tenant auth, a UI, streaming (optional later), OpenSearch.

## 4. Functional requirements
| ID | Requirement |
|----|-------------|
| FR-1 | `ingest` CLI builds the Qdrant collection (dense vector and sparse vector per chunk) from a document folder. It is idempotent via content hashes. |
| FR-2 | Retrieval modes: `dense`, `bm25`, `hybrid` (RRF), and `hybrid+rerank`, selectable per request and in eval. |
| FR-3 | Reranker reorders the top-N (default 50) candidates and returns the top-k (default 5). |
| FR-4 | Semantic cache returns a stored answer when query similarity is at or above a configurable threshold. It has a TTL and is invalidated on re-ingest. |
| FR-5 | Agentic loop: retrieve, grade relevance, optionally rewrite the query and retry (max 2), then generate with citations. It declines when evidence is insufficient. |
| FR-6 | `get_llm()` abstraction reused from Project 1 (Groq, Gemini, Ollama). |
| FR-7 | `POST /query` returns `{answer, citations[], retrieval_mode, cache_hit, latency_ms, trace_id}`. |
| FR-8 | `GET /health` and `GET /metrics` (request count, cache hit rate, p50/p95 latency). |
| FR-9 | Eval dataset: 150 or more questions, each with reference answer and gold chunk/document IDs. It covers single-hop, multi-hop, and unanswerable questions. It is versioned and frozen. |
| FR-10 | Retrieval metrics: recall@k, MRR, nDCG@k, for each mode. |
| FR-11 | Generation metrics: faithfulness, context precision, answer relevance, using RAGAS with the Ollama judge. |
| FR-12 | Ablation report: dense vs bm25 vs hybrid vs hybrid+rerank, with and without cache. It includes latency. |
| FR-13 | The gate compares current metrics to a committed `baseline.json` and fails when a metric drops by more than its tolerance. |
| FR-14 | Tracing via Langfuse (optional, same setup as Project 1). |

## 5. Regression gate policy
| Check | When | Method |
|---|---|---|
| Retrieval metrics (recall@k, MRR, nDCG) | Every PR | Deterministic, CPU only, using a Qdrant service container or local mode. Fails if any metric falls more than 2 points below baseline. |
| Faithfulness / answer relevance / context precision | Every PR, on a fixed subset (about 30 questions), plus the full set nightly | Judge via Groq/Gemini from GitHub Secrets, or via cached answers and cached judge verdicts. Fails if faithfulness falls more than 3 points below baseline. |
| Unit and API tests | Every PR | pytest |

GitHub runners cannot run a 7B Ollama judge in a reasonable time, so CI judge calls use a free-tier API (secrets) or a cached-verdict mode. Locally, the Ollama judge is the default. Judge model differences affect absolute scores, so the baseline is recorded per judge model.

## 6. Non-functional requirements
| ID | Requirement |
|----|-------------|
| NFR-1 | Cost: $0 (free tiers, local models, public repo for Actions). |
| NFR-2 | Latency targets on CPU: retrieval-only p95 under 300 ms, with rerank of 50 candidates under 1 s. Cache hits under 100 ms. (Measure, then adjust.) |
| NFR-3 | Determinism: fixed eval set, pinned model versions, fixed seeds, and a recorded config in every report. |
| NFR-4 | Reproducible setup: `docker compose up` for Qdrant (and Redis), `make ingest`, `make serve`, `make eval`. |
| NFR-5 | Security: secrets only in env and GitHub Secrets. Input validation with Pydantic, and a request size limit. |

## 7. Acceptance criteria
1. `make ingest && make serve` brings up a working `/query`.
2. `make eval` produces a report with all retrieval and generation metrics for all four modes on 150 or more questions.
3. The ablation shows hybrid+rerank compared with the dense baseline (the honest result is reported, even if the gain is small).
4. A deliberately degraded change (for example a bad chunk size) makes the CI gate fail, shown in a PR or screenshot.
5. The cache hit rate and latency effect are measured on a repeated or paraphrased query set.

## 8. Risks
- Dataset quality drives everything. Mitigation: LLM-generated questions followed by manual review of at least a sample, and every question tied to gold chunks.
- Judge noise causes flaky gates. Mitigation: tolerances, fixed subsets, cached verdicts, temperature 0.
- Free-tier rate limits in CI. Mitigation: small subset per PR, full run nightly.
- A cache threshold that is too loose returns wrong answers. Mitigation: tune on a paraphrase and near-miss set, and report cache precision.

## 9. Open questions
1. **Corpus**: what is your existing RAG project's document set? If none is suitable, candidates are a public documentation set (for example the Python docs, the Kubernetes docs, or arXiv abstracts on a topic). A corpus of 500 to 5,000 chunks is the sweet spot.
2. Should the repo reuse your existing RAG code, or start fresh and port the pieces?
3. Redis in Docker or a local in-process cache? (The local one is simpler for CI.)
4. Is Docker available locally? Qdrant local mode works without it.
5. Which judge should CI use: Groq, Gemini, or cached verdicts only?
