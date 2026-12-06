# Project 2: Implementation Plan and Status

## M0: Setup and corpus
- [x] Corpus: Python 3.13 docs (plain text), sections library, tutorial, howto, reference, faq, using. Recorded in `README.md`
- [x] Repo skeleton, `pyproject.toml`, `docker-compose.yml` (Qdrant), `.env.example`
- [x] `get_llm()` copied from Project 1 (`src/rag/llm.py`)
- [x] Dense-only baseline numbers (in the README retrieval table)

## M1: Ingestion and hybrid retrieval
- [x] Chunker: heading-aware, whole-paragraph packing, exact source offsets (tested on the whole corpus)
- [x] Qdrant collection with dense and sparse (BM25, IDF) vectors, idempotent indexer
- [x] 9,331 chunks indexed (about 35 minutes on CPU)
- [x] Dense, BM25, RRF hybrid and cross-encoder rerank behind `Retriever.search(mode=...)`
- [x] Unit tests (chunking, RRF) and end-to-end tests on an in-memory Qdrant
- [x] Latency measured in the retrieval eval (hybrid p50 40 ms; cross-encoder over 6 s)

## M2: Evaluation dataset and retrieval eval
- [x] Retrieval metrics: recall@k, MRR, nDCG@k with span-based relevance (tested)
- [x] 26 hand-written unanswerable questions (out of scope, nonexistent API, off-topic), checked against the corpus
- [x] `gen_questions.py` (local Qwen 2.5 7B) for single-hop and multi-hop candidates
- [x] Candidate generation finished (166 candidates: Qwen 2.5 7B and Groq gpt-oss-120b)
- [x] Reviewed (by Claude, not a human) and frozen: 185 questions as `questions.jsonl` v1. Human re-review is still open
- [x] `retrieval_eval.py` written
- [x] Ablation across the four modes, plus dev/test rerank ablation, results table in README

## M3: Generation, agent and generation metrics
- [x] Generator with numbered citations and an exact decline sentence
- [x] LangGraph loop: retrieve, grade (cross-encoder score), rewrite, retrieve, generate or decline
- [x] Agent tests with stubs (answer, rewrite then answer, decline without calling the LLM)
- [x] Calibrated the decline signal and threshold (dense similarity 0.757, chosen on dev)
- [x] Context precision, citation checks and decline rates (rules); answer relevance and faithfulness (Ollama judge). 71-question run with Groq
- [x] Judge tested on planted false claims (v1/v2/v3). Result: the 7B judge is not reliable for faithfulness; reported as such
- [x] Judge results stored per question in `judgements.jsonl` (resumable), LLM responses cached on disk

## M4: Semantic cache
- [x] In-process cache with similarity threshold, TTL, config-hash separation, eviction (tested)
- [x] 110 paraphrases and 86 near-miss pairs; threshold 0.95 chosen on dev (0% wrong hits, 76% hit rate on test)
- [ ] Redis backend: not planned (in-process is enough for one service instance)

## M5: API service
- [x] FastAPI `/query`, `/health`, `/metrics`, validation, 502 on backend failure (tested with stubs)
- [x] Live API benchmark: cache hits 30 ms vs about 19.5 s, 0 of 11 near-misses served from cache
- [ ] Langfuse tracing (optional)

## M6: Regression gate and CI
- [x] `gate.py` and `baseline.json` (retrieval and decline rates on a fixed in-memory corpus; no judge needed)
- [x] `.github/workflows/rag-ci.yml`: lint, tests, retrieval gate. No faithfulness gate (the judge is not reliable and too slow for CI)
- [x] Pushed to GitHub: CI passes on main; PR #1 (BM25 skipped) passes lint and tests but fails the gate
- [ ] `nightly-eval.yml` with the full run (not done: needs a stronger judge first)
- [x] Failing gate demonstrated locally and on GitHub (PR #1): BM25 disabled, MRR and nDCG drops exceed tolerance, exit 1

## M7: Polish
- [x] README results, latency and cache numbers, gate results, limitations (screenshot after the first GitHub run)

## Definition of done
All acceptance criteria in `requirements.md` section 7 are met, CI is green on `main`, and the README reproduces the results from a fresh clone.
