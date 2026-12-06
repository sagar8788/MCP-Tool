# Project 2: Eval-Gated Agentic RAG with Hybrid Retrieval

## Summary
A question-answering service over the Python 3.13 documentation. It combines BM25 and dense retrieval in Qdrant, uses an agent that rewrites weak queries or declines unanswerable ones, answers with citations, and caches semantically similar questions. A GitHub Actions regression gate fails the build when retrieval quality drops.

## Tech stack
Python 3.13, FastAPI, Qdrant (Docker), LangGraph, LangChain, sentence-transformers, fastembed, Groq (`gpt-oss-120b`), Ollama (Qwen 2.5 7B), GitHub Actions, pytest, ruff, uv.

## What I built
- **Ingestion:** a heading-aware chunker over the Python docs (389 files, 9,331 chunks). Every chunk is an exact slice of its source file, so evaluation labels use character offsets and survive a change of chunking. A test checks this for the whole corpus.
- **Hybrid retrieval:** dense (`bge-small-en-v1.5`) and BM25 (Qdrant sparse vectors with IDF) fused with Reciprocal Rank Fusion. Optional cross-encoder reranking.
- **Agentic loop (LangGraph):** retrieve, grade the context by dense similarity, rewrite the query and retry (up to 2 times), then answer with numbered citations or decline without calling the answer LLM.
- **Semantic cache:** in-process, keyed by query embedding similarity, with a TTL and a config hash so a changed model or mode never serves a stale answer.
- **API (FastAPI):** `POST /query`, `GET /health`, `GET /metrics`, input validation, and a clean 502 when a backend fails.
- **Evaluation set:** 185 frozen questions with a checksum: 136 single-hop, 23 multi-hop, 26 unanswerable. Gold labels are character spans in the source documents.
- **Retrieval metrics:** recall@k, MRR and nDCG@k with span-overlap relevance. nDCG credits each gold span once, so overlapping chunks of one passage cannot inflate it.
- **Answer metrics (RAGAS-style, implemented in code):** context precision, citation checks and decline rates by rule; answer relevance and faithfulness with an LLM judge.
- **Regression gate:** builds a fixed 2,173-chunk corpus in memory, so it needs no Docker, API key or LLM. It compares retrieval and decline rates with a committed baseline and exits 1 on a regression. It runs on every push and pull request.
- **Tests:** 84 pytest tests, with stubbed LLMs and an in-memory Qdrant.

## Models used and how
| Model | Provider | Role | How it was used |
|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | local (CPU) | Dense embeddings | Chunks and queries. Also the decline signal and the cache key |
| `Qdrant/bm25` | fastembed, local | Sparse vectors | BM25 side of hybrid retrieval |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | local (CPU) | Reranker | Evaluated and rejected as the default (see results) |
| `openai/gpt-oss-120b` | Groq free tier | Answer LLM | Answers, query rewrites, and 20 candidate questions |
| `qwen2.5:7b` | Ollama, local | Generator and judge | 126 candidate questions, 110 paraphrases for the cache test, and the faithfulness and relevance judge |
| Claude | Anthropic | Reviewer and author | Reviewed all candidates, wrote 13 multi-hop and 26 unanswerable questions. Also wrote the code |

## Results
- **Retrieval (159 answerable questions):**

  | Mode | recall@10 | MRR@10 | nDCG@10 | p50 latency |
  |---|---|---|---|---|
  | dense | 0.934 | 0.783 | 0.807 | 28 ms |
  | BM25 | 0.947 | 0.830 | 0.845 | 14 ms |
  | **hybrid (RRF)** | **0.975** | **0.852** | **0.868** | 40 ms |
  | hybrid + cross-encoder | 0.940 | 0.809 | 0.826 | 6,461 ms |

- **Reranker rejected on evidence:** I tuned it on a dev half and confirmed on a test half. At best it tied hybrid (nDCG 0.850 vs 0.850 on test) at 11 times the latency, so the service does not rerank.
- **Declining unanswerable questions:** dense similarity separated answerable from unanswerable questions as well as the cross-encoder (AUC 0.950 vs 0.955) at no extra cost. With the threshold chosen on dev, it kept 96% of answerable and declined 93% of unanswerable test questions.
- **Answers (71 questions, Groq `gpt-oss-120b`):** 26 of 26 unanswerable questions declined, 5 of 45 answerable wrongly declined, context precision 0.765, citation rate 1.00, 79% of cited passages match the gold spans, answer relevance 0.892.
- **Semantic cache:** threshold tuned on 110 paraphrases against 86 near-miss pairs (different questions about the same document). The initial guess of 0.92 served wrong answers 2.4% of the time; 0.95 served none on the test half. On the live API, 11 of 15 paraphrases came from the cache in 30 ms instead of about 19.5 s, and 0 of 11 near-misses hit the cache.
- **Regression gate on GitHub:** passes on `main`. A pull request that silently skipped the BM25 query passed lint and all 84 unit tests, but the gate failed it (locally the same change dropped MRR from 0.872 to 0.808 and nDCG from 0.889 to 0.835).
- **Bugs found by reading outputs:**
  - The model sometimes cited as `【1】` instead of `[1]`, so 25% of answers looked uncited. Fixing the parser moved the citation rate from 0.75 to 1.00 with no change to the answers.
  - The faithfulness judge gave a perfect 1.000, which was too clean to trust. A planted-false-claim test showed the 7B judge usually skipped the planted sentence. I tried three judge designs; the best caught 5 of 7 planted claims but scored correct answers too low, so faithfulness is reported as not reliably measured.

## Resume bullets
- Built an agentic RAG service over the Python docs (9,331 chunks) with hybrid BM25 and dense retrieval in Qdrant, a LangGraph rewrite-or-decline loop, citations, a semantic cache and a FastAPI API.
- Designed a 185-question evaluation set with character-span gold labels. Hybrid retrieval reached recall@10 0.975 and nDCG@10 0.868, beating dense (0.807) and BM25 (0.845).
- Rejected a cross-encoder reranker on evidence: tuned on a dev split and confirmed on a test split, it tied hybrid at 11 times the latency.
- Calibrated the decline threshold on held-out questions: 26 of 26 unanswerable questions declined in the end-to-end run, using dense similarity instead of a costlier reranker score.
- Tuned the semantic cache threshold against near-miss questions, cutting wrong cache answers from 2.4% to 0%. Cached answers were served in 30 ms instead of about 19.5 s.
- Built a GitHub Actions regression gate that runs with no API keys or Docker. It caught a retrieval regression that lint and all 84 unit tests missed.
- Tested my own LLM judge with planted false claims, found it missed most of them, and reported faithfulness as unreliable instead of publishing a misleading 1.000.

## Wording to keep honest
- The question set was reviewed by Claude, an AI model, not by a human. Claude also wrote the 13 multi-hop and 26 unanswerable questions. Do not write "hand-labeled" or "human-reviewed". To claim that, re-review with `uv run rag-review`.
- Faithfulness has no trustworthy number. Do not quote the 1.000.
- Answer metrics come from 71 of the 185 questions and one model run.
- Only 26 unanswerable questions, so decline rates are rough.
- "RAGAS-style" means the metrics follow RAGAS definitions but are implemented in this repo. The RAGAS library was not used.
- Langfuse tracing and Redis were in the plan but not used in this project.
- The ~19.5 s uncached latency is mostly Groq free-tier pacing; retrieval itself is about 40 ms.

## Links
- Repository: https://github.com/sagar8788/MCP-Tool
- Passing CI on `main`: https://github.com/sagar8788/MCP-Tool/actions/runs/47613961781
- Gate catching a regression (PR #1): https://github.com/sagar8788/MCP-Tool/pull/1
