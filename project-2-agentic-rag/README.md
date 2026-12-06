# Eval-gated agentic RAG with hybrid retrieval

A question-answering service over the official Python 3.13 documentation. Retrieval combines BM25
and dense vectors (RRF fusion) in Qdrant. An agent grades the retrieved context, rewrites weak
queries, answers with citations, or declines. A semantic cache short-circuits repeated questions.

Status: **built and measured end to end**: retrieval, evaluation set, agent, semantic cache, API,
answer-quality metrics and a retrieval regression gate that runs in GitHub Actions. See
`docs/tasks.md`.

```
docs -> chunk by heading -> bge-small (dense) + Qdrant BM25 (sparse) -> Qdrant
query -> cache? -> dense top-50 + BM25 top-50 -> RRF -> top-5
      -> grade (dense similarity >= 0.757?) -> no: rewrite query, retry (max 2), then decline
                                              -> yes: LLM answers from numbered passages with [n] citations
```

## Setup (Windows, PowerShell)
```powershell
uv sync
Copy-Item .env.example .env                  # add GROQ_API_KEY (or another provider's key)
docker compose up -d                         # Qdrant on :6333
Invoke-WebRequest https://docs.python.org/3.13/archives/python-3.13-docs-text.zip -OutFile data\raw\py-docs.zip
Expand-Archive data\raw\py-docs.zip -DestinationPath data\raw
uv run rag-ingest --recreate                 # about 35 minutes on CPU for 9,331 chunks
uv run rag-search "How do I sort json keys?" --mode hybrid
uv run rag-serve                             # API on http://127.0.0.1:8000  (POST /query, GET /health, GET /metrics)
```
No Docker? Set `QDRANT_PATH=data/qdrant_local` in `.env` to use Qdrant's embedded mode.

## Commands
| Goal | Command |
|---|---|
| Tests (no network or keys; loads local models) | `uv run pytest` |
| Retrieval eval, all modes | `uv run python -m evals.retrieval_eval --name my-run` |
| Same on one half of the questions | `... --split dev` or `--split test` |
| Compare reranker settings | `uv run python -m evals.rerank_ablation --split dev` |
| Pick the decline threshold | `uv run python -m evals.decline_calibration` |
| Review or re-review questions | `uv run rag-review`, then `uv run rag-review --freeze` |
| Answer the questions with the agent (Groq) | `uv run python -m evals.generation_eval answer --subset mini --name gen-v1` |
| Score the answers (Ollama judge) | `uv run python -m evals.generation_eval score --name gen-v1` |
| Test the judge on planted false claims | `uv run python -m evals.judge_check --name gen-v1 --version v3` |
| Pick the cache threshold | `uv run python -m evals.cache_eval paraphrases`, then `... evaluate` |
| Benchmark the running API | `uv run rag-serve`, then `uv run python -m evals.api_bench` |
| Retrieval regression gate (CI) | `uv run python -m evals.gate` (`--update-baseline` to accept new numbers) |

## Corpus and chunking
Sections `library`, `tutorial`, `howto`, `reference`, `faq`, `using` (389 files). "What's new" and the
C API are excluded. Chunks split on Sphinx headings, pack whole paragraphs to about 1,200
characters and overlap by whole paragraphs. That gives **9,331 chunks** (median 1,038 characters).
Every chunk is an exact slice of its source file, so evaluation labels can use character offsets
(a test checks this for the whole corpus).

## Evaluation set
185 questions: 136 single-hop, 23 multi-hop, 26 unanswerable, frozen as v1 with a checksum.
**They were reviewed by Claude (an AI model), not by a human.** Details and limits:
`evals/dataset/README.md`. A human review pass is supported (`uv run rag-review`).

## Results: retrieval (159 answerable questions, top-50 candidates per signal)
| Mode | recall@1 | recall@5 | recall@10 | MRR@10 | nDCG@10 | p50 latency |
|---|---|---|---|---|---|---|
| dense (bge-small) | 0.635 | 0.893 | 0.934 | 0.783 | 0.807 | 28 ms |
| BM25 | 0.695 | 0.909 | 0.947 | 0.830 | 0.845 | 14 ms |
| **hybrid (RRF)** | **0.723** | **0.915** | **0.975** | **0.852** | **0.868** | 40 ms |
| hybrid + cross-encoder (all 50) | 0.654 | 0.909 | 0.940 | 0.809 | 0.826 | 6,461 ms |

Hybrid beats either signal alone, which is the expected result. On multi-hop questions every mode
is weaker (hybrid recall@5 0.76, against 0.94 for single-hop), because both passages must be found.

### The cross-encoder did not help
`cross-encoder/ms-marco-MiniLM-L-6-v2` made ranking worse than plain hybrid and was over 100 times slower on CPU.
To check that I was not just using it badly, I tried variants on the **dev** half (77 questions)
and confirmed the best on the **test** half (82), so the choice is not tuned on the questions it is
reported on:

| Setting | split | recall@5 | MRR@10 | nDCG@10 | p50 |
|---|---|---|---|---|---|
| hybrid, no rerank | dev | 0.922 | 0.878 | 0.888 | 64 ms |
| rerank top-50, chunk text only | dev | 0.922 | 0.837 | 0.846 | 7,102 ms |
| rerank top-50, with "title - section" heading | dev | 0.922 | 0.854 | 0.859 | 6,865 ms |
| rerank top-20, with heading | dev | 0.916 | 0.856 | 0.863 | 2,612 ms |
| rerank top-10, with heading | dev | 0.929 | 0.870 | 0.880 | 1,240 ms |
| hybrid, no rerank | test | 0.909 | 0.828 | 0.850 | 144 ms |
| rerank top-10, with heading | test | 0.927 | 0.821 | 0.850 | 1,577 ms |

Showing the cross-encoder the section heading helped, and scoring fewer candidates helped more.
At best it ties hybrid (nDCG 0.850 both on test) at 11 times the latency. **The default service does
not rerank.** Reranking stays available as `--mode hybrid_rerank`. Likely reasons, not tested:
the model was trained on web-search passages, and many chunks are code or tables.

### Deciding when to decline
For each of the 185 questions I recorded the best score from three signals. AUC says how well a
signal separates answerable from unanswerable questions:

| Signal | AUC | answerable kept / unanswerable declined (test half) |
|---|---|---|
| dense cosine similarity (best match) | 0.950 | 0.96 / 0.93 |
| BM25 score | 0.950 | 0.98 / 0.67 |
| cross-encoder score | 0.955 | 0.95 / 0.80 |

Dense similarity is as good as the cross-encoder and costs nothing extra, so the agent declines
when the best dense similarity is below **0.757** (chosen on the dev half, which keeps about 91%
of answerable questions). Only 26 questions are unanswerable (11 in dev, 15 in test), so treat these
rates as rough.

## Live check
With Groq `gpt-oss-120b`: factual questions answered with correct citations; two unanswerable
questions (a pandas question and an invented `string.Template.render_all`) were declined after two
query rewrites. This was 5 questions, not an evaluation. A bug found this way: the model sometimes
cites as `【3†L7-L9】` instead of `[3]` and emits non-breaking spaces and hyphens, so answers are now
normalised (`rag/generate.py`).

## Results: answers (71 questions, Groq `gpt-oss-120b`)
Subset `mini`: 30 single-hop, 15 multi-hop and all 26 unanswerable questions.

| Metric | How it is measured | Value |
|---|---|---|
| Correct decline rate | unanswerable questions declined (rule) | **1.00** (26 of 26) |
| Wrongful decline rate | answerable questions declined (rule) | 0.11 (2 of 30 single-hop, 3 of 15 multi-hop) |
| Context precision | rank-weighted share of retrieved passages that overlap gold spans (rule) | 0.765 |
| Citation rate | answered questions with at least one valid `[n]` citation (rule) | 1.00 |
| Cited passages that are gold | cited passages overlapping a gold span (rule) | 0.789 |
| Answer relevance | judge writes 3 questions the answer answers; mean cosine to the real question | 0.892 |
| Faithfulness | see below: **not reliable with a 7B judge** | v1: 1.000 |
| Latency p50 / p95 | per question, includes 20 s request pacing for Groq's free tier | 20.3 s / 40.4 s |

A bug found by this run: 25% of answers looked uncited because the model sometimes writes
citations as `【1】`. The parser now accepts that form (citation rate went from 0.75 to 1.00 with
no change to the answers).

### Faithfulness: the judge could not be trusted
The first faithfulness score was a perfect 1.000 on all 37 parsed answers, which is too clean to
believe. To test the judge, `evals/judge_check.py` takes 12 answers, adds one invented sentence
(for example "It also accepts a timeout argument, which defaults to 30 seconds.") and judges both
versions. A working judge should score the planted version lower.

| Judge version | How it works | Planted version scored lower | Mean score, original answers |
|---|---|---|---|
| v1 | judge lists claims and says supported or not | 4 of 11 (36%) | 1.00 |
| v2 | judge lists claims and must quote evidence, checked in code | 1 of 7 (14%) | 0.88 |
| v3 | code splits the answer into sentences, judge must quote evidence for each | 5 of 7 (71%) | 0.50 |

Reading the judge's output explained v1 and v2: Qwen 2.5 7B usually **left the planted sentence out
of its claim list**, so it was never checked. v3 removes that by splitting sentences in code, and
it catches most planted claims, but it is too strict. The judge often cannot copy an exact
supporting sentence even when one exists, so correct answers score about 0.5. It also failed to
return parseable JSON for 5 of 12 answers. Faithfulness is therefore reported as **not
measured reliably**. The rule-based checks (declines, citations, gold-span overlap) carry the
answer-quality evidence. A stronger judge (for example a hosted model) is the obvious next step.

## Results: semantic cache
Positives: 110 paraphrases of 55 questions (written by the local model). Negatives: 86 pairs of
*different* questions about the same document, the case where a cache hit returns a wrong answer.

| Threshold | hit rate on paraphrases (test) | wrong hits on near-misses (test) |
|---|---|---|
| 0.90 | 0.98 | 2.4% |
| 0.92 (old guess) | 0.93 | 2.4% |
| **0.95 (chosen)** | **0.76** | **0%** |

Chosen on the dev half as the lowest threshold with at most 1% wrong hits. Below 0.95 the cache
starts serving the answer to a related but different question (for example "default pickle
protocol" vs "default pickle protocol, and what shelve uses").

**On the live API** (15 questions, then a paraphrase of each, then 11 near-miss questions): 11 of
15 paraphrases were served from the cache at **30 ms** instead of about 19.5 s, and **0 of 11**
near-misses hit the cache. Without the cache, a request takes about 19.5 s: retrieval is about
40 ms and the rest is the Groq call plus the 20 s pacing for the free tier.

## Results: regression gate
`evals/gate.py` builds a small fixed corpus in memory (67 documents, 2,173 chunks, the documents
behind 40 questions plus 30 distractors), so it runs in CI in a few minutes with no Docker, no API
key and no LLM. It compares hybrid retrieval and the decline rates with the committed
`evals/baseline.json`, and exits 1 if a metric drops by more than its tolerance.

| Metric | Baseline | Clean rerun | BM25 switched off (`CI_DISABLE_BM25=1`) |
|---|---|---|---|
| hybrid recall@5 | 0.975 | 0.975 | 0.938 (pass, drop 0.037 within 0.05) |
| hybrid MRR@10 | 0.872 | 0.872 | 0.808 (**fail**, drop 0.064) |
| hybrid nDCG@10 | 0.889 | 0.889 | 0.835 (**fail**, drop 0.054) |
| result | | pass, exit 0 | **gate failed, exit 1** |

A clean rerun reproduces the baseline exactly, and the deliberately broken change fails the gate.
The workflow is `.github/workflows/rag-ci.yml` at the repository root (lint, tests, gate, report
artifact). On GitHub:
- `main`: [all steps pass](https://github.com/sagar8788/MCP-Tool/actions/runs/47611630835), gate step 319 s.
- [PR #1](https://github.com/sagar8788/MCP-Tool/pull/1) (closed, not merged) skips the BM25 query.
  Lint and all 84 unit tests pass, and [the gate fails](https://github.com/sagar8788/MCP-Tool/actions/runs/47613177283).
  Unit tests do not notice that retrieval got worse; the gate does.

## Limitations
- The question set was reviewed by Claude, not by a human (see `evals/dataset/README.md`).
- Faithfulness has no trustworthy number with the local 7B judge (see above).
- Only 26 unanswerable questions, so the decline threshold and decline rates are rough.
- The gate covers retrieval and declining, not answer quality: answer metrics need an LLM and
  take hours on CPU, which does not fit a CI job.
- Not yet run on GitHub Actions.