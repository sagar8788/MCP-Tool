# Agent & RAG Portfolio: Two Projects, Built One at a Time

| # | Project | Folder | Status |
|---|---------|--------|--------|
| 1 | MCP tool-orchestration agent with a calibrated eval suite | `project-1-mcp-agent/` | Built. Waiting for a Gemini API key, a real eval run and your 100 labels |
| 2 | Eval-gated agentic RAG with hybrid retrieval | `project-2-agentic-rag/` | Docs drafted |

Build order: Project 1 first, then Project 2. Project 2 reuses the evaluation habits, the `get_llm()` abstraction, the Ollama judge setup and the Langfuse tracing from Project 1.

## Documents (per project, in `docs/`)
- `requirements.md`: scope, functional and non-functional requirements, acceptance criteria, open questions.
- `design.md`: architecture, components, data models, evaluation methodology, risks.
- `tasks.md`: ordered milestones with checkboxes and a definition of done.

## Shared free stack
| Component | Choice |
|---|---|
| Agent LLM | Gemini free tier (`gemini-2.5-flash`) or Groq free tier (`openai/gpt-oss-120b`; Groq retired Llama 3.3 70B for free users in Aug 2026), behind `get_llm()` |
| Judge LLM | Ollama, Qwen 2.5 7B or Llama 3.1 8B (3B if RAM is under 8 GB) |
| MCP | Official `mcp` Python SDK, FastMCP |
| Orchestration | LangGraph |
| Tracing | Langfuse (self-hosted Docker or Cloud Hobby) |
| Embeddings | `BAAI/bge-small-en-v1.5` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Vector DB | Qdrant (Docker or local mode) |
| Cache | Redis or local embedding-similarity cache |
| RAG eval | RAGAS with Ollama judge |
| CI / tests | GitHub Actions (public repo), pytest |

## Global conventions
- Python 3.11+, `uv` or `venv`, `pyproject.toml`, `ruff` for lint/format.
- Secrets only in `.env` (git-ignored) and GitHub Secrets. Ship `.env.example`.
- Every eval run writes a versioned JSON report to `reports/` so runs can be compared.
- Free-tier rate limits change. Check Groq and Gemini current limits before M3 of Project 1 and record them in `docs/limits.md`.
- Local-only judge means no eval cost, but eval runs are slow. Design for caching of judge results.

## Decisions needed from you
See the "Open questions" section in each `requirements.md`.
