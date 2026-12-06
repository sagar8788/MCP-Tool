# Project 1: Implementation Plan and Status

## M0: Setup
- [x] Repo skeleton, `pyproject.toml`, ruff, pytest, `.env.example` (no Makefile: `make` is not on this Windows machine, so commands are `uv run` scripts, see README)
- [x] Ollama judge model `qwen2.5:7b` pulled
- [x] Free-tier limits checked and recorded in `docs/limits.md`. Groq `llama-3.3-70b-versatile` is retired, so defaults are Gemini `gemini-2.5-flash` and Groq `openai/gpt-oss-120b`
- [x] Langfuse via Docker Compose (v2 server, headless init, keys preconfigured)

## M1: MCP servers
- [x] CRM, calendar and docs servers with seed data
- [x] Seed reset and snapshot helpers
- [x] Unit tests for every tool (`tests/test_servers.py`)
- [x] All three servers launched over stdio and their 15 tools listed and called through the MCP client

## M2: LLM factory and agent
- [x] `get_llm()` for Groq, Gemini, Ollama with retry, rate limiter and disk cache
- [x] MCP client wiring and LangGraph agent loop with max-steps and error handling
- [x] `run_task()` returns a Trajectory
- [x] `mcp-demo` verified end to end with a local Ollama model
- [x] Agent tests with a scripted fake LLM
- [x] Demo run with Groq `openai/gpt-oss-120b` (4 steps, optimal, traced in Langfuse)
- [x] Full 43-task eval run `groq-t0` (91% task success after fixing a Unicode bug in the answer matcher)

## M3: Tracing
- [x] Langfuse tracer (custom LangChain callback on the Langfuse v2 client, because the SDK's own handler does not support LangChain 1.x)
- [x] Verified in Langfuse: trace with nested agent/tools spans, LLM generations with token usage, tool spans

## M4: Eval dataset and rule metrics
- [x] Task schema and loader
- [x] 43 tasks across 5 categories
- [x] Metrics: tool selection, argument correctness, state-based success, steps ratio and efficiency
- [x] Metric and oracle unit tests
- [x] `mcp-eval` with resume, JSON and Markdown report, replay scoring, run comparison

## M5: Judge and calibration
- [x] Four rubrics with versioned prompts and tolerant JSON parsing
- [x] Judge sanity check on clear pass and fail cases (4 of 4 correct)
- [x] Labelling CLI and calibration script (accuracy, kappa, confusion matrix, dev/held-out split)
- [x] Generated 102 trajectories on the 17 judge-rubric tasks (`reports/calib`: Groq, Qwen 2.5 7B and Llama 3.2 at temperatures 0.7 and 1.0)
- [x] Labelled 102 trajectories. Labels came from Claude, not a human (recorded as `labeler: claude`). Optional: relabel with `uv run mcp-label reports/calib` for a human reference
- [x] Calibrated: v1 kappa 0.42 (held-out). Moved `clarification` to rules, tightened other prompts on dev, v2 held-out kappa 0.75 (n=37, optimistic, see README)

## M6: Polish
- [x] README with architecture, commands, metric definitions
- [x] Results table in README from a real run
- [x] Failure-mode analysis (4 examples) from a real run
- [ ] Eval-as-tests in replay mode on committed trajectories (needs a real run first)
- [ ] Optional: GitHub Actions for unit tests

## Definition of done
All acceptance criteria in `requirements.md` section 7 are met, and a fresh clone reaches `mcp-demo` using only the README.
