# Project 1: MCP Tool-Orchestration Agent with a Calibrated Evaluation Suite

## Summary
A LangGraph agent that completes multi-step business tasks through three custom-built MCP servers (CRM, calendar, documents). It comes with an evaluation suite that uses rules first and a locally run LLM judge only where rules cannot decide.

## Tech stack
Python 3.13, MCP Python SDK (FastMCP), LangGraph, LangChain, Groq (`gpt-oss-120b`), Gemini and Ollama support, Ollama (Qwen 2.5 7B as judge), Langfuse (self-hosted with Docker), SQLite, Pydantic, pytest, ruff, uv.

## What I built
- **Three MCP servers:** CRM, calendar and document store, 15 tools in total. They run over stdio with FastMCP and share seeded SQLite state. Each task starts from a clean reset, so runs are reproducible.
- **Agent:** a LangGraph tool-calling loop with a step limit and tool-error recovery. Provider failures are recorded instead of crashing the run. A single `get_llm()` factory switches between Groq, Gemini and Ollama, and adds retries, request pacing and an on-disk response cache.
- **Tracing:** a custom LangChain callback for the Langfuse v2 client, because Langfuse's own handler does not work with LangChain 1.x. Each run produces one trace with nested spans, LLM calls with token counts, and one span per tool call.
- **Eval dataset:** 43 tasks in YAML: happy path (13), multi-step (12), error recovery (6), ambiguity (6), impossible (6).
- **Rule-based metrics:**
  - Tool-selection precision, recall and F1, with ordering checks.
  - Argument correctness, using exact, regex, range and contains matchers.
  - State-based task success. It checks the final database, required facts in the answer, forbidden tools and run health.
  - Steps per task against the optimal count, plus an efficiency score.
- **LLM judge:** a local Qwen 2.5 7B judge with three versioned rubrics (`not_possible`, `conflict_handling`, `answer_correctness`), used only where rules cannot decide.
- **Tooling:** CLI commands to run, resume, replay-score and compare evals, and to label and calibrate the judge. Reports are written as JSON and Markdown.
- **Tests:** 82 pytest tests that run with no network or API keys. The agent is tested with a scripted fake LLM. Oracle tests confirm every state-changing task is solvable and is not already satisfied by doing nothing.

## Models used and how
| Model | Provider | Role | How it was used |
|---|---|---|---|
| `openai/gpt-oss-120b` | Groq free tier (hosted) | Main agent | Ran all 43 tasks at temperature 0 (the 91% result). Also generated calibration trajectories at temperatures 0.7 and 1.0. Tool calls go through LangChain `bind_tools` to the MCP tools. |
| `qwen2.5:7b` | Ollama (local, CPU) | LLM judge | Scores three rubrics at temperature 0 and returns JSON (verdict plus reason). Calibrated against labeled trajectories. |
| `qwen2.5:7b` | Ollama (local) | Weak agent | Generated failure-rich trajectories at temperatures 0.7 and 1.0 for judge calibration. |
| `llama3.2` (3B) | Ollama (local) | Weak agent | Same role as Qwen as an agent. Also used for early smoke tests. |
| Claude | Anthropic | Reference labeler | Labeled the 102 calibration trajectories against the rubrics. These are LLM labels, not human ones. Claude also wrote the code. |

`gemini-2.5-flash` is supported behind `get_llm()` and is the code default, but it was **never run**. Do not list it as evaluated.

How the models were used:
- **One factory:** `get_llm(provider, model, temperature)` is the only place LLM clients are created. Switching models is a config change.
- **Agent vs. judge separation:** the agent is hosted and the judge is local, a different model, so a model never grades itself. Judging is free and unlimited.
- **Deterministic runs:** temperature 0 plus a disk cache keyed on prompt and model settings. Re-scoring is free and reproducible.
- **Free-tier handling:** request pacing and retries with backoff. If the daily quota runs out, the run stops and resumes by name. Groq retired `llama-3.3-70b-versatile` for free users in August 2026, so `gpt-oss-120b` was used.
- **Weak models on purpose:** the small local models produced realistic failures (guessed IDs, false "sent" claims, wrong clarifying questions). Judge calibration needed these, because the strong model rarely fails.
- **Judge as last resort:** rules decide success from the final database state, tool calls and answer facts. The judge only handles answer wording that rules cannot check.

## Results
- **Agent run:** Groq `gpt-oss-120b`, temperature 0, 43 tasks, **91% end-to-end task success**.
  - Tool-selection F1 0.96, argument accuracy 0.92, 2.33 tool calls per task on average.
  - 100% on error recovery, 92% on happy-path and multi-step tasks.
- **Four failure modes found:** guessing instead of asking, claiming a capability it lacks, dropping a required argument, and wasting steps until the step limit.
- **Scorer bug fixed:** reading failing answers showed my answer matcher broke on Unicode characters the model emitted (narrow no-break spaces, non-breaking hyphens). Fixing it moved the reported success from 81% to 91%.
- **Judge calibration:** 102 labeled trajectories from three models at two temperatures. The 7B judge started at kappa 0.42 (held-out). Its `clarification` rubric scored below chance, so I moved that check to deterministic rules and tightened the other prompts using only the dev split. Held-out kappa rose to 0.75, with 89% accuracy on 37 items.

## Resume bullets
- Built an MCP tool-orchestration agent (LangGraph, FastMCP) over three self-written MCP servers with 15 tools (CRM, calendar, documents), traced end to end in self-hosted Langfuse.
- Designed a 43-task evaluation suite scoring tool selection, argument correctness, state-based task success and steps per task, with an LLM judge used only where rules cannot decide. The agent reached 91% task success and 0.96 tool-selection F1 on Groq `gpt-oss-120b`.
- Calibrated a local Qwen 2.5 7B judge on 102 labeled trajectories (LLM reference labels). Held-out Cohen's kappa rose from 0.42 to 0.75 after moving a below-chance rubric to deterministic rules and tuning prompts on a dev split only.
- Found and fixed a Unicode bug in my own scorer that understated success by 10 points, by reading failing answers instead of trusting the aggregate.
- Evaluated `gpt-oss-120b` (Groq) as the tool-calling agent, with a local Qwen 2.5 7B judge (Ollama) calibrated on trajectories from gpt-oss-120b, Qwen 2.5 7B and Llama 3.2 at two temperatures.

## Wording to keep honest
- The 102 labels were written by Claude, not by hand. Do not write "hand-labeled". Say "labeled with an LLM reference". To claim hand-labeled, relabel first with `uv run mcp-label reports/calib`.
- The 0.75 kappa is optimistic: I read the first calibration's disagreements before tuning, and 37 items is small. Say "held-out kappa of about 0.75 on 37 items".
- The agent results come from one model, one run, at temperature 0. A few points of difference between runs is noise.
- Gemini was never run.

## Not done
- Pytest replay tests on committed trajectories.
- GitHub Actions workflow.
- `docs/requirements.md` and `docs/design.md` still mention `make` and Llama 3.3 70B. `README.md` and `docs/tasks.md` are current.
