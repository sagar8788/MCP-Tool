# Project 1: MCP Tool-Orchestration Agent with Calibrated Eval Suite — Requirements

## 1. Goal
Build an agent that completes multi-step business tasks by calling tools exposed by several self-written MCP servers, and measure its quality with a reproducible evaluation suite. The suite uses rule-based checks first and an LLM judge only where rules cannot decide. The judge is calibrated against about 100 trajectories labelled by hand.

## 2. Users and use cases
- Primary user: the author, as a portfolio piece and an interview demo.
- Secondary: a reviewer who clones the repo, runs `make eval` and sees metrics.

Example tasks:
1. "Find the contact for Acme Corp, check my calendar for Thursday, and book a 30-minute demo at the first free slot."
2. "Summarize the latest proposal document for Globex and log a note on their CRM record."
3. "Reschedule all meetings with Initech this week to next week and add a CRM note for each."
4. Tasks with a trap: ambiguous contact name, no free slot, missing document. The agent should ask or report, not guess.

## 3. Scope
### In scope
- 3 required MCP servers, 1 optional (FastMCP, stdio transport; streamable HTTP optional):
  - **CRM**: contacts, companies, deals, notes.
  - **Calendar**: events, free/busy, create/move/cancel.
  - **Document store**: list, read, search, create docs.
  - Optional **Email outbox** (mock send, no real mail).
- LangGraph agent that discovers tools from the servers at start-up.
- `get_llm()` factory (Groq, Gemini, Ollama).
- Langfuse tracing of every run.
- Eval suite: task dataset, trajectory capture, rule-based metrics, LLM judge, calibration report, pytest integration.

### Out of scope
- Real third-party integrations, auth/OAuth, a web UI, multi-user support.
- Fine-tuning models.

## 4. Functional requirements
| ID | Requirement |
|----|-------------|
| FR-1 | Each MCP server exposes typed tools with docstrings and JSON-schema inputs, and runs standalone. |
| FR-2 | Servers use seeded in-memory or SQLite state. State resets deterministically from a seed file per task run. |
| FR-3 | The agent loads tools from all configured servers via MCP clients and exposes them to the LLM. |
| FR-4 | The agent plans and executes multi-step tasks (target 2–8 tool calls) with a configurable max-step limit. |
| FR-5 | The agent handles tool errors (bad args, not found) by retrying with corrected args or reporting failure. |
| FR-6 | The agent asks a clarifying question or declines when a task is ambiguous or impossible (traps). |
| FR-7 | `get_llm(provider, model)` is the only place that constructs an LLM client. |
| FR-8 | Every run produces a trajectory record: messages, tool calls (name, args, result), final answer, step count, latency, token usage if available. |
| FR-9 | Every run is traced in Langfuse, with the trajectory ID linked. |
| FR-10 | The task dataset has at least 40 tasks in YAML/JSON. Each has a prompt, a seed state, expected tool set, expected argument constraints, and an expected final state or answer assertion. |
| FR-11 | Rule-based metrics: tool-selection accuracy, argument correctness, end-to-end task success (state-based), steps per task vs. optimal. |
| FR-12 | LLM judge (Ollama) scores only what rules cannot decide: final answer quality, clarification appropriateness, summary faithfulness. |
| FR-13 | About 100 trajectories are hand-labelled. Judge agreement is reported (accuracy, Cohen's kappa, confusion matrix) on a held-out part. |
| FR-14 | The eval CLI outputs a JSON report and a Markdown summary, and supports comparing two runs. |
| FR-15 | A pytest suite covers servers (unit), agent smoke tests (with a mocked LLM), and metric functions. |

## 5. Metric definitions
- **Tool-selection accuracy**: precision/recall/F1 of the set of tools called vs. the expected set, plus order-sensitive check where the task requires an order.
- **Argument correctness**: per call, required arguments match expected values or satisfy constraints (exact, regex, or range). Reported as fraction of calls correct.
- **Task success**: the final server state satisfies the task's assertions (for example event exists at 14:00, note attached to the right contact). Answer-only tasks use rule checks on key facts, falling back to the judge.
- **Steps per task**: number of tool calls, and ratio to the optimal count from the dataset.
- **Judge agreement**: kappa against human labels, used to decide whether judge scores are reported.

## 6. Non-functional requirements
| ID | Requirement |
|----|-------------|
| NFR-1 | Cost: $0. Only free tiers and local models. |
| NFR-2 | Reproducibility: seeded state, temperature 0 for eval runs, pinned dependencies, recorded model name and version in every report. |
| NFR-3 | Rate-limit tolerance: client-side backoff and a configurable request pace. A full eval run should complete within free-tier daily limits or resume from a checkpoint. |
| NFR-4 | Judge runs on CPU with 8 GB RAM, using a 3B fallback model. |
| NFR-5 | Security: secrets in `.env`, never in logs or traces. Servers are mock, with no network side effects. |
| NFR-6 | Setup in under 15 minutes from README (`uv sync`, `docker compose up` for Langfuse, `make demo`). |

## 7. Acceptance criteria
1. `make demo` runs one task end-to-end and prints the trajectory and a Langfuse trace link.
2. `make eval` runs all tasks and writes the report with all four rule-based metrics.
3. At least 100 labelled trajectories are committed, with a calibration report showing judge kappa.
4. Metric functions have unit tests, and `pytest` passes with no network access (LLM mocked).
5. README includes an architecture diagram, a results table, and a failure-mode analysis with 3 or more examples.

## 8. Risks
- Free-tier rate limits or model changes break reproducibility. Mitigation: response caching keyed by (model, messages, tools) and a recorded-trajectory replay mode.
- 7B local judge is weak. Mitigation: narrow, rubric-based prompts, binary or 3-level scores, and reporting kappa honestly.
- Llama 70B tool-calling quirks on Groq. Mitigation: validate tool-call JSON and add a repair step.
- Label effort of 100 trajectories. Mitigation: a small CLI labelling tool, and generating trajectories from multiple models and temperatures to get variety.

## 9. Open questions
1. Is the domain (CRM + calendar + docs) final? Is an email-outbox 4th server wanted?
2. Do you prefer Groq or Gemini as the default agent LLM? (Both are supported behind `get_llm()`.)
3. Langfuse: self-hosted Docker or Cloud Hobby? Is Docker available on your machine?
4. How much RAM does your machine have, to choose the 7B or 3B judge?
5. Is a stdio-only transport acceptable? (Recommended for simplicity.)
