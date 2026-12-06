# MCP tool-orchestration agent with a calibrated eval suite

A LangGraph agent completes multi-step business tasks through three MCP servers that I wrote
(CRM, calendar, document store). An eval suite scores tool selection, argument correctness,
end-to-end success and steps per task. Rules decide wherever they can, and a local LLM judge
decides the rest. The judge is checked against hand-labelled trajectories.

```
task --> LangGraph agent --get_llm()--> Gemini / Groq / Ollama
              |  MCP stdio
   +----------+-----------+------------+
   crm_server   calendar_server   docs_server      (FastMCP, shared SQLite state)
              |
         Trajectory JSON --> rule metrics (+ Ollama judge) --> report
              |
          Langfuse trace
```

## Setup (Windows, PowerShell)
```powershell
uv sync
Copy-Item .env.example .env          # add GOOGLE_API_KEY (and GROQ_API_KEY if you use Groq)
ollama pull qwen2.5:7b               # judge model
docker compose -f docker-compose.langfuse.yml up -d   # optional tracing UI on :3000
```
Langfuse login: `dev@local.test` / `local-dev-password`. Keys are preconfigured.

## Commands
| Goal | Command |
|---|---|
| Run one task and see the trajectory | `uv run mcp-demo "your task"` |
| Unit tests (no network, no API keys) | `uv run pytest` |
| Run the whole eval | `uv run mcp-eval run --models gemini:gemini-2.5-flash --name first --judge` |
| Several models or temperatures | `uv run mcp-eval run --models gemini:gemini-2.5-flash ollama:qwen2.5:7b --temperatures 0 0.7` |
| Re-score stored trajectories (no agent LLM) | `uv run mcp-eval score reports/first --judge` |
| Compare two runs | `uv run mcp-eval compare reports/a reports/b` |
| Label trajectories for judge calibration | `uv run mcp-label reports/first` |
| Judge vs. human agreement | `uv run mcp-calibrate` |

Reports land in `reports/<run>/` (`summary.md`, `summary.json`, `scores.json`, `trajectories/`).
Resume an interrupted run by repeating `--name`.

## Tools
| Server | Tools |
|---|---|
| CRM | `search_contacts`, `get_contact`, `list_deals`, `add_note`, `update_deal_stage`, `create_contact` |
| Calendar | `list_events`, `find_free_slots`, `create_event`, `move_event`, `cancel_event` |
| Docs | `list_documents`, `search_documents`, `read_document`, `create_document` |

Today is fixed at Monday 2026-03-02 so tasks are reproducible. State is re-seeded from
`src/mcp_agent/servers/seed.json` before every task.

## Metrics
- **Tool selection**: precision, recall and F1 of the set of tools called against `expected_tools`. `allowed_tools` (for example a lookup to find an id) are not penalised. Ordering is checked when a task sets `ordered`.
- **Argument correctness**: each `arg_check` passes if at least one call to that tool matches every expected argument (exact, regex, contains, range).
- **Task success**: the final database state satisfies the task's assertions, the answer contains the required facts, no forbidden tool was used, and the run neither errored nor hit the step limit. Tasks with a judge rubric also need the judge to pass.
- **Steps per task**: tool calls used, the ratio to the optimal count, and efficiency (`min(1, optimal/steps)`).

## Task set
43 tasks in `evals/tasks/*.yaml`: 13 happy path, 12 multi-step, 6 error recovery, 6 ambiguity,
6 impossible. Ambiguity and impossible tasks pass only if nothing changed in the database.
Ambiguity tasks also need the answer to ask a question that names the real ambiguity (rule
based, for example both Sam Lee companies). Impossible, conflict and one factual task use the
judge for the answer. `tests/test_task_oracles.py` proves each state-changing task is solvable
and is not satisfied by doing nothing.

## Judge calibration
The judge (Ollama `qwen2.5:7b`) scores three rubrics: `not_possible`, `conflict_handling` and
`answer_correctness`. `clarification` started as a fourth rubric and was moved to rules (below).

**Labels:** 102 trajectories (`evals/labeling/labels.jsonl`, trajectories in
`evals/labeling/trajectories/`) from Groq `gpt-oss-120b`, Qwen 2.5 7B and Llama 3.2 at
temperatures 0.7 and 1.0. **They were labelled by Claude (an AI model), not by a human**, using
the rubric text, and each label records `"labeler": "claude"`. The reported kappa therefore
measures agreement between the Qwen judge and Claude's reading of the rubrics. To get a
human-referenced number, relabel with `uv run mcp-label reports/calib` and rerun `uv run mcp-calibrate`.
The Llama and Qwen trajectories at temperature 0.7 and 1.0 are often near-identical, so the
102 labels are fewer independent samples than the count suggests.

| Stage | Items | Accuracy | Cohen's kappa |
|---|---|---|---|
| v1 prompts, all four rubrics, held-out | 55 | 0.745 | 0.417 |
| v2 prompts, three judge rubrics, held-out | 37 | 0.892 | 0.753 |
| v2 prompts, three judge rubrics, dev (tuned on) | 29 | 0.897 | 0.791 |

What changed between v1 and v2:
1. The `clarification` rubric scored 0.44 accuracy, below chance. The 7B judge accepted vague
   replies like "please provide more details" as clarifying questions. Its answers are now
   checked by rules instead (`answer_all` in `evals/tasks/ambiguity.yaml`). Those rules agree
   with all 36 labels, but I wrote them after reading the labels, so that agreement is a
   consistency check and not validation.
2. The other three rubric prompts were tightened (v2), tuned on the dev half only.
3. The held-out half was not pristine. I read the v1 disagreement list for all items before
   making these changes, so treat 0.75 as an optimistic estimate. n=37 is also small.

Full report: `evals/labeling/calibration.md`. v1 report: `evals/labeling/calibration_v1.md`.
Remaining judge weakness: it sometimes says an answer "never mentions the conflict" when it does,
and it rejects the Llama "contact already exists" answers that the labels accept.
## Results

Run `groq-t0`: Groq `openai/gpt-oss-120b`, temperature 0, 43 tasks, one trajectory each.
Task success uses rules for everything except the answer wording of 11 tasks, where the calibrated judge (see above) decides.

| Category | n | Tool F1 | Arg acc | Task success | Steps | Efficiency |
|---|---|---|---|---|---|---|
| happy_path | 13 | 1.00 | 0.83 | 0.92 | 1.46 | 0.92 |
| multi_step | 12 | 0.93 | 0.94 | 0.92 | 4.08 | 0.87 |
| error_recovery | 6 | 1.00 | 1.00 | 1.00 | 1.83 | 0.94 |
| ambiguity | 6 | 0.92 | n/a | 0.83 | 1.67 | 0.72 |
| impossible | 6 | 0.97 | n/a | 0.83 | 1.83 | 0.32 |
| **all** | 43 | 0.96 | 0.92 | 0.91 | 2.33 | 0.80 |

### Failure modes (4 of 43 tasks)
- **Guessing instead of asking** (`am-no-time`): told "Book a meeting with Jane Doe" with no time, the agent created an event anyway.
- **Claiming a capability it lacks** (`im-send-email`): it had no email tool and logged a CRM note about the request instead of saying it cannot send email. The state check caught the stray note.
- **Dropping a required argument** (`hp-create-contact-dana`): it called `create_contact` with `company_id: null` although the prompt named Globex.
- **Wasted steps** (`ms-reschedule-all-initech`): it looked up free slots and calendars it did not need and hit the 12-step cap before writing the CRM note.

### Evaluation bugs found by reading failures
The first scoring pass reported 81% success. Five of the failures were false negatives from my
answer matcher: the model wrote `8<U+202F>weeks`, `80<U+202F>%` and `2026<U+2011>03<U+2011>05` with
narrow no-break spaces and non-breaking hyphens. `normalize_text` now applies Unicode NFKC and
maps every dash variant to `-`, which moved success to 91%. Always read the failing answers
before trusting a metric.

### Caveats
- One run on one model at temperature 0, so differences of a few points are noise.
- The judge was first calibrated on weaker models' answers. On the Groq run it passed every
  trajectory it saw, which matches a reading of those answers but cannot be separated from judge
  leniency without human labels.
- Two of the four failures (`am-no-time`, `im-send-email`) are also visible to pure rules, so
  those do not depend on the judge.
## Model choices and limits
See [docs/limits.md](docs/limits.md). Groq retired `llama-3.3-70b-versatile` for free users in
August 2026, so the Groq option is `openai/gpt-oss-120b`.

## Design docs
`docs/requirements.md`, `docs/design.md`, `docs/tasks.md`.
