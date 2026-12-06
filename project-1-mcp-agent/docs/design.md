# Project 1: Design

## 1. Architecture
```
            +------------------+        +--------------------+
 task ----> | LangGraph agent  | <----> | get_llm() (Groq /  |
            | (plan/act/obs)   |        |  Gemini / Ollama)  |
            +--------+---------+        +--------------------+
                     | MCP client sessions (stdio)
        +------------+-------------+--------------+
        v            v             v              v
   crm_server   calendar_server  docs_server  (email_server)
   (FastMCP)    (FastMCP)        (FastMCP)     (optional)
        |            |             |
        +---- SQLite / JSON state, reset from seed per run ----+

 agent run --> Trajectory (JSON) --> Eval harness --> Rule metrics
                    |                                 + Judge (Ollama)
                    +--> Langfuse trace               --> Report
```

## 2. Repository layout
```
project-1-mcp-agent/
  pyproject.toml  Makefile  .env.example  docker-compose.langfuse.yml
  src/mcp_agent/
    llm.py                 # get_llm()
    servers/{crm,calendar,docs}/server.py, models.py, seed.json
    agent/graph.py         # LangGraph definition
    agent/mcp_tools.py     # connect to servers, convert to LangChain tools
    agent/runner.py        # run_task() -> Trajectory
    tracing.py             # Langfuse callback setup
    trajectory.py          # Pydantic models
  evals/
    tasks/*.yaml           # task dataset
    metrics/{tool_selection,arguments,success,steps}.py
    judge/{prompts.py,judge.py}
    labeling/{label_cli.py,labels.jsonl}
    calibrate.py           # kappa, confusion matrix
    run_eval.py            # CLI
  tests/{servers,agent,metrics}/
  reports/
  docs/
```

## 3. Key components
### 3.1 `get_llm()`
`get_llm(provider=None, model=None, temperature=0)` reads env defaults. Returns a LangChain chat model with tool-calling support: `ChatGroq`, `ChatGoogleGenerativeAI`, or `ChatOllama`. Wraps calls with retry and exponential backoff on 429. Optional disk cache for eval runs.

### 3.2 MCP servers
- FastMCP, one process per server, stdio transport.
- Tools are small and well-described, with overlapping vocabulary on purpose (for example `search_contacts` and `search_documents`) so tool selection is a real test.
- State: SQLite file under a temp dir. A `reset(seed)` helper is invoked by the harness before each task, and `snapshot()` is read after the run for state-based checks. Snapshot access goes through the harness directly to the DB, not through an agent-visible tool.

Initial tool sketch:
| Server | Tools |
|---|---|
| CRM | `search_contacts`, `get_contact`, `list_deals`, `add_note`, `update_deal_stage`, `create_contact` |
| Calendar | `list_events`, `find_free_slots`, `create_event`, `move_event`, `cancel_event` |
| Docs | `list_documents`, `search_documents`, `read_document`, `create_document` |

### 3.3 Agent (LangGraph)
Nodes: `agent` (LLM with tools bound) -> conditional edge -> `tools` (execute MCP calls) -> back to `agent`. Terminates on a final message with no tool calls, or when `max_steps` is reached. State holds messages and the step counter. A system prompt states the current date, the rules (ask when ambiguous, do not invent IDs) and the tool-use policy. Tool errors are returned to the model as tool messages.

### 3.4 Trajectory model
```
Trajectory{ task_id, model, seed, started_at, steps[ {tool, args, result, error, latency_ms} ],
            final_answer, n_steps, tokens, trace_id, final_state_snapshot }
```

### 3.5 Task spec (YAML)
```yaml
id: book-demo-acme
prompt: "Book a 30 min demo with Acme's main contact on Thursday."
seed: seeds/base.json
expected_tools: [search_contacts, find_free_slots, create_event]
ordered: false
arg_checks:
  - tool: create_event
    args: { duration_min: 30, attendee_email: "jane@acme.com" }
state_assertions:
  - kind: event_exists
    where: { attendee: jane@acme.com, day: thursday, duration_min: 30 }
optimal_steps: 3
category: happy_path   # happy_path | error_recovery | ambiguity | impossible
judge_rubrics: []      # only if rules cannot decide
```

## 4. Evaluation methodology
1. **Rule-based first**: tool-selection F1, argument correctness, state-based success, steps ratio. These need no LLM.
2. **Judge only for residue**: answer quality, appropriate clarification, summary faithfulness. Rubrics are narrow with 2 or 3 levels, and the output is JSON with a reason. Prompts are versioned.
3. **Calibration**: build about 100 trajectories (40 tasks x 2–3 models/temperatures). Label them by hand through the CLI on the same rubric. Split 50/50 into a dev part (to tune prompts) and a held-out part (to report). Report accuracy, kappa and a confusion matrix. If kappa on the held-out part is below 0.6, report judge metrics as "indicative" only.
4. **Breakdowns**: metrics by category and by model.
5. **Regression**: `run_eval.py --compare a.json b.json` prints deltas.

## 5. Tracing
Langfuse callback handler on the LangGraph run. Session ID is the eval run ID and trace metadata holds the task ID and model. The eval harness stores the trace ID in the trajectory. Langfuse is optional. If it is not configured, the run is a no-op.

## 6. Testing strategy
- Unit tests for every server tool, against a seeded DB.
- Metric tests with hand-built trajectories.
- Agent test with a scripted fake LLM (deterministic tool-call sequence), so no network is needed.
- A replay mode that reruns eval metrics from stored trajectories without calling any LLM.

## 7. Key decisions and trade-offs
| Decision | Choice | Why |
|---|---|---|
| Transport | stdio | Simplest, and it matches how most MCP clients launch servers. |
| State checking | Direct DB snapshot | Reliable success metric that does not depend on the agent's wording. |
| Judge | Local Ollama | Free and unlimited, but weaker. Mitigated by calibration. |
| LLM abstraction | LangChain chat models | Native tool-calling for LangGraph, and easy to swap. |
| Eval determinism | Temp 0 + response cache | Free-tier models still vary, so caching makes reports reproducible. |
