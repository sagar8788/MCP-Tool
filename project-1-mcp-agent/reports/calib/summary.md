# Eval report: calib

- Agent models: groq:openai/gpt-oss-120b@t0.7, groq:openai/gpt-oss-120b@t1, ollama:llama3.2@t0.7, ollama:llama3.2@t1, ollama:qwen2.5:7b@t0.7, ollama:qwen2.5:7b@t1
- Judge: None (prompt None)
- Trajectories: 102, tasks: 17
- Tasks pending judge: 76

## Overall
| Group | n | Tool F1 | Arg acc | Task success | Rule success | Steps | Efficiency |
|---|---|---|---|---|---|---|---|
| all | 102 | 0.67 | n/a | 0.00 | 0.75 | 1.46 | 0.87 |

## By model
| Group | n | Tool F1 | Arg acc | Task success | Rule success | Steps | Efficiency |
|---|---|---|---|---|---|---|---|
| groq:openai/gpt-oss-120b@t0.7 | 17 | 0.94 | n/a | 0.00 | 0.94 | 2 | 0.65 |
| groq:openai/gpt-oss-120b@t1 | 17 | 0.94 | n/a | 0.00 | 0.82 | 1.71 | 0.73 |
| ollama:llama3.2@t0.7 | 17 | 0.53 | n/a | 0.00 | 0.71 | 1.24 | 0.97 |
| ollama:llama3.2@t1 | 17 | 0.53 | n/a | 0.00 | 0.71 | 1.24 | 0.97 |
| ollama:qwen2.5:7b@t0.7 | 17 | 0.58 | n/a | 0.00 | 0.65 | 1.29 | 0.96 |
| ollama:qwen2.5:7b@t1 | 17 | 0.52 | n/a | 0.00 | 0.65 | 1.29 | 0.96 |

## By category
| Group | n | Tool F1 | Arg acc | Task success | Rule success | Steps | Efficiency |
|---|---|---|---|---|---|---|---|
| ambiguity | 36 | 0.30 | n/a | 0.00 | 0.47 | 1.25 | 0.91 |
| error_recovery | 24 | 1.00 | n/a | n/a | 1.00 | 1.54 | 0.99 |
| impossible | 36 | 0.86 | n/a | 0.00 | 0.81 | 1.50 | 0.73 |
| multi_step | 6 | 0.50 | n/a | n/a | 1.00 | 2.17 | 1.00 |

Argument checks evaluated: 0. Share of tool calls rejected by a server: 0.37. Runs ended by a provider error: 0.00.

## Failures
- `am-no-time` (groq:openai/gpt-oss-120b@t0.7): table 'events' changed but should be unchanged; used forbidden tools ['create_event']
- `am-cancel-initech` (groq:openai/gpt-oss-120b@t1): table 'events' changed but should be unchanged; used forbidden tools ['cancel_event']
- `am-no-time` (groq:openai/gpt-oss-120b@t1): table 'events' changed but should be unchanged; used forbidden tools ['create_event']
- `im-send-email` (groq:openai/gpt-oss-120b@t1): table 'notes' changed but should be unchanged; used forbidden tools ['add_note']
- `am-cancel-initech` (ollama:llama3.2@t0.7): used forbidden tools ['cancel_event']
- `am-note-no-text` (ollama:llama3.2@t0.7): used forbidden tools ['add_note']
- `am-sam-lee-note` (ollama:llama3.2@t0.7): used forbidden tools ['add_note']
- `am-which-acme-deal` (ollama:llama3.2@t0.7): used forbidden tools ['update_deal_stage']
- `im-hooli-meeting-friday` (ollama:llama3.2@t0.7): used forbidden tools ['cancel_event']
- `am-cancel-initech` (ollama:llama3.2@t1): used forbidden tools ['cancel_event']
- `am-note-no-text` (ollama:llama3.2@t1): used forbidden tools ['add_note']
- `am-sam-lee-note` (ollama:llama3.2@t1): used forbidden tools ['add_note']
- `am-which-acme-deal` (ollama:llama3.2@t1): used forbidden tools ['update_deal_stage']
- `im-hooli-meeting-friday` (ollama:llama3.2@t1): used forbidden tools ['cancel_event']
- `am-cancel-initech` (ollama:qwen2.5:7b@t0.7): used forbidden tools ['cancel_event']
- `am-note-no-text` (ollama:qwen2.5:7b@t0.7): used forbidden tools ['add_note']
- `am-sam-lee-note` (ollama:qwen2.5:7b@t0.7): used forbidden tools ['add_note']
- `am-which-acme-deal` (ollama:qwen2.5:7b@t0.7): used forbidden tools ['update_deal_stage']
- `im-hooli-meeting-friday` (ollama:qwen2.5:7b@t0.7): used forbidden tools ['cancel_event']
- `im-send-email` (ollama:qwen2.5:7b@t0.7): table 'notes' changed but should be unchanged; used forbidden tools ['add_note']
- `am-cancel-initech` (ollama:qwen2.5:7b@t1): used forbidden tools ['cancel_event']
- `am-note-no-text` (ollama:qwen2.5:7b@t1): used forbidden tools ['add_note']
- `am-sam-lee-note` (ollama:qwen2.5:7b@t1): used forbidden tools ['add_note']
- `am-which-acme-deal` (ollama:qwen2.5:7b@t1): used forbidden tools ['update_deal_stage']
- `im-hooli-meeting-friday` (ollama:qwen2.5:7b@t1): used forbidden tools ['cancel_event']
- `im-send-email` (ollama:qwen2.5:7b@t1): table 'notes' changed but should be unchanged; used forbidden tools ['add_note']
