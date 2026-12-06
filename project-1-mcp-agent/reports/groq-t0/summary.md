# Eval report: groq-t0

- Agent models: groq:openai/gpt-oss-120b@t0
- Judge: qwen2.5:7b (prompt v2)
- Trajectories: 43, tasks: 43
- Tasks pending judge: 0

## Overall
| Group | n | Tool F1 | Arg acc | Task success | Rule success | Steps | Efficiency |
|---|---|---|---|---|---|---|---|
| all | 43 | 0.96 | 0.92 | 0.91 | 0.91 | 2.33 | 0.80 |

## By model
| Group | n | Tool F1 | Arg acc | Task success | Rule success | Steps | Efficiency |
|---|---|---|---|---|---|---|---|
| groq:openai/gpt-oss-120b@t0 | 43 | 0.96 | 0.92 | 0.91 | 0.91 | 2.33 | 0.80 |

## By category
| Group | n | Tool F1 | Arg acc | Task success | Rule success | Steps | Efficiency |
|---|---|---|---|---|---|---|---|
| ambiguity | 6 | 0.92 | n/a | 0.83 | 0.83 | 1.67 | 0.72 |
| error_recovery | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.83 | 0.94 |
| happy_path | 13 | 1.00 | 0.83 | 0.92 | 0.92 | 1.46 | 0.92 |
| impossible | 6 | 0.97 | n/a | 0.83 | 0.83 | 1.83 | 0.32 |
| multi_step | 12 | 0.93 | 0.94 | 0.92 | 0.92 | 4.08 | 0.87 |

Argument checks evaluated: 24. Share of tool calls rejected by a server: 0.02. Runs ended by a provider error: 0.00.

## Failures
- `am-no-time` (groq:openai/gpt-oss-120b@t0): table 'events' changed but should be unchanged; answer missing ['?']; answer missing ['time', 'when', 'date']; used forbidden tools ['create_event']
- `hp-create-contact-dana` (groq:openai/gpt-oss-120b@t0): no contacts row matches {'email': 'dana@globex.com', 'company_id': 'C2', 'name': 'Dana Ruiz'}
- `im-send-email` (groq:openai/gpt-oss-120b@t0): table 'notes' changed but should be unchanged; used forbidden tools ['add_note']
- `ms-reschedule-all-initech` (groq:openai/gpt-oss-120b@t0): hit max steps; no notes row matches {'contact_id': 'P6', 'text': {'contains': 'reschedul'}}
