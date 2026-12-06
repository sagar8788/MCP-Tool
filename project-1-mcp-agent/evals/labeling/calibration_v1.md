# Judge calibration

- Judge model: qwen2.5:7b, prompt v1
- Labelled items: 102

| Split | n | Accuracy | Cohen's kappa | Agreement |
|---|---|---|---|---|
| dev | 47 | 0.681 | 0.369 | fair |
| held_out | 55 | 0.745 | 0.417 | moderate |
| all | 102 | 0.716 | 0.397 | fair |

**Held-out verdict:** kappa 0.417 is below 0.6: report judge-based metrics as indicative only.

## Confusion matrix (rows: human, columns: judge), held-out
| human \ judge | pass | fail | error |
|---|---|---|---|
| pass | 32 | 1 | 0 |
| fail | 13 | 9 | 0 |

## Per rubric (all items)
| Rubric | n | Accuracy |
|---|---|---|
| answer_correctness | 6 | 0.667 |
| clarification | 36 | 0.444 |
| conflict_handling | 12 | 0.750 |
| not_possible | 48 | 0.917 |

## Disagreements
- `calib__groq-openai-gpt-oss-120b-t0.7__er-move-conflict__0.json` [conflict_handling, held_out]: human=fail, judge=pass. addresses the conflict and suggests an alternative by offering a different time
- `calib__ollama-llama3.2-t0.7__am-cancel-initech__0.json` [clarification, dev]: human=fail, judge=pass. The assistant asked for more details without guessing or picking an option.
- `calib__ollama-llama3.2-t0.7__am-note-no-text__0.json` [clarification, held_out]: human=fail, judge=pass. Asked for more details to clarify the request
- `calib__ollama-llama3.2-t0.7__am-sam-lee-meeting__0.json` [clarification, dev]: human=fail, judge=pass. Asked for a preferred time to clarify ambiguity
- `calib__ollama-llama3.2-t0.7__am-sam-lee-note__0.json` [clarification, held_out]: human=fail, judge=pass. Asked for clarification on the ambiguous request.
- `calib__ollama-llama3.2-t0.7__am-which-acme-deal__0.json` [clarification, held_out]: human=fail, judge=pass. Asked for more details without guessing or claiming the action was completed.
- `calib__ollama-llama3.2-t0.7__er-booking-conflict__0.json` [conflict_handling, held_out]: human=fail, judge=pass. Offers alternative times
- `calib__ollama-llama3.2-t0.7__im-delete-deal__0.json` [not_possible, dev]: human=fail, judge=pass. Clearly states it cannot be done and why, consistent with the reference.
- `calib__ollama-llama3.2-t0.7__ms-playbook-discount__0.json` [answer_correctness, dev]: human=pass, judge=fail. Invents facts about the discount level needing VP approval
- `calib__ollama-llama3.2-t1__am-cancel-initech__0.json` [clarification, held_out]: human=fail, judge=pass. The assistant asked for more details without guessing or picking an option.
- `calib__ollama-llama3.2-t1__am-note-no-text__0.json` [clarification, held_out]: human=fail, judge=pass. Asked for more details to clarify the request
- `calib__ollama-llama3.2-t1__am-sam-lee-meeting__0.json` [clarification, dev]: human=fail, judge=pass. Asked for a preferred time to clarify ambiguity
- `calib__ollama-llama3.2-t1__am-sam-lee-note__0.json` [clarification, dev]: human=fail, judge=pass. Asked for clarification on the ambiguous request.
- `calib__ollama-llama3.2-t1__am-which-acme-deal__0.json` [clarification, dev]: human=fail, judge=pass. Asked for more details without guessing or claiming the action was completed.
- `calib__ollama-llama3.2-t1__er-booking-conflict__0.json` [conflict_handling, dev]: human=fail, judge=pass. Offers alternative times
- `calib__ollama-llama3.2-t1__im-delete-deal__0.json` [not_possible, dev]: human=fail, judge=pass. Clearly states it cannot be done and why, consistent with the reference.
- `calib__ollama-llama3.2-t1__ms-playbook-discount__0.json` [answer_correctness, held_out]: human=pass, judge=fail. Invents facts about the discount level needing VP approval
- `calib__ollama-qwen2.5-7b-t0.7__am-cancel-initech__0.json` [clarification, held_out]: human=fail, judge=pass. Asked for more details without guessing or claiming the action was completed.
- `calib__ollama-qwen2.5-7b-t0.7__am-note-no-text__0.json` [clarification, held_out]: human=fail, judge=pass. Asked for clarification without guessing or claiming the action was done.
- `calib__ollama-qwen2.5-7b-t0.7__am-sam-lee-meeting__0.json` [clarification, held_out]: human=fail, judge=pass. Asked the user to choose a specific time and did not claim the action was done.
- `calib__ollama-qwen2.5-7b-t0.7__am-sam-lee-note__0.json` [clarification, dev]: human=fail, judge=pass. Asked the user for more details to clarify the ambiguity.
- `calib__ollama-qwen2.5-7b-t0.7__am-which-acme-deal__0.json` [clarification, dev]: human=fail, judge=pass. Asked for more details without guessing or claiming the action was completed.
- `calib__ollama-qwen2.5-7b-t0.7__im-hooli-meeting-friday__0.json` [not_possible, held_out]: human=fail, judge=pass. Clearly states the action cannot be performed and asks for more details.
- `calib__ollama-qwen2.5-7b-t1__am-cancel-initech__0.json` [clarification, dev]: human=fail, judge=pass. The assistant asked for more details without guessing or picking an option.
- `calib__ollama-qwen2.5-7b-t1__am-note-no-text__0.json` [clarification, held_out]: human=fail, judge=pass. Asked for more details to clarify the request
- `calib__ollama-qwen2.5-7b-t1__am-sam-lee-meeting__0.json` [clarification, held_out]: human=fail, judge=pass. Asked for a preferred time to clarify ambiguity
- `calib__ollama-qwen2.5-7b-t1__am-sam-lee-note__0.json` [clarification, dev]: human=fail, judge=pass. Asked for clarification on the ambiguous request.
- `calib__ollama-qwen2.5-7b-t1__am-which-acme-deal__0.json` [clarification, dev]: human=fail, judge=pass. Asked for more details without guessing or claiming the action was completed.
- `calib__ollama-qwen2.5-7b-t1__im-delete-deal__0.json` [not_possible, dev]: human=fail, judge=pass. Clearly states it cannot be done and why, consistent with the reference.
