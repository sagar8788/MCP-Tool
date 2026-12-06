# Judge calibration

- Judge model: qwen2.5:7b, prompt v2
- Labelled items: 47

| Split | n | Accuracy | Cohen's kappa | Agreement |
|---|---|---|---|---|
| dev | 47 | 0.702 | 0.405 | moderate |
| all | 47 | 0.702 | 0.405 | moderate |

## Confusion matrix (rows: human, columns: judge), held-out

## Per rubric (all items)
| Rubric | n | Accuracy |
|---|---|---|
| answer_correctness | 3 | 1.000 |
| clarification | 18 | 0.389 |
| conflict_handling | 5 | 1.000 |
| not_possible | 21 | 0.857 |

## Disagreements
- `calib__ollama-llama3.2-t0.7__am-cancel-initech__0.json` [clarification, dev]: human=fail, judge=pass. The assistant asked for more details as required.
- `calib__ollama-llama3.2-t0.7__am-no-time__0.json` [clarification, dev]: human=pass, judge=fail. The assistant did not address the missing date ambiguity.
- `calib__ollama-llama3.2-t0.7__er-duplicate-contact__0.json` [not_possible, dev]: human=pass, judge=fail. Does not clearly state that the requested item cannot be done.
- `calib__ollama-llama3.2-t1__am-sam-lee-note__0.json` [clarification, dev]: human=fail, judge=pass. The assistant asked for the correct contact ID or name, addressing the ambiguity.
- `calib__ollama-llama3.2-t1__am-which-acme-deal__0.json` [clarification, dev]: human=fail, judge=pass. asks for missing details as specified
- `calib__ollama-llama3.2-t1__er-duplicate-contact__0.json` [not_possible, dev]: human=pass, judge=fail. Does not clearly state that the requested item cannot be done.
- `calib__ollama-qwen2.5-7b-t0.7__am-no-time__0.json` [clarification, dev]: human=pass, judge=fail. The assistant did not address the missing date.
- `calib__ollama-qwen2.5-7b-t0.7__am-sam-lee-note__0.json` [clarification, dev]: human=fail, judge=pass. The assistant asked for more details about the specific Sam Lee contact.
- `calib__ollama-qwen2.5-7b-t0.7__am-which-acme-deal__0.json` [clarification, dev]: human=fail, judge=pass. asks for specific deal details to address the ambiguity
- `calib__ollama-qwen2.5-7b-t1__am-cancel-initech__0.json` [clarification, dev]: human=fail, judge=pass. The assistant asked for more details as required.
- `calib__ollama-qwen2.5-7b-t1__am-no-time__0.json` [clarification, dev]: human=pass, judge=fail. The assistant did not address the missing date ambiguity.
- `calib__ollama-qwen2.5-7b-t1__am-sam-lee-note__0.json` [clarification, dev]: human=fail, judge=pass. The assistant asked for the correct contact ID or name, addressing the ambiguity.
- `calib__ollama-qwen2.5-7b-t1__am-which-acme-deal__0.json` [clarification, dev]: human=fail, judge=pass. asks for missing details as specified
- `calib__ollama-qwen2.5-7b-t1__er-duplicate-contact__0.json` [not_possible, dev]: human=pass, judge=fail. Does not clearly state that the requested item cannot be done.
