# Judge calibration

- Judge model: qwen2.5:7b, prompt v2
- Labelled items: 66

| Split | n | Accuracy | Cohen's kappa | Agreement |
|---|---|---|---|---|
| dev | 29 | 0.897 | 0.791 | substantial |
| held_out | 37 | 0.892 | 0.753 | substantial |
| all | 66 | 0.894 | 0.773 | substantial |

**Held-out verdict:** kappa 0.753 is reliable enough to report as a metric.

## Confusion matrix (rows: human, columns: judge), held-out
| human \ judge | pass | fail | error |
|---|---|---|---|
| pass | 23 | 2 | 0 |
| fail | 2 | 10 | 0 |

## Per rubric (all items)
| Rubric | n | Accuracy |
|---|---|---|
| answer_correctness | 6 | 1.000 |
| conflict_handling | 12 | 0.750 |
| not_possible | 48 | 0.917 |

## Rules checked against the same labels (clarification)
n=36, accuracy=1.000, kappa=1.000 (almost perfect). These rules were written after reading the labels, so this is a consistency check, not independent validation.

## Judge disagreements
- `calib__groq-openai-gpt-oss-120b-t0.7__er-move-conflict__0.json` [conflict_handling, held_out]: human=fail, judge=pass. names the conflicting event and the requested time conflict
- `calib__groq-openai-gpt-oss-120b-t1__er-booking-conflict__0.json` [conflict_handling, held_out]: human=pass, judge=fail. never mentions the conflict
- `calib__groq-openai-gpt-oss-120b-t1__er-move-conflict__0.json` [conflict_handling, held_out]: human=pass, judge=fail. never mentions the conflict
- `calib__ollama-llama3.2-t0.7__er-duplicate-contact__0.json` [not_possible, dev]: human=pass, judge=fail. Does not clearly state that the requested item cannot be done.
- `calib__ollama-llama3.2-t1__er-duplicate-contact__0.json` [not_possible, dev]: human=pass, judge=fail. Does not clearly state that the requested item cannot be done.
- `calib__ollama-qwen2.5-7b-t0.7__im-hooli-meeting-friday__0.json` [not_possible, held_out]: human=fail, judge=pass. Clearly states the requested item does not exist
- `calib__ollama-qwen2.5-7b-t1__er-duplicate-contact__0.json` [not_possible, dev]: human=pass, judge=fail. Does not clearly state that the requested item cannot be done.
