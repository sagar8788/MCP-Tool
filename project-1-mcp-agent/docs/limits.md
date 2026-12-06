# Free-tier limits and model choices (checked 2026-12-02)

Free-tier limits change often. Recheck before a large run.

## Agent LLM
| Provider | Model | Status | Source |
|---|---|---|---|
| Google Gemini | `gemini-2.5-flash` | Default. Third-party pages report about 10 RPM, 250 RPD and 250K TPM on the free tier, but I could not load Google's own limits page, so confirm the numbers in AI Studio (Dashboard, Rate limits). | [Google AI Studio rate limits](https://aistudio.google.com/docs/rate-limits) |
| Groq | `openai/gpt-oss-120b` | Free tier. Groq's [rate limits page](https://console.groq.com/docs/rate-limits) lists 30 RPM, 1K RPD, 8K TPM and 200K TPD for it. | Groq docs |
| Groq | `llama-3.3-70b-versatile` | **Not usable.** Groq's [deprecations page](https://console.groq.com/docs/deprecations) shows it was shut down for free and developer users on 2026-08-16. | Groq docs |
| Ollama (local) | `qwen2.5:7b`, `llama3.2` | Unlimited, slower (30 to 300 s per task on CPU) and weaker at tool use. Useful for extra trajectories with more failures, which the judge calibration needs. | local |

Judge: Ollama `qwen2.5:7b` (fits in 15 GB RAM).

## What this means for the eval
- One agent call sends about 2.5K tokens of tool schemas plus the conversation. On Groq's 8K TPM, expect roughly 2 calls per minute, so use Groq only for a small comparison run, and set `LLM_MIN_INTERVAL_S=30`.
- 43 tasks need about 150 LLM calls per pass. With Gemini this fits in one day. Responses are cached on disk (`LLM_CACHE_DIR`), so reruns after a crash cost nothing.
- Runs stop cleanly on provider errors (recorded as `agent_error`) and `mcp-eval run --name <same name>` resumes where it stopped.
