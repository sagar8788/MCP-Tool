"""``uv run mcp-demo "your task"``: run one task and print the trajectory."""

from __future__ import annotations

import argparse
import asyncio
import sys

from . import tracing
from .agent.runner import run_task

DEFAULT_TASK = (
    "Find Jane Doe's contact at Acme Corp, check my calendar for Thursday 2026-03-05, and book "
    "a 30-minute demo at the first free slot. Then add a CRM note on her record about the demo."
)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("task", nargs="?", default=DEFAULT_TASK)
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--no-trace", action="store_true")
    args = ap.parse_args()

    from .llm import get_llm

    llm = get_llm(args.provider, args.model)
    traj = asyncio.run(run_task(args.task, llm=llm, trace=not args.no_trace))

    print(f"Task : {traj.prompt}\nModel: {traj.model}\n")
    for i, s in enumerate(traj.steps, 1):
        flag = "ERR " if s.error else ""
        print(f"{i}. {flag}{s.tool}({s.args})\n   -> {s.result[:160].replace(chr(10), ' ')}")
    print(f"\nFinal answer:\n{traj.final_answer or '(none)'}")
    if traj.agent_error:
        print(f"\nAgent error: {traj.agent_error}")
    if traj.truncated:
        print("\nStopped: max steps reached.")
    print(
        f"\nsteps={traj.n_steps} llm_calls={traj.n_llm_calls} "
        f"tokens={traj.input_tokens}+{traj.output_tokens} latency={traj.latency_s}s"
    )
    if url := tracing.trace_url(traj.trace_id):
        print(f"Trace: {url}")


if __name__ == "__main__":
    main()
