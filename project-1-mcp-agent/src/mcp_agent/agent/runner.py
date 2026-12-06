"""Run one task end to end and return a Trajectory."""

from __future__ import annotations

import os
import tempfile
import time
import uuid
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .. import tracing
from ..llm import get_llm, model_id
from ..servers import db
from ..trajectory import Step, Trajectory
from .graph import SYSTEM_PROMPT, build_graph, text_of
from .mcp_tools import open_tools


async def run_task(
    prompt: str,
    *,
    task_id: str = "adhoc",
    llm: BaseChatModel | None = None,
    seed: str | Path | None = None,
    max_steps: int | None = None,
    session_id: str | None = None,
    trace: bool = True,
    model_label: str | None = None,
) -> Trajectory:
    """Reset state from ``seed``, run the agent on ``prompt``, and capture the trajectory."""
    llm = llm or get_llm()
    max_steps = max_steps or int(os.environ.get("MAX_STEPS", "12"))
    run_id = uuid.uuid4().hex[:12]
    tmp = tempfile.mkdtemp(prefix="mcp_run_")
    db_path = db.reset_db(str(Path(tmp) / "state.db"), seed)
    label = model_label or model_id(llm)

    handler = (
        tracing.make_handler(
            task_id, session_id, {"task_id": task_id, "model": label, "run_id": run_id}
        )
        if trace
        else None
    )
    config = {"recursion_limit": 4 * max_steps + 10}
    if handler:
        config["callbacks"] = [handler]

    t0 = time.perf_counter()
    async with open_tools(db_path) as tools:
        graph = build_graph(llm, tools, max_steps=max_steps)
        out = await graph.ainvoke(
            {"messages": [SystemMessage(SYSTEM_PROMPT), HumanMessage(prompt)], "steps": []}, config
        )
    latency = time.perf_counter() - t0

    messages = out["messages"]
    last = messages[-1]
    truncated = bool(getattr(last, "tool_calls", None))
    ins = outs = 0
    for m in messages:
        if isinstance(m, AIMessage) and m.usage_metadata:
            ins += m.usage_metadata.get("input_tokens", 0)
            outs += m.usage_metadata.get("output_tokens", 0)

    steps = [Step(**s) for s in out.get("steps", [])]
    final_answer = "" if truncated else text_of(last.content)
    return Trajectory(
        task_id=task_id,
        prompt=prompt,
        model=label,
        run_id=run_id,
        steps=steps,
        n_steps=len(steps),
        n_llm_calls=out.get("llm_calls", 0),
        final_answer=final_answer,
        truncated=truncated,
        agent_error=out.get("error"),
        input_tokens=ins,
        output_tokens=outs,
        latency_s=round(latency, 2),
        trace_id=tracing.finish(handler, final_answer),
        final_state=db.snapshot(db_path),
    )
