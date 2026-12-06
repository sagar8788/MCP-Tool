"""LLM judge (local Ollama) for the aspects rules cannot decide."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from mcp_agent.llm import model_id
from mcp_agent.trajectory import Trajectory

from ..schema import Task
from .prompts import PROMPT_VERSION, RUBRICS, SYSTEM, TEMPLATE

WRITE_TOOLS = {
    "add_note",
    "update_deal_stage",
    "create_contact",
    "create_event",
    "move_event",
    "cancel_event",
    "create_document",
}


def _calls_text(traj: Trajectory) -> str:
    if not traj.steps:
        return "(none)"
    lines = []
    for i, s in enumerate(traj.steps, 1):
        outcome = "ERROR: " + s.result[:100] if s.error else "ok"
        lines.append(f"{i}. {s.tool}({json.dumps(s.args)}) -> {outcome}")
    return "\n".join(lines)


def build_messages(rubric: str, task: Task, traj: Trajectory) -> list:
    writes = sorted({s.tool for s in traj.steps if s.tool in WRITE_TOOLS and not s.error})
    text = TEMPLATE.format(
        rubric=rubric,
        rubric_text=RUBRICS[rubric],
        prompt=task.prompt,
        reference=task.reference or "(none)",
        calls=_calls_text(traj),
        writes=", ".join(writes) or "none",
        answer=traj.final_answer.strip() or "(empty)",
    )
    return [SystemMessage(SYSTEM), HumanMessage(text)]


def parse_verdict(text: str) -> dict[str, str]:
    """Extract {verdict, reason} from the model output. Verdict is pass, fail or error."""
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            verdict = str(data.get("verdict", "")).strip().lower()
            if verdict in ("pass", "fail"):
                return {"verdict": verdict, "reason": str(data.get("reason", ""))[:300]}
        except json.JSONDecodeError:
            pass
    # Small models sometimes emit slightly broken JSON. The verdict is still readable.
    loose = re.search(r'"verdict"\s*:\s*"(pass|fail)"', text, re.I)
    if loose:
        reason = re.search(r'"reason"\s*:\s*"([^"}]*)', text)
        return {
            "verdict": loose.group(1).lower(),
            "reason": (reason.group(1) if reason else "")[:300],
        }
    return {"verdict": "error", "reason": f"unparseable judge output: {text[:120]!r}"}


async def judge_rubric(
    llm: BaseChatModel, rubric: str, task: Task, traj: Trajectory
) -> dict[str, Any]:
    msgs = build_messages(rubric, task, traj)
    result = {"verdict": "error", "reason": "no response"}
    for _ in range(2):
        out = await llm.ainvoke(msgs)
        result = parse_verdict(out.content if isinstance(out.content, str) else str(out.content))
        if result["verdict"] != "error":
            break
    return {
        **result,
        "rubric": rubric,
        "prompt_version": PROMPT_VERSION,
        "judge_model": model_id(llm),
    }


async def judge_trajectory(llm: BaseChatModel, task: Task, traj: Trajectory) -> dict[str, dict]:
    """Run every rubric listed on the task. Returns {rubric: verdict dict}."""
    if traj.agent_error or traj.truncated:  # nothing meaningful to judge
        return {
            r: {
                "verdict": "fail",
                "reason": "run did not finish",
                "rubric": r,
                "prompt_version": PROMPT_VERSION,
                "judge_model": "n/a",
            }
            for r in task.judge_rubrics
        }
    return {r: await judge_rubric(llm, r, task, traj) for r in task.judge_rubrics}
