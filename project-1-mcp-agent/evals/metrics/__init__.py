"""Rule-based metrics. ``score_task`` runs all of them for one trajectory."""

from __future__ import annotations

from typing import Any

from mcp_agent.trajectory import Trajectory

from ..schema import Task
from .arguments import argument_correctness
from .steps import steps_metric
from .success import rule_success
from .tool_selection import tool_selection


def score_task(task: Task, traj: Trajectory, seed_state: dict[str, Any]) -> dict:
    ts = tool_selection(task, traj)
    success = rule_success(task, traj, seed_state, ts["forbidden_used"])
    if not ts["order_ok"]:
        success["failure_reasons"].append("tools called in the wrong order")
        success["passed"] = False
    return {
        "task_id": task.id,
        "category": task.category,
        "model": traj.model,
        "tool_selection": ts,
        "arguments": argument_correctness(task, traj),
        "steps": steps_metric(task, traj),
        "rule_success": success["passed"],
        "state_ok": success["state_ok"],
        "answer_ok": success["answer_ok"],
        "failure_reasons": success["failure_reasons"],
        "agent_error": traj.agent_error,
        "needs_judge": bool(task.judge_rubrics),
    }
