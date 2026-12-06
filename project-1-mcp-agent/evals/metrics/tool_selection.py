"""Tool-selection accuracy: did the agent call the right tools?"""

from __future__ import annotations

from mcp_agent.trajectory import Trajectory

from ..schema import Task


def _is_subsequence(expected: list[str], called: list[str]) -> bool:
    it = iter(called)
    return all(any(c == e for c in it) for e in expected)


def tool_selection(task: Task, traj: Trajectory) -> dict:
    expected, called = set(task.expected_tools), set(traj.tools_called)
    acceptable = expected | set(task.allowed_tools)
    hit = expected & called
    precision = len(called & acceptable) / len(called) if called else (1.0 if not expected else 0.0)
    recall = len(hit) / len(expected) if expected else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "order_ok": _is_subsequence(task.expected_tools, traj.tools_called)
        if task.ordered
        else True,
        "forbidden_used": sorted(called & set(task.forbidden_tools)),
        "missing": sorted(expected - called),
        "extra": sorted(called - acceptable),
    }
