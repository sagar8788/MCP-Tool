"""Efficiency: tool calls used compared with the optimal number."""

from __future__ import annotations

from mcp_agent.trajectory import Trajectory

from ..schema import Task


def steps_metric(task: Task, traj: Trajectory) -> dict:
    n = traj.n_steps
    return {
        "steps": n,
        "optimal": task.optimal_steps,
        "ratio": n / task.optimal_steps if task.optimal_steps else None,
        # 1.0 when at or below optimal, lower when the agent wandered.
        "efficiency": min(1.0, task.optimal_steps / n)
        if n
        else (1.0 if task.optimal_steps == 0 else 0.0),
    }
