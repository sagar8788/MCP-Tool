"""Argument correctness: did the calls carry the right arguments?"""

from __future__ import annotations

from mcp_agent.trajectory import Trajectory

from ..matchers import match_dict
from ..schema import Task


def argument_correctness(task: Task, traj: Trajectory) -> dict:
    """Each ArgCheck passes if at least one call to its tool matches every expected argument."""
    results = []
    for check in task.arg_checks:
        calls = [s for s in traj.steps if s.tool == check.tool]
        ok = any(match_dict(s.args, check.args) for s in calls)
        results.append({"tool": check.tool, "passed": ok, "called": bool(calls)})
    n = len(results)
    total_calls = len(traj.steps)
    return {
        "checks": results,
        "accuracy": (sum(r["passed"] for r in results) / n) if n else None,
        "n_checks": n,
        # Share of calls the server rejected (bad ids, formats, conflicts).
        "error_call_rate": (sum(s.error for s in traj.steps) / total_calls) if total_calls else 0.0,
    }
