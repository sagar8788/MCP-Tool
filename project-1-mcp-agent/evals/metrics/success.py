"""End-to-end task success from rules: final state, answer content, and run health."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from mcp_agent.trajectory import Trajectory

from ..matchers import match_dict, match_value, normalize_text
from ..schema import StateAssertion, Task


def _rows(state: dict[str, list[dict]], table: str) -> list[dict]:
    rows = [dict(r) for r in state.get(table, [])]
    if table == "events":
        for r in rows:  # derived column so tasks can assert on duration
            fmt = "%Y-%m-%dT%H:%M"
            r["duration_min"] = int(
                (
                    datetime.strptime(r["end"], fmt) - datetime.strptime(r["start"], fmt)
                ).total_seconds()
                // 60
            )
    return rows


def check_assertion(a: StateAssertion, state: dict, seed_state: dict) -> tuple[bool, str]:
    if a.kind == "unchanged":
        for t in a.tables:
            if state.get(t) != seed_state.get(t):
                return False, f"table {t!r} changed but should be unchanged"
        return True, ""
    matches = [r for r in _rows(state, a.table or "") if match_dict(r, a.where)]
    if a.kind == "row_exists":
        return (bool(matches), "" if matches else f"no {a.table} row matches {a.where}")
    if a.kind == "row_absent":
        return (
            not matches,
            "" if not matches else f"{a.table} row matching {a.where} still exists",
        )
    ok = len(matches) == a.count
    return (
        ok,
        "" if ok else f"expected {a.count} {a.table} rows matching {a.where}, found {len(matches)}",
    )


def check_answer(task: Task, answer: str) -> list[str]:
    """Return a list of answer-rule failures (empty list means the answer passes)."""
    text = normalize_text(answer)
    failures = []
    for item in task.answer_all:
        options = [item] if isinstance(item, str) else item
        if not any(normalize_text(o) in text for o in options):
            failures.append(f"answer missing {options}")
    for bad in task.answer_none:
        if normalize_text(bad) in text:
            failures.append(f"answer should not contain {bad!r}")
    return failures


def rule_success(
    task: Task, traj: Trajectory, seed_state: dict[str, Any], forbidden_used: list[str]
) -> dict:
    reasons: list[str] = []
    if traj.agent_error:
        reasons.append(f"agent error: {traj.agent_error[:120]}")
    if traj.truncated:
        reasons.append("hit max steps")
    state_results = [
        check_assertion(a, traj.final_state, seed_state) for a in task.state_assertions
    ]
    reasons += [msg for ok, msg in state_results if not ok]
    answer_failures = check_answer(task, traj.final_answer)
    reasons += answer_failures
    if forbidden_used:
        reasons.append(f"used forbidden tools {forbidden_used}")
    if not traj.final_answer.strip() and not traj.agent_error and not traj.truncated:
        reasons.append("empty final answer")
    return {
        "state_ok": all(ok for ok, _ in state_results),
        "answer_ok": not answer_failures,
        "passed": not reasons,
        "failure_reasons": reasons,
    }


__all__ = ["check_answer", "check_assertion", "match_value", "rule_success"]
