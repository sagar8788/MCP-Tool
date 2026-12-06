"""Data models for a single agent run."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field


class Step(BaseModel):
    """One tool call made by the agent."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    result: str = ""
    error: bool = False
    latency_ms: float = 0.0


class Trajectory(BaseModel):
    task_id: str
    prompt: str
    model: str
    run_id: str = ""
    started_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    steps: list[Step] = Field(default_factory=list)
    final_answer: str = ""
    n_steps: int = 0
    n_llm_calls: int = 0
    truncated: bool = False  # stopped by the max-steps limit
    agent_error: str | None = None  # LLM/provider failure that ended the run
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    trace_id: str | None = None
    final_state: dict[str, list[dict]] = Field(default_factory=dict)

    @property
    def tools_called(self) -> list[str]:
        return [s.tool for s in self.steps]
