"""Task dataset schema and loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

TASKS_DIR = Path(__file__).parent / "tasks"
Category = Literal["happy_path", "multi_step", "error_recovery", "ambiguity", "impossible"]


class ArgCheck(BaseModel):
    """At least one call to ``tool`` must satisfy every matcher in ``args``."""

    tool: str
    args: dict[str, Any]


class StateAssertion(BaseModel):
    """A rule over the final database state.

    kind=row_exists / row_absent: ``table`` + ``where`` (column -> matcher).
    kind=count: ``table`` + ``where`` + ``count`` (exact number of matching rows).
    kind=unchanged: ``tables`` must equal the seed state.
    """

    kind: Literal["row_exists", "row_absent", "count", "unchanged"]
    table: str | None = None
    where: dict[str, Any] = Field(default_factory=dict)
    count: int | None = None
    tables: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self):
        if self.kind in ("row_exists", "row_absent", "count") and not self.table:
            raise ValueError(f"{self.kind} needs a table")
        if self.kind == "count" and self.count is None:
            raise ValueError("count assertion needs count")
        if self.kind == "unchanged" and not self.tables:
            raise ValueError("unchanged needs tables")
        return self


class Task(BaseModel):
    id: str
    prompt: str
    category: Category
    expected_tools: list[str] = Field(default_factory=list)
    # Reasonable extra tools (for example a lookup to find an id). Not penalised in precision.
    allowed_tools: list[str] = Field(default_factory=list)
    ordered: bool = False
    forbidden_tools: list[str] = Field(default_factory=list)
    arg_checks: list[ArgCheck] = Field(default_factory=list)
    state_assertions: list[StateAssertion] = Field(default_factory=list)
    # Each item must appear in the final answer. A list item means "any of these".
    answer_all: list[str | list[str]] = Field(default_factory=list)
    answer_none: list[str] = Field(default_factory=list)
    optimal_steps: int
    # Rubric names (see evals/judge/prompts.py) for aspects rules cannot decide.
    judge_rubrics: list[str] = Field(default_factory=list)
    # Ground-truth facts handed to the judge for rubrics that need them.
    reference: str = ""
    seed: str | None = None
    notes: str = ""


def load_tasks(path: str | Path | None = None) -> list[Task]:
    base = Path(path) if path else TASKS_DIR
    files = [base] if base.is_file() else sorted(base.glob("*.yaml"))
    tasks: list[Task] = []
    for f in files:
        data = yaml.safe_load(f.read_text(encoding="utf-8")) or []
        tasks.extend(Task(**item) for item in data)
    ids = [t.id for t in tasks]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Duplicate task ids: {sorted(dupes)}")
    return tasks
