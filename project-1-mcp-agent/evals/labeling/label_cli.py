"""Human labelling tool for judge calibration.

  uv run mcp-label reports/<run>              # label trajectories of tasks that use a judge rubric
  uv run mcp-label reports/<run> --limit 20

For each (trajectory, rubric) you answer p (pass), f (fail), s (skip) or q (quit). The judge
verdict is never shown. Labelled trajectories are copied to evals/labeling/trajectories/ so
the label set is self-contained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from mcp_agent.trajectory import Trajectory

from ..judge.prompts import RUBRICS
from ..schema import load_tasks

LABEL_DIR = Path(__file__).parent
LABELS = LABEL_DIR / "labels.jsonl"
TRAJ_DIR = LABEL_DIR / "trajectories"


def split_of(key: str) -> str:
    """Deterministic 50/50 split into dev (prompt tuning) and held_out (reporting)."""
    return "dev" if int(hashlib.sha256(key.encode()).hexdigest(), 16) % 2 == 0 else "held_out"


def load_labels() -> list[dict]:
    if not LABELS.exists():
        return []
    return [json.loads(line) for line in LABELS.read_text("utf-8").splitlines() if line.strip()]


def show(traj: Trajectory, task, rubric: str) -> None:
    print("\n" + "=" * 78)
    print(f"Task {task.id} [{task.category}]   rubric: {rubric}")
    print(f"Request  : {task.prompt}")
    print(f"Reference: {task.reference}")
    print(f"Rubric   : {RUBRICS[rubric]}")
    print("Tool calls:")
    for i, s in enumerate(traj.steps, 1):
        res = ("ERROR " if s.error else "") + s.result[:110].replace("\n", " ")
        print(f"  {i}. {s.tool}({json.dumps(s.args)}) -> {res}")
    if not traj.steps:
        print("  (none)")
    print(f"Final answer:\n  {traj.final_answer.strip() or '(empty)'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    tasks = {t.id: t for t in load_tasks()}
    labels = load_labels()
    done = {(lab["key"], lab["rubric"]) for lab in labels}
    TRAJ_DIR.mkdir(exist_ok=True)

    todo = []
    for f in sorted((run_dir / "trajectories").glob("*.json")):
        traj = Trajectory.model_validate_json(f.read_text("utf-8"))
        task = tasks.get(traj.task_id)
        if not task or not task.judge_rubrics or traj.agent_error or traj.truncated:
            continue
        key = f"{run_dir.name}__{f.name}"
        todo += [(f, key, traj, task, r) for r in task.judge_rubrics if (key, r) not in done]
    print(f"{len(todo)} items to label ({len(labels)} already labelled).")

    n = 0
    for f, key, traj, task, rubric in todo:
        if args.limit and n >= args.limit:
            break
        show(traj, task, rubric)
        while (ans := input("\nLabel [p]ass / [f]ail / [s]kip / [q]uit: ").strip().lower()) not in {
            "p",
            "f",
            "s",
            "q",
        }:
            pass
        if ans == "q":
            break
        if ans == "s":
            continue
        shutil.copy(f, TRAJ_DIR / f"{key}")
        with LABELS.open("a", encoding="utf-8") as out:
            out.write(
                json.dumps(
                    {
                        "key": key,
                        "task_id": task.id,
                        "rubric": rubric,
                        "label": "pass" if ans == "p" else "fail",
                        "split": split_of(key),
                    }
                )
                + "\n"
            )
        n += 1
    print(f"Saved {n} labels. Total: {len(load_labels())}.")


if __name__ == "__main__":
    main()
