"""Import labels written outside the interactive CLI.

  uv run python -m evals.labeling.import_labels reports/calib "pfpp..." --labeler claude

``labels`` is a string with one character per trajectory (p = pass, f = fail), in the sorted
file order of ``<run_dir>/trajectories``. Only tasks with exactly one judge rubric are
supported. Each label records who made it, so calibration reports can say whether the
reference labels came from a human or from a model.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from mcp_agent.trajectory import Trajectory

from ..schema import load_tasks
from .label_cli import LABELS, TRAJ_DIR, load_labels, split_of


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("labels", help="string of p/f characters, one per trajectory")
    ap.add_argument(
        "--labeler", required=True, help="who produced the labels, e.g. human or claude"
    )
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    tasks = {t.id: t for t in load_tasks()}
    files = sorted((run_dir / "trajectories").glob("*.json"))
    labels = args.labels.strip().lower()
    if len(files) != len(labels) or set(labels) - {"p", "f"}:
        raise SystemExit(f"Need {len(files)} p/f characters, got {len(labels)}.")

    done = {(x["key"], x["rubric"]) for x in load_labels()}
    TRAJ_DIR.mkdir(exist_ok=True)
    added = 0
    with LABELS.open("a", encoding="utf-8") as out:
        for f, ch in zip(files, labels, strict=True):
            traj = Trajectory.model_validate_json(f.read_text("utf-8"))
            task = tasks[traj.task_id]
            if len(task.judge_rubrics) != 1:
                raise SystemExit(f"{task.id} does not have exactly one rubric")
            key = f"{run_dir.name}__{f.name}"
            rubric = task.judge_rubrics[0]
            if (key, rubric) in done:
                continue
            shutil.copy(f, TRAJ_DIR / key)
            out.write(
                json.dumps(
                    {
                        "key": key,
                        "task_id": task.id,
                        "rubric": rubric,
                        "label": "pass" if ch == "p" else "fail",
                        "split": split_of(key),
                        "labeler": args.labeler,
                    }
                )
                + "\n"
            )
            added += 1
    print(f"Added {added} labels from {args.labeler}.")


if __name__ == "__main__":
    main()
