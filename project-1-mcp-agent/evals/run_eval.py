"""Eval CLI.

mcp-eval run     --models gemini:gemini-2.5-flash [--temperatures 0 0.7] [--judge]
mcp-eval score   RUN_DIR [--judge]        # recompute metrics from stored trajectories (no agent LLM)
mcp-eval compare RUN_A RUN_B
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from mcp_agent.agent.runner import run_task
from mcp_agent.llm import get_judge_llm, get_llm, model_id
from mcp_agent.servers import db
from mcp_agent.trajectory import Trajectory

from .judge.judge import judge_trajectory
from .judge.prompts import PROMPT_VERSION
from .metrics import score_task
from .report import build_report, compare, final_success, write_report
from .schema import Task, load_tasks

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9.]+", "-", text).strip("-")


_seed_cache: dict[str, dict] = {}


def seed_state(seed: str | None) -> dict[str, list[dict]]:
    key = seed or "default"
    if key not in _seed_cache:
        with tempfile.TemporaryDirectory() as tmp:
            path = db.reset_db(str(Path(tmp) / "seed.db"), seed)
            _seed_cache[key] = db.snapshot(path)
    return _seed_cache[key]


def traj_path(run_dir: Path, label: str, task_id: str, k: int) -> Path:
    return run_dir / "trajectories" / f"{slug(label)}__{task_id}__{k}.json"


async def run_all(args: argparse.Namespace, tasks: list[Task], run_dir: Path) -> None:
    variants = [(m, t) for m in args.models for t in args.temperatures]
    total = len(variants) * len(tasks) * args.repeat
    done = 0
    for spec, temp in variants:
        provider, _, model = spec.partition(":")
        llm = get_llm(provider, model or None, temperature=temp)
        label = f"{spec}@t{temp:g}"
        for task in tasks:
            for k in range(args.repeat):
                done += 1
                path = traj_path(run_dir, label, task.id, k)
                if (
                    path.exists()
                    and not Trajectory.model_validate_json(path.read_text("utf-8")).agent_error
                ):
                    print(f"[{done}/{total}] skip {path.name}")
                    continue
                t0 = time.perf_counter()
                traj = await run_task(
                    task.prompt,
                    task_id=task.id,
                    llm=llm,
                    seed=task.seed,
                    max_steps=args.max_steps,
                    session_id=run_dir.name,
                    model_label=label,
                )
                if traj.agent_error and re.search(r"per day|TPD|RPD|quota", traj.agent_error, re.I):
                    # Daily quota is gone. Do not save this run, so a resume retries the task.
                    print(f"Daily quota exhausted: {traj.agent_error[:200]}")
                    print(f"Stopping. Resume later with: --name {run_dir.name}")
                    return
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(traj.model_dump_json(indent=1), encoding="utf-8")
                print(
                    f"[{done}/{total}] {label} {task.id}: steps={traj.n_steps} "
                    f"{'ERR ' + traj.agent_error[:60] if traj.agent_error else 'ok'} "
                    f"({time.perf_counter() - t0:.0f}s)"
                )


async def score_all(run_dir: Path, tasks: list[Task], use_judge: bool) -> dict[str, Any]:
    by_id = {t.id: t for t in tasks}
    judge_llm = get_judge_llm() if use_judge else None
    judge_name = model_id(judge_llm) if judge_llm else None
    jdir = run_dir / "judgements"
    scores = []
    for f in sorted((run_dir / "trajectories").glob("*.json")):
        traj = Trajectory.model_validate_json(f.read_text("utf-8"))
        task = by_id.get(traj.task_id)
        if task is None:
            print(f"warning: no task {traj.task_id!r} for {f.name}")
            continue
        score = score_task(task, traj, seed_state(task.seed))
        score["trajectory_file"] = f.name
        jfile = jdir / f.name
        if task.judge_rubrics and score["rule_success"] and not traj.agent_error:
            cached = json.loads(jfile.read_text("utf-8")) if jfile.exists() else None
            fresh = (
                cached
                and all(
                    v["prompt_version"] == PROMPT_VERSION and v["verdict"] != "error"
                    for v in cached.values()
                )
                and set(cached) == set(task.judge_rubrics)
            )
            if fresh:
                score["judge"] = cached
            elif judge_llm:
                print(f"judging {f.name} ...")
                score["judge"] = await judge_trajectory(judge_llm, task, traj)
                jdir.mkdir(exist_ok=True)
                jfile.write_text(json.dumps(score["judge"], indent=1), encoding="utf-8")
        score["final_success"] = final_success(score)
        scores.append(score)
    meta = {
        "run_name": run_dir.name,
        "models": sorted({s["model"] for s in scores}),
        "n_tasks": len({s["task_id"] for s in scores}),
        "judge_model": judge_name,
        "judge_prompt_version": PROMPT_VERSION if judge_name else None,
    }
    report = build_report(scores, meta)
    (run_dir / "scores.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")
    write_report(report, run_dir)
    return report


def print_overall(report: dict[str, Any], run_dir: Path) -> None:
    print((run_dir / "summary.md").read_text("utf-8"))
    print(f"Reports written to {run_dir}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    ap = argparse.ArgumentParser(prog="mcp-eval")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the agent on the task set, then score")
    r.add_argument(
        "--models",
        nargs="+",
        default=["gemini:gemini-2.5-flash"],
        help="provider:model entries",
    )
    r.add_argument("--temperatures", nargs="+", type=float, default=[0.0])
    r.add_argument("--repeat", type=int, default=1)
    r.add_argument("--tasks", default=None, help="tasks dir or yaml file")
    r.add_argument("--filter", default=None, help="regex on task id or category")
    r.add_argument("--max-steps", type=int, default=None)
    r.add_argument("--name", default=None, help="run directory name (resumes if it exists)")
    r.add_argument("--judge", action="store_true")

    s = sub.add_parser("score", help="re-score stored trajectories")
    s.add_argument("run_dir")
    s.add_argument("--tasks", default=None)
    s.add_argument("--judge", action="store_true")

    c = sub.add_parser("compare", help="compare two runs")
    c.add_argument("run_a")
    c.add_argument("run_b")

    args = ap.parse_args()
    if args.cmd == "compare":
        a = json.loads((Path(args.run_a) / "summary.json").read_text("utf-8"))
        b = json.loads((Path(args.run_b) / "summary.json").read_text("utf-8"))
        print(compare(a, b))
        return

    tasks = load_tasks(args.tasks)
    if args.cmd == "run":
        if args.filter:
            tasks = [t for t in tasks if re.search(args.filter, f"{t.id} {t.category}")]
        run_dir = REPORTS / (args.name or time.strftime("run-%Y%m%d-%H%M%S"))
        run_dir.mkdir(parents=True, exist_ok=True)
        asyncio.run(run_all(args, tasks, run_dir))
    else:
        run_dir = Path(args.run_dir)
    report = asyncio.run(score_all(run_dir, tasks, args.judge))
    print_overall(report, run_dir)


if __name__ == "__main__":
    main()
