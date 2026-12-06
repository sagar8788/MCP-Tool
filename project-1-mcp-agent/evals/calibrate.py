"""Compare the LLM judge with the human labels.

  uv run mcp-calibrate                 # judge all labelled items, write calibration report
  uv run mcp-calibrate --split dev     # use while tuning prompts (never tune on held_out)

The held-out split is the number to report. If kappa there is below 0.6, judge-based
metrics should be described as indicative only.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from mcp_agent.llm import get_judge_llm, model_id
from mcp_agent.trajectory import Trajectory

from .judge.judge import judge_rubric
from .judge.prompts import PROMPT_VERSION
from .labeling.label_cli import LABEL_DIR, TRAJ_DIR, load_labels
from .metrics import score_task
from .run_eval import seed_state
from .schema import load_tasks
from .stats import accuracy, cohen_kappa, confusion, interpret_kappa

KAPPA_THRESHOLD = 0.6


def summarize_split(rows: list[dict]) -> dict:
    h, j = [r["label"] for r in rows], [r["judge"] for r in rows]
    k = cohen_kappa(h, j)
    return {
        "n": len(rows),
        "accuracy": accuracy(h, j),
        "kappa": k,
        "agreement": interpret_kappa(k),
        "confusion": confusion(h, j) if rows else {},
    }


def render(result: dict) -> str:
    def f(v):
        return "n/a" if v is None else f"{v:.3f}"

    lines = [
        "# Judge calibration",
        "",
        f"- Judge model: {result['judge_model']}, prompt {result['prompt_version']}",
        f"- Labelled items: {result['n_labels']}",
        "",
        "| Split | n | Accuracy | Cohen's kappa | Agreement |",
        "|---|---|---|---|---|",
    ]
    for name in ("dev", "held_out", "all"):
        s = result["splits"].get(name)
        if s:
            lines.append(
                f"| {name} | {s['n']} | {f(s['accuracy'])} | {f(s['kappa'])} | {s['agreement']} |"
            )
    held = result["splits"].get("held_out")
    if held and held["kappa"] is not None:
        verdict = (
            "reliable enough to report as a metric"
            if held["kappa"] >= KAPPA_THRESHOLD
            else "below 0.6: report judge-based metrics as indicative only"
        )
        lines += ["", f"**Held-out verdict:** kappa {f(held['kappa'])} is {verdict}."]
    lines += ["", "## Confusion matrix (rows: human, columns: judge), held-out"]
    if held and held["confusion"]:
        lines += ["| human \\ judge | pass | fail | error |", "|---|---|---|---|"]
        for hl, row in held["confusion"].items():
            lines.append(f"| {hl} | {row['pass']} | {row['fail']} | {row['error']} |")
    lines += ["", "## Per rubric (all items)", "| Rubric | n | Accuracy |", "|---|---|---|"]
    for r, s in result["by_rubric"].items():
        lines.append(f"| {r} | {s['n']} | {f(s['accuracy'])} |")
    rc = result["rule_checked"]
    if rc["n"]:
        lines += [
            "",
            f"## Rules checked against the same labels ({', '.join(rc['rubrics'])})",
            f"n={rc['n']}, accuracy={f(rc['accuracy'])}, kappa={f(rc['kappa'])} ({rc['agreement']}). "
            "These rules were written after reading the labels, so this is a consistency check, "
            "not independent validation.",
        ]
        for d in rc["disagreements"]:
            lines.append(f"- `{d['key']}`: label={d['label']}, rule={d['judge']}. {d['reason']}")
    lines += ["", "## Judge disagreements"]
    for d in result["disagreements"]:
        lines.append(
            f"- `{d['key']}` [{d['rubric']}, {d['split']}]: human={d['label']}, "
            f"judge={d['judge']}. {d['reason']}"
        )
    return "\n".join(lines) + "\n"


async def calibrate(split: str | None) -> dict:
    labels = load_labels()
    if split:
        labels = [x for x in labels if x["split"] == split]
    tasks = {t.id: t for t in load_tasks()}
    llm = get_judge_llm()
    rows, rule_rows = [], []
    for i, lab in enumerate(labels, 1):
        task = tasks[lab["task_id"]]
        traj = Trajectory.model_validate_json((TRAJ_DIR / lab["key"]).read_text("utf-8"))
        if lab["rubric"] not in task.judge_rubrics:
            # This aspect is decided by rules now. Check the rules against the same labels.
            score = score_task(task, traj, seed_state(task.seed))
            verdict = "pass" if score["rule_success"] else "fail"
            reason = "; ".join(score["failure_reasons"])
            rule_rows.append({**lab, "judge": verdict, "reason": reason})
            print(
                f"[{i}/{len(labels)}] {lab['key']} {lab['rubric']}: label={lab['label']} rule={verdict}"
            )
            continue
        res = await judge_rubric(llm, lab["rubric"], task, traj)
        rows.append({**lab, "judge": res["verdict"], "reason": res["reason"]})
        print(
            f"[{i}/{len(labels)}] {lab['key']} {lab['rubric']}: label={lab['label']} judge={res['verdict']}"
        )
    splits = {s: summarize_split([r for r in rows if r["split"] == s]) for s in ("dev", "held_out")}
    splits["all"] = summarize_split(rows)
    rubrics = sorted({r["rubric"] for r in rows})
    return {
        "judge_model": model_id(llm),
        "prompt_version": PROMPT_VERSION,
        "n_labels": len(rows),
        "rule_checked": {
            **summarize_split(rule_rows),
            "rubrics": sorted({r["rubric"] for r in rule_rows}),
            "disagreements": [r for r in rule_rows if r["label"] != r["judge"]],
        },
        "splits": {k: v for k, v in splits.items() if v["n"]},
        "by_rubric": {r: summarize_split([x for x in rows if x["rubric"] == r]) for r in rubrics},
        "disagreements": [r for r in rows if r["label"] != r["judge"]],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "held_out"])
    args = ap.parse_args()
    if not load_labels():
        raise SystemExit("No labels found. Run `uv run mcp-label reports/<run>` first.")
    result = asyncio.run(calibrate(args.split))
    out: Path = LABEL_DIR / (
        "calibration.json" if not args.split else f"calibration_{args.split}.json"
    )
    out.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    md = render(result)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
