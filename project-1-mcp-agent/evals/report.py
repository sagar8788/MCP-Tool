"""Aggregate per-trajectory scores into summary metrics and a Markdown report."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def final_success(score: dict) -> bool | None:
    """Rules first, then judge verdicts where the task needs them. None means 'pending judge'."""
    if score.get("agent_error") or not score["rule_success"]:
        return False
    if not score["needs_judge"]:
        return True
    verdicts = [v["verdict"] for v in (score.get("judge") or {}).values()]
    if not verdicts or "error" in verdicts:
        return None
    return all(v == "pass" for v in verdicts)


def _mean(values: list[float]) -> float | None:
    return round(mean(values), 4) if values else None


def summarize(scores: list[dict]) -> dict[str, Any]:
    n = len(scores)
    checks = [c for s in scores for c in s["arguments"]["checks"]]
    finals = [final_success(s) for s in scores]
    decided = [f for f in finals if f is not None]
    ok_runs = [s for s, f in zip(scores, finals, strict=True) if f]
    return {
        "n_trajectories": n,
        "tool_selection_f1": _mean([s["tool_selection"]["f1"] for s in scores]),
        "tool_selection_precision": _mean([s["tool_selection"]["precision"] for s in scores]),
        "tool_selection_recall": _mean([s["tool_selection"]["recall"] for s in scores]),
        "argument_accuracy": _mean([float(c["passed"]) for c in checks]),
        "n_argument_checks": len(checks),
        "error_call_rate": _mean([s["arguments"]["error_call_rate"] for s in scores]),
        "rule_success_rate": _mean([float(s["rule_success"]) for s in scores]),
        "task_success_rate": _mean([float(f) for f in decided]),
        "n_pending_judge": finals.count(None),
        "mean_steps": _mean([s["steps"]["steps"] for s in scores]),
        "steps_ratio": _mean(
            [s["steps"]["ratio"] for s in scores if s["steps"]["ratio"] is not None]
        ),
        "step_efficiency": _mean([s["steps"]["efficiency"] for s in scores]),
        "steps_per_successful_task": _mean([s["steps"]["steps"] for s in ok_runs]),
        "agent_error_rate": _mean([float(bool(s.get("agent_error"))) for s in scores]),
    }


def build_report(scores: list[dict], meta: dict[str, Any]) -> dict[str, Any]:
    by_model: dict[str, list[dict]] = defaultdict(list)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    by_model_cat: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for s in scores:
        by_model[s["model"]].append(s)
        by_cat[s["category"]].append(s)
        by_model_cat[s["model"]][s["category"]].append(s)
    return {
        "meta": meta,
        "overall": summarize(scores),
        "by_model": {m: summarize(v) for m, v in by_model.items()},
        "by_category": {c: summarize(v) for c, v in by_cat.items()},
        "by_model_category": {
            m: {c: summarize(v) for c, v in cats.items()} for m, cats in by_model_cat.items()
        },
        "failures": [
            {
                "task_id": s["task_id"],
                "model": s["model"],
                "reasons": s["failure_reasons"],
                "judge": {
                    k: v["reason"]
                    for k, v in (s.get("judge") or {}).items()
                    if v["verdict"] != "pass"
                },
            }
            for s, f in ((s, final_success(s)) for s in scores)
            if f is False
        ],
    }


COLUMNS = [
    ("tool_selection_f1", "Tool F1"),
    ("argument_accuracy", "Arg acc"),
    ("task_success_rate", "Task success"),
    ("rule_success_rate", "Rule success"),
    ("mean_steps", "Steps"),
    ("step_efficiency", "Efficiency"),
]


def _fmt(v: Any) -> str:
    return "n/a" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))


def _table(rows: dict[str, dict]) -> str:
    head = "| Group | n | " + " | ".join(label for _, label in COLUMNS) + " |"
    sep = "|---|---|" + "---|" * len(COLUMNS)
    body = [
        f"| {name} | {s['n_trajectories']} | "
        + " | ".join(_fmt(s[key]) for key, _ in COLUMNS)
        + " |"
        for name, s in rows.items()
    ]
    return "\n".join([head, sep, *body])


def to_markdown(report: dict[str, Any]) -> str:
    m = report["meta"]
    o = report["overall"]
    lines = [
        f"# Eval report: {m.get('run_name', '')}",
        "",
        f"- Agent models: {', '.join(m.get('models', []))}",
        f"- Judge: {m.get('judge_model', 'not run')} (prompt {m.get('judge_prompt_version', 'n/a')})",
        f"- Trajectories: {o['n_trajectories']}, tasks: {m.get('n_tasks', '?')}",
        f"- Tasks pending judge: {o['n_pending_judge']}",
        "",
        "## Overall",
        _table({"all": o}),
        "",
        "## By model",
        _table(report["by_model"]),
        "",
        "## By category",
        _table(report["by_category"]),
        "",
        f"Argument checks evaluated: {o['n_argument_checks']}. "
        f"Share of tool calls rejected by a server: {_fmt(o['error_call_rate'])}. "
        f"Runs ended by a provider error: {_fmt(o['agent_error_rate'])}.",
        "",
        "## Failures",
    ]
    for f in report["failures"]:
        why = "; ".join(f["reasons"]) or "; ".join(f["judge"].values()) or "judge failed"
        lines.append(f"- `{f['task_id']}` ({f['model']}): {why}")
    if not report["failures"]:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def write_report(report: dict, out_dir: Path) -> None:
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(to_markdown(report), encoding="utf-8")


def compare(a: dict, b: dict) -> str:
    """Markdown table of overall metric deltas between two summary.json reports."""
    keys = [
        "tool_selection_f1",
        "argument_accuracy",
        "task_success_rate",
        "rule_success_rate",
        "mean_steps",
        "step_efficiency",
        "error_call_rate",
    ]
    rows = ["| Metric | A | B | Delta |", "|---|---|---|---|"]
    for k in keys:
        va, vb = a["overall"].get(k), b["overall"].get(k)
        delta = "n/a" if va is None or vb is None else f"{vb - va:+.3f}"
        rows.append(f"| {k} | {_fmt(va)} | {_fmt(vb)} | {delta} |")
    return "\n".join(rows)
