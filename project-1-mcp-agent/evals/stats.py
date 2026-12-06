"""Small agreement statistics for judge calibration."""

from __future__ import annotations

from collections import Counter


def confusion(
    human: list[str], judge: list[str], labels: tuple[str, ...] = ("pass", "fail")
) -> dict:
    """Counts as {human_label: {judge_label: n}}. Judge outputs outside ``labels`` go to 'error'."""
    cols = [*labels, "error"]
    table = {h: {j: 0 for j in cols} for h in labels}
    for h, j in zip(human, judge, strict=True):
        table[h][j if j in labels else "error"] += 1
    return table


def accuracy(human: list[str], judge: list[str]) -> float | None:
    if not human:
        return None
    return sum(h == j for h, j in zip(human, judge, strict=True)) / len(human)


def cohen_kappa(human: list[str], judge: list[str]) -> float | None:
    """Cohen's kappa. Judge 'error' counts as its own category (so it always disagrees)."""
    n = len(human)
    if n == 0:
        return None
    po = sum(h == j for h, j in zip(human, judge, strict=True)) / n
    ch, cj = Counter(human), Counter(judge)
    pe = sum(ch[k] * cj.get(k, 0) for k in ch) / (n * n)
    if pe == 1:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)


def interpret_kappa(k: float | None) -> str:
    if k is None:
        return "n/a"
    if k < 0.2:
        return "slight"
    if k < 0.4:
        return "fair"
    if k < 0.6:
        return "moderate"
    if k < 0.8:
        return "substantial"
    return "almost perfect"
