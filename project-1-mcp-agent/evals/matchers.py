"""Value matchers used by argument checks and state assertions.

An expected value is either a literal or a one-key operator dict:
  {contains: "x"}  substring (case-insensitive) or list membership
  {includes: "x"}  alias of contains
  {regex: "..."}   re.search on the string form
  {in: [a, b]}     actual equals one of the options
  {gte: n, lte: m} numeric range (either bound optional)
  {all: ["a","b"]} every item is contained
  {any: ["a","b"]} at least one item is contained
Literals compare case-insensitively for strings, numerically for numbers, and as
order-insensitive sets for lists.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any


def _norm(v: Any) -> Any:
    return v.strip().casefold() if isinstance(v, str) else v


def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.strip())
        except ValueError:
            return None
    return None


def _contains(actual: Any, item: Any) -> bool:
    if isinstance(actual, (list, tuple)):
        return _norm(item) in [_norm(a) for a in actual]
    return _norm(str(item)) in _norm(str(actual)) if actual is not None else False


def match_value(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        for op, arg in expected.items():
            if op in ("contains", "includes"):
                ok = _contains(actual, arg)
            elif op == "all":
                ok = all(_contains(actual, a) for a in arg)
            elif op == "any":
                ok = any(_contains(actual, a) for a in arg)
            elif op == "regex":
                ok = actual is not None and re.search(arg, str(actual), re.IGNORECASE) is not None
            elif op == "in":
                ok = any(match_value(actual, a) for a in arg)
            elif op in ("gte", "lte"):
                n = _num(actual)
                ok = n is not None and (n >= arg if op == "gte" else n <= arg)
            else:
                raise ValueError(f"Unknown matcher operator {op!r}")
            if not ok:
                return False
        return True
    if isinstance(expected, list):
        if not isinstance(actual, (list, tuple)):
            return False
        return sorted(map(str, map(_norm, actual))) == sorted(map(str, map(_norm, expected)))
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        n = _num(actual)
        return n is not None and n == float(expected)
    return _norm(actual) == _norm(expected)


def match_dict(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    """True when every expected key is present in ``actual`` and matches."""
    return all(k in actual and match_value(actual[k], v) for k, v in expected.items())


def normalize_text(s: str) -> str:
    """Lowercase and drop thousands separators and currency symbols for answer matching."""
    # NFKC turns narrow no-break spaces (U+202F) and non-breaking hyphens (U+2011), which
    # some models emit, into plain spaces and hyphens.
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", s)  # every dash variant becomes "-"
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s+%", "%", s)
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    return s.replace("$", "").casefold()
