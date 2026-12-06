"""RAGAS-style answer-quality metrics.

Rule-based (no LLM): context precision from gold spans, citation checks, decline accuracy.
Judge-based (local Ollama model): faithfulness (are the answer's claims supported by the
retrieved passages?) and answer relevance (does the answer address the question?).

The definitions follow RAGAS but are implemented here so that every prompt, parser and formula is
visible and testable, and so that no extra service is needed.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from difflib import SequenceMatcher
from typing import Any

import numpy as np

from .metrics import Span, overlaps

# ----------------------------------------------------------------------------- rule-based


def context_precision(hits: Sequence[Span], gold: Sequence[Span]) -> float | None:
    """Rank-weighted precision of the retrieved passages (average precision, as in RAGAS).

    A passage is relevant if it overlaps a gold span. The score is the mean of precision@i over
    the ranks i that hold a relevant passage, so relevant passages ranked higher score more.
    Returns None when there are no gold spans (unanswerable questions) and 0.0 when nothing
    retrieved is relevant.
    """
    if not gold:
        return None
    rel = [any(overlaps(h, g) for g in gold) for h in hits]
    if not any(rel):
        return 0.0
    precisions, seen = [], 0
    for i, r in enumerate(rel, start=1):
        if r:
            seen += 1
            precisions.append(seen / i)
    return sum(precisions) / len(precisions)


def cited_relevance(
    hits: Sequence[Span], cited: Sequence[int], gold: Sequence[Span]
) -> float | None:
    """Share of the cited passages that overlap a gold span (1-based citation numbers)."""
    if not gold or not cited:
        return None
    chosen = [hits[n - 1] for n in cited if 1 <= n <= len(hits)]
    if not chosen:
        return None
    return sum(any(overlaps(h, g) for g in gold) for h in chosen) / len(chosen)


# ----------------------------------------------------------------------------- judge prompts

FAITHFULNESS_PROMPT = """You check whether an answer is supported by the passages it was written from.

Passages:
{context}

Question: {question}

Answer:
\"\"\"{answer}\"\"\"

Task: list each separate factual claim made in the answer. For each claim, say whether it is
supported, meaning it is stated in or directly follows from the passages above. A claim that
adds outside knowledge, even if true, is NOT supported. Ignore citation markers like [1].

Reply with JSON only:
{{"claims": [{{"claim": "short restatement", "supported": true}}]}}"""

# v2: the judge must quote its evidence, and code checks that the quote is really in the
# passages. v1 (above) trusted the judge's own true/false and caught only 4 of 11 planted
# false claims (evals/judge_check.py).
FAITHFULNESS_PROMPT_V2 = """You check whether an answer is supported by the passages it was written from.

Passages:
{context}

Question: {question}

Answer:
\"\"\"{answer}\"\"\"

Task: list each separate factual claim in the answer. For each claim, copy the sentence from the
passages that states it, word for word, into "evidence". If no passage states the claim, set
"evidence" to "". Do not use outside knowledge. Do not paraphrase the evidence. Ignore citation
markers like [1].

Reply with JSON only:
{{"claims": [{{"claim": "short restatement", "evidence": "exact sentence copied from a passage"}}]}}"""

# v3: code splits the answer into sentences, so the judge cannot drop a claim. In v1 and v2 the
# judge chose the claims itself and silently left planted false sentences out of its list.
FAITHFULNESS_PROMPT_V3 = """You check whether each numbered sentence of an answer is supported by the passages.

Passages:
{context}

Sentences:
{sentences}

For EVERY sentence number, copy the sentence from the passages that states the same fact, word for
word. If no passage states it, use "". Do not use outside knowledge and do not paraphrase.

Reply with JSON only, one entry per sentence number:
{{"1": "exact sentence copied from a passage", "2": ""}}"""

CITATION_MARK = re.compile(r"\[\d+\]")


def split_sentences(answer: str, min_chars: int = 20) -> list[str]:
    """Split an answer into sentences to check. Code blocks and tiny fragments are skipped."""
    text = re.sub(r"```.*?```", " ", answer, flags=re.S)
    text = CITATION_MARK.sub("", text).replace("**", "")
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z`\"'(*-])|\n+", text)
    return [p.strip(" -*") for p in parts if len(p.strip(" -*")) >= min_chars]


def parse_sentence_evidence(
    text: str, sentences: Sequence[str], passages: Sequence[str]
) -> list[dict[str, Any]] | None:
    """A sentence is supported only if the judge quoted evidence for it that really is in the passages.

    A sentence the judge left out of its reply counts as unsupported.
    """
    obj = parse_json_object(text)
    if obj is None:
        return None
    out = []
    for i, s in enumerate(sentences, 1):
        ev = obj.get(str(i))
        ev = ev if isinstance(ev, str) else ""
        out.append(
            {"claim": s[:300], "evidence": ev[:400], "supported": evidence_found(ev, passages)}
        )
    return out


RELEVANCE_PROMPT = """Here is an answer. Write {n} different questions that this answer would be a direct and complete answer to.

Answer:
\"\"\"{answer}\"\"\"

Reply with JSON only: {{"questions": ["...", "...", "..."]}}"""


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Pull the first JSON object out of a model reply, tolerating prose and code fences."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            depth += text[i] == "{"
            depth -= text[i] == "}"
            if depth == 0:
                try:
                    obj = json.loads(text[start : i + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    break
        start = text.find("{", start + 1)
    return None


def parse_claims(text: str) -> list[dict[str, Any]] | None:
    obj = parse_json_object(text)
    if not obj or not isinstance(obj.get("claims"), list):
        return None
    claims = []
    for c in obj["claims"]:
        if isinstance(c, dict) and isinstance(c.get("supported"), bool):
            claims.append({"claim": str(c.get("claim", ""))[:300], "supported": c["supported"]})
    return claims


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[\"'`*\u201c\u201d\u2018\u2019]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def evidence_found(
    evidence: str, passages: Sequence[str], min_chars: int = 12, min_ratio: float = 0.85
) -> bool:
    """True when the quoted evidence really occurs in the passages (allowing small copy errors)."""
    q = _norm(evidence)
    if len(q) < min_chars:
        return False
    hay = _norm(" ".join(passages))
    if q in hay:
        return True

    # Word level, not character level: matching scattered characters accepts invented sentences
    # that merely share a prefix with a real one. Align the quote's words on the passage's words
    # and require that most of them match in order. One typo or dropped word still passes.
    def words(s: str) -> list[str]:
        return [w.rstrip(".,;:!?") for w in s.split() if w.rstrip(".,;:!?")]

    qw, hw = words(q), words(hay)
    if not qw:
        return False
    sm = SequenceMatcher(None, hw, qw, autojunk=False)
    m = sm.find_longest_match(0, len(hw), 0, len(qw))
    if m.size == 0:
        return False
    start = max(0, m.a - m.b - 2)
    window = hw[start : m.a - m.b + len(qw) + 2]
    matched = sum(
        b.size for b in SequenceMatcher(None, window, qw, autojunk=False).get_matching_blocks()
    )
    return matched / len(qw) >= min_ratio


def parse_claims_v2(text: str, passages: Sequence[str]) -> list[dict[str, Any]] | None:
    obj = parse_json_object(text)
    if not obj or not isinstance(obj.get("claims"), list):
        return None
    out = []
    for c in obj["claims"]:
        if isinstance(c, dict) and isinstance(c.get("claim"), str):
            ev = c.get("evidence") if isinstance(c.get("evidence"), str) else ""
            out.append(
                {
                    "claim": c["claim"][:300],
                    "evidence": ev[:400],
                    "supported": evidence_found(ev, passages),
                }
            )
    return out


def faithfulness_score(claims: list[dict[str, Any]]) -> float | None:
    """Fraction of claims that are supported. None when the answer made no claims."""
    if not claims:
        return None
    return sum(c["supported"] for c in claims) / len(claims)


def parse_questions(text: str) -> list[str] | None:
    obj = parse_json_object(text)
    if not obj or not isinstance(obj.get("questions"), list):
        return None
    qs = [q.strip() for q in obj["questions"] if isinstance(q, str) and len(q.strip()) > 8]
    return qs or None


def answer_relevance_score(question_vec: np.ndarray, generated_vecs: np.ndarray) -> float:
    """Mean cosine similarity between the original question and the questions the answer implies.

    Vectors must be L2-normalised.
    """
    return float(np.mean(generated_vecs @ question_vec))


def build_context(passages: Sequence[str], max_chars: int = 1800) -> str:
    return "\n\n".join(f"[{i}] {p[:max_chars]}" for i, p in enumerate(passages, 1))


def judge_faithfulness(
    llm, question: str, answer: str, passages: Sequence[str], version: str = "v3"
) -> dict[str, Any]:
    """One judge call. Retries once on unparseable output. Returns claims, score and status.

    v3 (default): code splits the answer into sentences and the judge must quote evidence for
    each one; quotes are verified in code. v2: the judge picks claims and quotes evidence.
    v1: the judge picks claims and says true/false itself.
    """
    sentences: list[str] = []
    if version == "v3":
        sentences = split_sentences(answer)
        if not sentences:
            return {"claims": [], "score": None, "status": "ok", "version": version}
        numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(sentences, 1))
        prompt = FAITHFULNESS_PROMPT_V3.format(context=build_context(passages), sentences=numbered)
    else:
        template = FAITHFULNESS_PROMPT_V2 if version == "v2" else FAITHFULNESS_PROMPT
        prompt = template.format(context=build_context(passages), question=question, answer=answer)
    for _ in range(2):
        try:
            text = llm.invoke(prompt).content
        except Exception as exc:  # timeout or server error: record it, do not stop the run
            return {"claims": [], "score": None, "status": f"error: {type(exc).__name__}"}
        raw = text if isinstance(text, str) else str(text)
        if version == "v3":
            claims = parse_sentence_evidence(raw, sentences, passages)
        elif version == "v2":
            claims = parse_claims_v2(raw, passages)
        else:
            claims = parse_claims(raw)
        if claims is not None:
            return {
                "claims": claims,
                "score": faithfulness_score(claims),
                "status": "ok",
                "version": version,
            }
    return {"claims": [], "score": None, "status": "unparseable", "version": version}


def judge_relevance(llm, embed, question: str, answer: str, n: int = 3) -> dict[str, Any]:
    """``embed`` maps a list of texts to L2-normalised vectors."""
    for _ in range(2):
        try:
            text = llm.invoke(RELEVANCE_PROMPT.format(answer=answer, n=n)).content
        except Exception as exc:
            return {"questions": [], "score": None, "status": f"error: {type(exc).__name__}"}
        qs = parse_questions(text if isinstance(text, str) else str(text))
        if qs:
            vecs = embed([question, *qs])
            return {
                "questions": qs,
                "score": answer_relevance_score(vecs[0], vecs[1:]),
                "status": "ok",
            }
    return {"questions": [], "score": None, "status": "unparseable"}
