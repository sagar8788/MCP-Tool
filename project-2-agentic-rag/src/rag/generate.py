"""Answer generation from retrieved chunks, with numbered citations and an explicit decline."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel

from .retrieval.types import Hit

DECLINE = "I don't know based on the provided documentation."

SYSTEM = f"""You answer questions about Python using ONLY the numbered context passages given by the user.

Rules:
- Use only facts stated in the passages. Do not add outside knowledge.
- Cite the passages you used with their numbers in square brackets, like [1] or [2][3], right after the claim.
- Be concise: a direct answer in a few sentences. Include a short code line only if the passages contain it.
- If the passages do not contain the answer, reply with exactly: {DECLINE}"""


@dataclass
class Answer:
    text: str
    cited: list[int] = field(default_factory=list)  # 1-based passage numbers actually cited
    declined: bool = False


def build_context(hits: list[Hit], max_chars: int = 1800) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        where = f"{h.doc_id} > {h.section}" if h.section else h.doc_id
        parts.append(f"[{i}] ({where})\n{h.text[:max_chars]}")
    return "\n\n".join(parts)


# Some models cite as 【3†L7-L9】 or 【3】 (tool-call citation styles) instead of [3].
ALT_CITATION = re.compile(r"【\s*(\d+)\s*(?:†[^】]*)?】|\[\s*(\d+)\s*†[^\]]*\]")


def clean_text(text: str) -> str:
    """Normalise model output: NFKC (folds narrow no-break spaces), plain dashes, [n] citations."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    text = ALT_CITATION.sub(lambda m: f"[{m.group(1) or m.group(2)}]", text)
    return text.strip()


def parse_citations(text: str, n_passages: int) -> list[int]:
    nums = {
        int(m)
        for grp in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text)
        for m in re.split(r"\s*,\s*", grp)
    }
    return sorted(n for n in nums if 1 <= n <= n_passages)


def is_decline(text: str) -> bool:
    return text.strip().lower().startswith(DECLINE.lower()[:30])


def generate(llm: BaseChatModel, question: str, hits: list[Hit]) -> Answer:
    if not hits:
        return Answer(DECLINE, [], True)
    user = f"Context passages:\n\n{build_context(hits)}\n\nQuestion: {question}"
    out = llm.invoke([("system", SYSTEM), ("human", user)])
    content = (
        out.content
        if isinstance(out.content, str)
        else "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in out.content)
    )
    text = clean_text(content)
    declined = is_decline(text)
    return Answer(text, [] if declined else parse_citations(text, len(hits)), declined)
