"""Agentic RAG loop (LangGraph): retrieve -> grade -> [rewrite -> retrieve]* -> generate.

The grader is deliberately cheap: it compares one retrieval signal (by default the cosine
similarity of the best dense match) with ``min_score``. Below it the context is judged insufficient and the query is rewritten by the
LLM. After ``max_retries`` rewrites the agent declines without calling the answer LLM, which
saves tokens and stops it from inventing an answer on unanswerable questions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from .generate import DECLINE, Answer, generate
from .retrieval.hybrid import Retriever
from .retrieval.types import Hit

REWRITE_PROMPT = """The search over the Python documentation returned weak results for this question.
Rewrite it as a short keyword-style search query that names the specific Python modules, functions or concepts involved.
Keep the meaning. Do not answer the question.

Question: {question}
Previous query: {query}

Reply with the new query only, on one line."""


@dataclass
class AgentConfig:
    mode: str = "hybrid"
    top_k: int = 5
    top_n: int = 50
    # The grader looks at one signal from the search: "dense_top" (cosine similarity, default) or
    # "rerank_top" (cross-encoder score, needs mode hybrid_rerank). "none" disables the check.
    gate: str = "dense_top"
    # 0.757 was chosen on the dev half of the questions (evals/decline_calibration.py).
    min_score: float = 0.757
    max_retries: int = 2


@dataclass
class AgentResult:
    answer: Answer
    hits: list[Hit]
    queries: list[str]
    attempts: int
    best_score: float
    timings_ms: dict[str, float] = field(default_factory=dict)
    llm_calls: int = 0


class State(TypedDict, total=False):
    question: str
    query: str
    queries: list[str]
    hits: list[Hit]
    best_score: float
    sufficient: bool
    has_signal: bool
    attempts: int
    answer: Answer
    timings: dict[str, float]
    llm_calls: int


class RagAgent:
    def __init__(self, retriever: Retriever, llm: BaseChatModel, config: AgentConfig | None = None):
        self.retriever, self.llm, self.cfg = retriever, llm, config or AgentConfig()
        self.graph = self._build()

    # nodes
    def _retrieve(self, s: State) -> dict:
        t0 = time.perf_counter()
        res = self.retriever.search(s["query"], self.cfg.mode, self.cfg.top_k, self.cfg.top_n)
        timings = dict(s.get("timings", {}))
        timings["retrieve_ms"] = timings.get("retrieve_ms", 0.0) + (time.perf_counter() - t0) * 1000
        return {
            "hits": res.hits,
            "best_score": res.signals.get(
                self.cfg.gate, res.hits[0].score if res.hits else float("-inf")
            ),
            "has_signal": self.cfg.gate in res.signals,
            "attempts": s.get("attempts", 0) + 1,
            "timings": timings,
        }

    def _grade(self, s: State) -> dict:
        if not s["hits"]:
            return {"sufficient": False}
        # No gate, or the chosen mode does not produce that signal (for example bm25 has no
        # cosine similarity): answer whenever there are hits.
        if self.cfg.gate == "none" or not s.get("has_signal", False):
            return {"sufficient": True}
        return {"sufficient": s["best_score"] >= self.cfg.min_score}

    def _rewrite(self, s: State) -> dict:
        out = self.llm.invoke(REWRITE_PROMPT.format(question=s["question"], query=s["query"]))
        text = out.content if isinstance(out.content, str) else str(out.content)
        new = (
            " ".join(text.strip().splitlines()[0].split()).strip("\"'")
            if text.strip()
            else s["query"]
        )
        return {
            "query": new or s["query"],
            "queries": [*s["queries"], new],
            "llm_calls": s.get("llm_calls", 0) + 1,
        }

    def _generate(self, s: State) -> dict:
        t0 = time.perf_counter()
        ans = generate(self.llm, s["question"], s["hits"])
        timings = dict(s.get("timings", {}))
        timings["generate_ms"] = (time.perf_counter() - t0) * 1000
        return {"answer": ans, "timings": timings, "llm_calls": s.get("llm_calls", 0) + 1}

    def _decline(self, s: State) -> dict:
        return {"answer": Answer(DECLINE, [], True)}

    def _route(self, s: State) -> str:
        if s["sufficient"]:
            return "generate"
        return "rewrite" if s["attempts"] <= self.cfg.max_retries else "decline"

    def _build(self):
        g = StateGraph(State)
        g.add_node("retrieve", self._retrieve)
        g.add_node("grade", self._grade)
        g.add_node("rewrite", self._rewrite)
        g.add_node("generate", self._generate)
        g.add_node("decline", self._decline)
        g.add_edge(START, "retrieve")
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges("grade", self._route, ["generate", "rewrite", "decline"])
        g.add_edge("rewrite", "retrieve")
        g.add_edge("generate", END)
        g.add_edge("decline", END)
        return g.compile()

    def run(self, question: str) -> AgentResult:
        init: dict[str, Any] = {
            "question": question,
            "query": question,
            "queries": [question],
            "attempts": 0,
            "timings": {},
            "llm_calls": 0,
        }
        out = self.graph.invoke(init)
        return AgentResult(
            answer=out["answer"],
            hits=out["hits"],
            queries=out["queries"],
            attempts=out["attempts"],
            best_score=out["best_score"],
            timings_ms=out["timings"],
            llm_calls=out["llm_calls"],
        )
