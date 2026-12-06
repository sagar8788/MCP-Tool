from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from rag.agent import AgentConfig, RagAgent
from rag.generate import DECLINE, clean_text, generate, parse_citations
from rag.retrieval.types import Hit, SearchResult


def hit(i, score=1.0):
    return Hit(
        chunk_id=f"c{i}",
        doc_id=f"library/m{i}",
        title="t",
        section="s",
        text=f"text {i}",
        chunk_index=i,
        char_start=0,
        char_end=10,
        score=score,
    )


class FakeLLM(BaseChatModel):
    replies: list[str]
    calls: list = []
    model_name: str = "fake"

    @property
    def _llm_type(self):
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        self.calls.append(messages)
        text = self.replies.pop(0) if self.replies else "(none)"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


class FakeRetriever:
    """Returns the next preset list of hits for each search call."""

    def __init__(self, *results, emit_signals=True):
        self.results, self.queries, self.emit_signals = list(results), [], emit_signals

    def search(self, query, mode, top_k, top_n):
        self.queries.append(query)
        hits = self.results.pop(0) if self.results else []
        # The best hit's score doubles as the dense similarity signal the grader reads.
        signals = {"dense_top": hits[0].score} if hits and self.emit_signals else {}
        return SearchResult(hits=hits, mode=mode, timings_ms={"total_ms": 1.0}, signals=signals)


def test_parse_citations_handles_groups_and_ignores_out_of_range():
    assert parse_citations("A [1] and B [2][3] and C [1, 3] and D [9] and E [0]", 3) == [1, 2, 3]
    assert parse_citations("no citations", 3) == []


def test_generate_returns_citations_and_decline_flag():
    llm = FakeLLM(replies=["Use sort_keys=True [1].", DECLINE])
    a = generate(llm, "q", [hit(1), hit(2)])
    assert a.cited == [1] and not a.declined
    assert "Context passages" in llm.calls[0][1].content
    b = generate(llm, "q", [hit(1)])
    assert b.declined and b.cited == []


def test_generate_without_hits_declines_without_calling_llm():
    llm = FakeLLM(replies=[])
    assert generate(llm, "q", []).declined and llm.calls == []


def test_agent_answers_when_best_score_is_high_enough():
    llm = FakeLLM(replies=["Answer [1]."], calls=[])
    r = FakeRetriever([hit(1, 5.0), hit(2, 1.0)])
    res = RagAgent(r, llm, AgentConfig(min_score=0.0)).run("how?")
    assert res.answer.text == "Answer [1]." and res.attempts == 1 and res.llm_calls == 1
    assert res.queries == ["how?"] and res.best_score == 5.0


def test_agent_rewrites_then_answers():
    llm = FakeLLM(replies=["json sort_keys dumps", "Good answer [1]."], calls=[])
    r = FakeRetriever([hit(1, -6.0)], [hit(2, 4.0)])
    res = RagAgent(r, llm, AgentConfig(min_score=0.0)).run("how to order keys?")
    assert r.queries == ["how to order keys?", "json sort_keys dumps"]
    assert res.attempts == 2 and res.llm_calls == 2 and not res.answer.declined
    assert res.queries == ["how to order keys?", "json sort_keys dumps"]


def test_agent_declines_after_max_retries_without_calling_the_answer_llm():
    llm = FakeLLM(replies=["rewrite one", "rewrite two"], calls=[])
    r = FakeRetriever([hit(1, -9.0)], [hit(1, -9.0)], [hit(1, -9.0)])
    res = RagAgent(r, llm, AgentConfig(min_score=0.0, max_retries=2)).run("pandas groupby")
    assert res.answer.declined and res.answer.text == DECLINE
    assert res.attempts == 3 and res.llm_calls == 2  # two rewrites, no generate call


def test_modes_without_the_gate_signal_answer_whenever_there_are_hits():
    llm = FakeLLM(replies=["ok [1]"], calls=[])
    r = FakeRetriever([hit(1, 0.01)], emit_signals=False)  # for example bm25: no cosine similarity
    res = RagAgent(r, llm, AgentConfig(mode="bm25", min_score=100)).run("q")
    assert not res.answer.declined and res.attempts == 1


def test_gate_none_disables_the_check_but_empty_results_still_decline():
    llm = FakeLLM(replies=["ok [1]"], calls=[])
    res = RagAgent(
        FakeRetriever([hit(1, -50.0)]), llm, AgentConfig(gate="none", min_score=100)
    ).run("q")
    assert not res.answer.declined
    res = RagAgent(
        FakeRetriever([], [], []), FakeLLM(replies=["a", "b"], calls=[]), AgentConfig(gate="none")
    ).run("q")
    assert res.answer.declined


def test_default_config_uses_hybrid_and_the_calibrated_dense_threshold():
    cfg = AgentConfig()
    assert (cfg.mode, cfg.gate, cfg.min_score) == ("hybrid", "dense_top", 0.757)


def test_clean_text_folds_unicode_spaces_and_dashes_and_alt_citations():
    raw = "In Python\u202f3.11 the file uses UTF\u20118 \u3010 3\u2020L7-L9\u3011 and \u30102\u2020L1\u3011."
    out = clean_text(raw)
    assert out == "In Python 3.11 the file uses UTF-8 [3] and [2]."
    assert parse_citations(out, 3) == [2, 3]


def test_clean_text_keeps_code_indentation():
    assert clean_text("```\nif x:\n    return 1\n```") == "```\nif x:\n    return 1\n```"


def test_generate_captures_alt_style_citations():
    llm = FakeLLM(replies=["Use secrets.randbits(k) \u30102\u2020L9-L12\u3011."], calls=[])
    a = generate(llm, "q", [hit(1), hit(2)])
    assert a.cited == [2] and a.text.endswith("[2].")


def test_bare_lenticular_citations_are_parsed():
    out = clean_text(
        "Runs when no break occurs \u30101\u3011\u30102\u3011. Defaults to utf-8\u30105\u3011."
    )
    assert out == "Runs when no break occurs [1][2]. Defaults to utf-8[5]."
    assert parse_citations(out, 5) == [1, 2, 5]
