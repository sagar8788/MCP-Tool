import numpy as np
import pytest
from evals.gen_metrics import (
    answer_relevance_score,
    cited_relevance,
    context_precision,
    evidence_found,
    faithfulness_score,
    judge_faithfulness,
    judge_relevance,
    parse_claims,
    parse_claims_v2,
    parse_json_object,
    parse_questions,
    split_sentences,
)
from evals.metrics import Span

from .test_generate_agent import FakeLLM

G = [Span("d1", 100, 200)]


def s(doc, a=0, b=10):
    return Span(doc, a, b)


def test_context_precision_rewards_relevant_passages_ranked_first():
    hit = Span("d1", 150, 160)
    assert context_precision([hit, s("x"), s("y")], G) == 1.0
    assert context_precision([s("x"), hit, s("y")], G) == pytest.approx(0.5)
    assert context_precision([s("x"), s("y")], G) == 0.0
    # relevant at ranks 1 and 3: precision@1 = 1, precision@3 = 2/3, mean = 5/6
    assert context_precision([hit, s("x"), Span("d1", 120, 130)], G) == pytest.approx(
        (1 + 2 / 3) / 2
    )


def test_context_precision_is_none_without_gold_and_handles_empty_retrieval():
    assert context_precision([s("x")], []) is None
    assert context_precision([], G) == 0.0


def test_cited_relevance():
    hits = [Span("d1", 150, 160), s("x"), s("y")]
    assert cited_relevance(hits, [1], G) == 1.0
    assert cited_relevance(hits, [1, 2], G) == 0.5
    assert cited_relevance(hits, [9], G) is None  # citation out of range
    assert cited_relevance(hits, [], G) is None
    assert cited_relevance(hits, [1], []) is None


def test_parse_json_object_tolerates_prose_fences_and_nesting():
    assert parse_json_object('Sure! ```json\n{"a": {"b": 1}}\n``` done') == {"a": {"b": 1}}
    assert parse_json_object("no json") is None
    assert parse_json_object('{"broken": ') is None
    assert parse_json_object('{bad} then {"ok": true}') == {"ok": True}


def test_parse_claims_and_score():
    text = '{"claims": [{"claim": "a", "supported": true}, {"claim": "b", "supported": false}, {"claim": "c"}]}'
    claims = parse_claims(text)
    assert [c["supported"] for c in claims] == [
        True,
        False,
    ]  # the claim without a verdict is dropped
    assert faithfulness_score(claims) == 0.5
    assert faithfulness_score([]) is None
    assert parse_claims('{"claims": "nope"}') is None


def test_parse_questions_filters_junk():
    assert parse_questions('{"questions": ["What does X do?", "", 5, "ok"]}') == ["What does X do?"]
    assert parse_questions('{"questions": []}') is None


def test_answer_relevance_is_mean_cosine():
    q = np.array([1.0, 0.0])
    gen = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert answer_relevance_score(q, gen) == pytest.approx(0.5)


def test_judge_faithfulness_retries_once_then_reports_unparseable():
    good = '{"claims": [{"claim": "x", "supported": true}]}'
    llm = FakeLLM(replies=["garbage", good], calls=[])
    r = judge_faithfulness(llm, "q", "answer", ["passage"], version="v1")
    assert r["status"] == "ok" and r["score"] == 1.0 and len(llm.calls) == 2
    bad = judge_faithfulness(FakeLLM(replies=["x", "y"], calls=[]), "q", "a", ["p"], version="v1")
    assert bad["status"] == "unparseable" and bad["score"] is None


def test_judge_relevance_uses_embedder():
    llm = FakeLLM(
        replies=['{"questions": ["What does sort_keys do?", "How to order json keys?"]}'], calls=[]
    )
    embed = lambda texts: np.array([[1.0, 0.0]] * len(texts))  # noqa: E731
    r = judge_relevance(llm, embed, "How do I sort keys?", "answer")
    assert r["status"] == "ok" and r["score"] == pytest.approx(1.0)


PASSAGE = 'random.SystemRandom uses the "os.urandom()" function for generating random numbers. The seed() method has no effect and is ignored.'


def test_evidence_found_accepts_verbatim_and_near_verbatim_quotes():
    assert evidence_found("The seed() method has no effect and is ignored.", [PASSAGE])
    assert evidence_found(
        "uses the os.urandom() function for generating random numbers", [PASSAGE]
    )  # quotes dropped
    assert evidence_found(
        "The  seed() method has no efect and is ignored", [PASSAGE]
    )  # small copy error


def test_evidence_found_rejects_empty_short_and_invented_quotes():
    assert not evidence_found("", [PASSAGE])
    assert not evidence_found("ignored", [PASSAGE])  # too short to be evidence
    assert not evidence_found("On Windows this requires administrator rights.", [PASSAGE])


def test_parse_claims_v2_marks_support_from_verified_evidence():
    text = (
        '{"claims": [{"claim": "seed is ignored", "evidence": "The seed() method has no effect and is ignored."},'
        ' {"claim": "needs admin", "evidence": "On Windows this requires administrator rights."},'
        ' {"claim": "no quote", "evidence": ""}]}'
    )
    claims = parse_claims_v2(text, [PASSAGE])
    assert [c["supported"] for c in claims] == [True, False, False]


def test_judge_faithfulness_v2_scores_from_verified_quotes():
    reply = '{"claims": [{"claim": "a", "evidence": "The seed() method has no effect and is ignored."}]}'
    r = judge_faithfulness(FakeLLM(replies=[reply], calls=[]), "q", "a", [PASSAGE], version="v2")
    assert r["version"] == "v2" and r["score"] == 1.0


def test_evidence_found_rejects_fabrications_that_share_words_with_a_real_sentence():
    assert not evidence_found("The seed() method has an effect and is required.", [PASSAGE])
    assert not evidence_found(
        "random.SystemRandom uses the os.urandom() function for generating secure keys.", [PASSAGE]
    )
    assert not evidence_found("The seed() method is thread-safe and releases the GIL.", [PASSAGE])


ANSWER = (
    "`random.SystemRandom` uses `os.urandom()` to get random numbers [1]. "
    "Its seed() method has no effect and is ignored [1]. "
    "On Windows this requires administrator rights."
)


def test_split_sentences_strips_citations_and_keeps_every_sentence():
    s = split_sentences(ANSWER)
    assert len(s) == 3 and "[1]" not in s[0]
    assert s[2] == "On Windows this requires administrator rights."
    assert split_sentences("```\ncode only\n```") == []


def test_v3_counts_a_sentence_the_judge_left_out_as_unsupported():
    # The judge only answers for sentences 1 and 2, the way v1/v2 judges dropped planted claims.
    reply = (
        '{"1": "random.SystemRandom uses the \\"os.urandom()\\" function for generating random numbers.",'
        ' "2": "The seed() method has no effect and is ignored."}'
    )
    r = judge_faithfulness(FakeLLM(replies=[reply], calls=[]), "q", ANSWER, [PASSAGE])
    assert r["version"] == "v3"
    assert [c["supported"] for c in r["claims"]] == [True, True, False]
    assert r["score"] == pytest.approx(2 / 3)


def test_v3_answer_without_checkable_sentences_needs_no_judge_call():
    llm = FakeLLM(replies=[], calls=[])
    r = judge_faithfulness(llm, "q", "Yes.", [PASSAGE])
    assert r["score"] is None and r["status"] == "ok" and llm.calls == []
