import numpy as np
import pytest
from fastapi.testclient import TestClient

from rag.agent import AgentConfig, RagAgent
from rag.api.main import create_app
from rag.cache import SemanticCache

from .test_generate_agent import FakeLLM, FakeRetriever, hit


def vec_for(text: str) -> np.ndarray:
    """Tiny deterministic 'embedding': questions containing 'json' are close together."""
    v = np.array(
        [1.0, 0.05 * len(text) % 1, 0.0] if "json" in text else [0.0, 0.0, 1.0], dtype=np.float32
    )
    return v / np.linalg.norm(v)


def client(replies, results, **kw):
    llm = FakeLLM(replies=list(replies), calls=[])
    retr = FakeRetriever(*results)
    agent = RagAgent(retr, llm, AgentConfig(min_score=0.0))
    app = create_app(agent=agent, cache=SemanticCache(threshold=0.9, dim=3), embed=vec_for, **kw)
    return TestClient(app), retr, llm


def test_health_and_validation():
    with client([], [])[0] as c:
        assert c.get("/health").json()["status"] == "ok"
        assert c.post("/query", json={"question": "hi"}).status_code == 422
        assert c.post("/query", json={"question": "x" * 1001}).status_code == 422
        assert c.post("/query", json={}).status_code == 422


def test_query_returns_answer_with_only_cited_chunks():
    with client(["Use sort_keys [2]."], [[hit(1, 5.0), hit(2, 3.0)]])[0] as c:
        r = c.post("/query", json={"question": "how to sort json keys"})
        assert r.status_code == 200
        body = r.json()
        assert body["answer"] == "Use sort_keys [2]." and not body["declined"]
        assert [x["n"] for x in body["citations"]] == [2]
        assert body["citations"][0]["doc_id"] == "library/m2"
        assert body["retrieval_mode"] == "hybrid" and body["cache_hit"] is False
        assert body["latency_ms"] > 0


def test_second_similar_query_is_served_from_cache_without_retrieval_or_llm():
    cl, retr, llm = client(["First answer [1]."], [[hit(1, 5.0)]])
    with cl as c:
        first = c.post("/query", json={"question": "how to sort json keys"}).json()
        second = c.post("/query", json={"question": "sort the keys in json please"}).json()
        assert second["cache_hit"] is True and second["answer"] == first["answer"]
        assert second["cache_similarity"] >= 0.9
        assert len(retr.queries) == 1 and len(llm.calls) == 1
        m = c.get("/metrics").json()
        assert m["requests"] == 2 and m["cache_entries"] == 1 and m["cache_hit_rate"] == 0.5


def test_use_cache_false_bypasses_the_cache():
    cl, retr, _ = client(["A [1].", "B [1]."], [[hit(1, 5.0)], [hit(1, 5.0)]])
    with cl as c:
        c.post("/query", json={"question": "how to sort json keys"})
        r = c.post("/query", json={"question": "how to sort json keys", "use_cache": False}).json()
        assert r["cache_hit"] is False and len(retr.queries) == 2


def test_declined_answers_are_flagged_and_counted():
    with client(["r1", "r2"], [[hit(1, -9.0)], [hit(1, -9.0)], [hit(1, -9.0)]])[0] as c:
        r = c.post("/query", json={"question": "how do I use pandas"}).json()
        assert r["declined"] is True and r["citations"] == []
        assert c.get("/metrics").json()["declined"] == 1


def test_backend_failure_becomes_502_and_server_keeps_working():
    class Boom:
        cfg = AgentConfig()
        llm = FakeLLM(replies=[], calls=[])

        def run(self, q):
            raise RuntimeError("qdrant down")

    app = create_app(agent=Boom(), cache=SemanticCache(dim=3), embed=vec_for)
    with TestClient(app) as c:
        r = c.post("/query", json={"question": "anything here"})
        assert r.status_code == 502 and "qdrant down" in r.json()["detail"]
        assert c.get("/metrics").json()["errors"] == 1
        assert c.get("/health").status_code == 200


@pytest.mark.parametrize("path", ["/health", "/metrics"])
def test_get_endpoints_work_before_any_query(path):
    with client([], [])[0] as c:
        assert c.get(path).status_code == 200
