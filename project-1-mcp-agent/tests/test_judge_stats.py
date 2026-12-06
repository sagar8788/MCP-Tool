import pytest
from evals.judge.judge import build_messages, judge_rubric, parse_verdict
from evals.labeling.label_cli import split_of
from evals.schema import load_tasks
from evals.stats import accuracy, cohen_kappa, confusion
from langchain_core.messages import AIMessage

from mcp_agent.trajectory import Step, Trajectory

from .fakes import ScriptedLLM


def test_parse_verdict_variants():
    assert parse_verdict('{"verdict": "pass", "reason": "ok"}')["verdict"] == "pass"
    assert parse_verdict('Sure! {"verdict": "FAIL", "reason": "bad"} done')["verdict"] == "fail"
    broken = parse_verdict('{"verdict": "pass", "reason": "names the conflict (implied)}')
    assert broken["verdict"] == "pass" and broken["reason"].startswith("names the conflict")
    assert parse_verdict("no json here")["verdict"] == "error"
    assert parse_verdict('{"verdict": "maybe"}')["verdict"] == "error"


def test_kappa_known_values():
    h = ["pass", "pass", "fail", "fail"]
    assert cohen_kappa(h, h) == 1.0
    assert cohen_kappa(h, ["fail", "fail", "pass", "pass"]) == -1.0
    # po = 0.75, pe = 0.5 -> kappa 0.5
    assert cohen_kappa(h, ["pass", "pass", "fail", "pass"]) == pytest.approx(0.5)
    assert cohen_kappa([], []) is None


def test_accuracy_and_confusion_count_errors():
    h, j = ["pass", "fail", "fail"], ["pass", "error", "pass"]
    assert accuracy(h, j) == pytest.approx(1 / 3)
    assert confusion(h, j) == {
        "pass": {"pass": 1, "fail": 0, "error": 0},
        "fail": {"pass": 1, "fail": 0, "error": 1},
    }


def test_split_is_deterministic_and_balanced():
    keys = [f"run__{i}.json" for i in range(200)]
    splits = [split_of(k) for k in keys]
    assert splits == [split_of(k) for k in keys]
    assert 70 < splits.count("dev") < 130


async def test_judge_rubric_with_scripted_llm_and_prompt_content():
    task = next(t for t in load_tasks() if t.id == "am-sam-lee-note")
    traj = Trajectory(
        task_id=task.id,
        prompt=task.prompt,
        model="m",
        steps=[Step(tool="search_contacts", args={"query": "Sam Lee"}, result="[...]")],
        n_steps=1,
        final_answer="Which Sam Lee: Initech or Hooli?",
    )
    text = build_messages("clarification", task, traj)[1].content
    assert "Which Sam Lee" in text and "search_contacts" in text and "none" in text.lower()
    llm = ScriptedLLM(
        script=[
            AIMessage(content="garbage"),
            AIMessage(content='{"verdict":"pass","reason":"asks"}'),
        ]
    )
    res = await judge_rubric(llm, "clarification", task, traj)  # first reply unparseable -> retry
    assert res["verdict"] == "pass" and res["rubric"] == "clarification"
