import pytest
from evals.matchers import match_dict, match_value, normalize_text
from evals.metrics import score_task
from evals.report import final_success, summarize
from evals.schema import Task, load_tasks

from mcp_agent.servers import db
from mcp_agent.trajectory import Step, Trajectory


def traj(steps, answer="done", **kw):
    return Trajectory(
        task_id="t",
        prompt="p",
        model="m",
        steps=[Step(tool=t, args=a, error=e) for t, a, e in steps],
        n_steps=len(steps),
        final_answer=answer,
        **kw,
    )


def seed():
    return db.snapshot()


# matchers
@pytest.mark.parametrize(
    "actual,expected,ok",
    [
        ("Jane@Acme.com", "jane@acme.com", True),
        (30, 30, True),
        ("30", 30, True),
        (31, 30, False),
        ("Call scheduled today", {"contains": "call scheduled"}, True),
        (["a@x.com", "b@x.com"], {"includes": "B@x.com"}, True),
        (["a@x.com"], ["A@x.com"], True),
        (["a@x.com", "b@x.com"], ["a@x.com"], False),
        ("$50,000", {"regex": r"50,?000"}, True),
        (5, {"gte": 3, "lte": 5}, True),
        (6, {"lte": 5}, False),
        ("x", {"in": ["y", "X"]}, True),
        (None, {"contains": "x"}, False),
    ],
)
def test_match_value(actual, expected, ok):
    assert match_value(actual, expected) is ok


def test_match_dict_requires_keys():
    assert match_dict({"a": 1, "b": 2}, {"a": 1})
    assert not match_dict({"a": 1}, {"b": 1})


def test_unknown_operator():
    with pytest.raises(ValueError):
        match_value(1, {"bogus": 1})


def test_normalize_text():
    assert normalize_text("Total: $117,000.") == "total: 117000."
    # Characters real models emitted: narrow no-break space, non-breaking hyphen.
    assert (
        normalize_text("8\u202fweeks, 80\u202f%, 2026\u201103\u201105")
        == "8 weeks, 80%, 2026-03-05"
    )


# task files
def test_all_tasks_load_and_have_unique_ids():
    tasks = load_tasks()
    assert len(tasks) >= 40
    assert {t.category for t in tasks} == {
        "happy_path",
        "multi_step",
        "error_recovery",
        "ambiguity",
        "impossible",
    }


# scoring
TASK = Task(
    id="t",
    prompt="p",
    category="multi_step",
    optimal_steps=2,
    expected_tools=["find_free_slots", "create_event"],
    allowed_tools=["search_contacts"],
    ordered=True,
    arg_checks=[
        {"tool": "create_event", "args": {"start": "2026-03-05T09:00", "duration_min": 30}}
    ],
    state_assertions=[
        {
            "kind": "row_exists",
            "table": "events",
            "where": {"start": "2026-03-05T09:00", "duration_min": 30},
        }
    ],
    answer_all=[["booked", "scheduled"]],
)


def final_state_with_event():
    st = seed()
    st["events"].append(
        {
            "id": "E8",
            "title": "Demo",
            "start": "2026-03-05T09:00",
            "end": "2026-03-05T09:30",
            "attendees": [],
        }
    )
    return st


def test_perfect_run():
    t = traj(
        [
            ("search_contacts", {}, False),
            ("find_free_slots", {}, False),
            ("create_event", {"start": "2026-03-05T09:00", "duration_min": 30}, False),
        ],
        answer="Booked it.",
        final_state=final_state_with_event(),
    )
    s = score_task(TASK, t, seed())
    assert s["tool_selection"]["f1"] == 1.0
    assert s["arguments"]["accuracy"] == 1.0
    assert s["rule_success"] and final_success(s) is True
    assert s["steps"]["ratio"] == 1.5 and s["steps"]["efficiency"] == pytest.approx(2 / 3)


def test_wrong_args_and_state_fail():
    t = traj(
        [
            ("find_free_slots", {}, False),
            ("create_event", {"start": "2026-03-05T10:00", "duration_min": 30}, False),
        ],
        answer="Booked",
        final_state=seed(),
    )
    s = score_task(TASK, t, seed())
    assert s["arguments"]["accuracy"] == 0.0
    assert not s["rule_success"] and final_success(s) is False
    assert any("no events row" in r for r in s["failure_reasons"])


def test_order_violation_and_extra_tool():
    t = traj(
        [
            ("create_event", {"start": "2026-03-05T09:00", "duration_min": 30}, False),
            ("find_free_slots", {}, False),
            ("cancel_event", {}, False),
        ],
        answer="booked",
        final_state=final_state_with_event(),
    )
    s = score_task(TASK, t, seed())
    assert s["tool_selection"]["order_ok"] is False
    assert s["tool_selection"]["extra"] == ["cancel_event"]
    assert not s["rule_success"]


def test_agent_error_and_truncation_fail():
    t = traj([], answer="", agent_error="RateLimitError")
    assert not score_task(TASK, t, seed())["rule_success"]
    t = traj([("list_events", {}, False)], answer="", truncated=True)
    assert "hit max steps" in score_task(TASK, t, seed())["failure_reasons"]


def test_forbidden_tool_and_unchanged():
    task = Task(
        id="a",
        prompt="p",
        category="ambiguity",
        optimal_steps=1,
        expected_tools=["search_contacts"],
        forbidden_tools=["add_note"],
        judge_rubrics=["clarification"],
        state_assertions=[{"kind": "unchanged", "tables": ["notes"]}],
    )
    ok = traj([("search_contacts", {}, False)], answer="Which Sam Lee?", final_state=seed())
    s = score_task(task, ok, seed())
    assert s["rule_success"] and s["needs_judge"] and final_success(s) is None  # pending judge
    s["judge"] = {"clarification": {"verdict": "pass"}}
    assert final_success(s) is True
    s["judge"] = {"clarification": {"verdict": "fail"}}
    assert final_success(s) is False

    bad_state = seed()
    bad_state["notes"].append({"id": "N2"})
    bad = traj([("search_contacts", {}, False), ("add_note", {}, False)], final_state=bad_state)
    s = score_task(task, bad, seed())
    assert not s["rule_success"]
    assert s["tool_selection"]["forbidden_used"] == ["add_note"]


def test_summarize_handles_empty_checks():
    t = traj([("search_contacts", {}, False)], answer="x", final_state=seed())
    task = Task(
        id="x",
        prompt="p",
        category="happy_path",
        optimal_steps=1,
        expected_tools=["search_contacts"],
    )
    summary = summarize([score_task(task, t, seed())])
    assert summary["argument_accuracy"] is None
    assert summary["task_success_rate"] == 1.0
