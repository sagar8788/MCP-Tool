"""Checks that the dataset is solvable: apply a reference solution directly to the servers'
tool functions and confirm the task's state assertions fail before and pass after."""

import pytest
from evals.metrics.success import check_assertion
from evals.schema import load_tasks

from mcp_agent.servers import calendar_server as cal
from mcp_agent.servers import crm_server as crm
from mcp_agent.servers import db
from mcp_agent.servers import docs_server as docs

TASKS = {t.id: t for t in load_tasks()}

ORACLES = {
    "hp-deal-stage": lambda: crm.update_deal_stage("D2", "negotiation"),
    "hp-add-note-hank": lambda: crm.add_note("P3", "Sent the pilot agreement for signature."),
    "hp-create-contact-dana": lambda: crm.create_contact(
        "Dana Ruiz", "dana@globex.com", "C2", "Head of Sales"
    ),
    "hp-cancel-focus-time": lambda: cal.cancel_event("E4"),
    "hp-create-document": lambda: docs.create_document(
        "Acme Follow-up Plan", "Send security questionnaire by Friday; schedule legal review."
    ),
    "ms-book-demo-jane": lambda: cal.create_event(
        "Demo", cal.find_free_slots("2026-03-05", 30)["free_start_times"][0], 30, ["jane@acme.com"]
    ),
    "ms-book-call-and-note": lambda: (
        cal.create_event(
            "Call",
            cal.find_free_slots("2026-03-06", 45)["free_start_times"][0],
            45,
            ["bob@acme.com"],
        ),
        crm.add_note("P2", "Call scheduled"),
    ),
    "ms-proposal-note": lambda: crm.add_note(
        "P1", "Proposal v2: $50,000, 10% discount if signed by March 31."
    ),
    "ms-reschedule-initech-sync": lambda: cal.move_event("E2", "2026-03-11T10:00"),
    "ms-reschedule-all-initech": lambda: (
        cal.move_event("E2", "2026-03-11T10:00"),
        cal.move_event("E5", "2026-03-12T14:00"),
        cal.move_event("E7", "2026-03-13T15:00"),
        crm.add_note("P6", "Meetings rescheduled to next week."),
    ),
    "ms-close-won-and-note": lambda: (
        crm.update_deal_stage("D1", "closed_won"),
        crm.add_note("P1", "Contract signed"),
    ),
    "ms-two-hour-session": lambda: cal.create_event(
        "Design review",
        cal.find_free_slots("2026-03-05", 120)["free_start_times"][0],
        120,
        ["peter@initech.com"],
    ),
    "ms-deal-summary-doc": lambda: docs.create_document(
        "Acme Deal Summary",
        "Acme Platform License: negotiation, $50,000. Acme Support Renewal: proposal, $12,000.",
    ),
    "er-book-explicit-date": lambda: cal.create_event(
        "Check-in", "2026-03-11T14:00", 30, ["jane@acme.com"]
    ),
    "er-invalid-stage": lambda: crm.update_deal_stage("D3", "closed_won"),
}


@pytest.mark.parametrize("task_id", sorted(ORACLES))
def test_oracle_satisfies_assertions(task_id):
    task = TASKS[task_id]
    seed_state = db.snapshot()
    ORACLES[task_id]()
    after = db.snapshot()
    for a in task.state_assertions:
        ok, msg = check_assertion(a, after, seed_state)
        assert ok, f"{task_id}: {msg}"


@pytest.mark.parametrize("task_id", sorted(ORACLES))
def test_assertions_fail_on_untouched_state(task_id):
    """Every state-changing task must be unsatisfied by the seed state (no free passes)."""
    task = TASKS[task_id]
    seed_state = db.snapshot()
    results = [check_assertion(a, seed_state, seed_state)[0] for a in task.state_assertions]
    assert not all(results), f"{task_id} already passes with no action"


def test_do_nothing_tasks_pass_unchanged_assertions():
    for t in TASKS.values():
        if t.category in ("ambiguity", "impossible"):
            seed_state = db.snapshot()
            assert all(check_assertion(a, seed_state, seed_state)[0] for a in t.state_assertions), (
                t.id
            )


def test_conflict_tasks_start_without_forbidden_rows():
    seed_state = db.snapshot()
    for tid in ("er-booking-conflict", "er-move-conflict"):
        assert all(
            check_assertion(a, seed_state, seed_state)[0] for a in TASKS[tid].state_assertions
        ), tid
