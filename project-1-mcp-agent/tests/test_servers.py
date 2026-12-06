import pytest

from mcp_agent.servers import calendar_server as cal
from mcp_agent.servers import crm_server as crm
from mcp_agent.servers import db
from mcp_agent.servers import docs_server as docs


# CRM
def test_search_contacts_by_company_and_ambiguous_name():
    assert {c["id"] for c in crm.search_contacts("acme")["results"]} == {"P1", "P2"}
    assert crm.search_contacts("Sam Lee")["count"] == 2


def test_search_contacts_multiword_across_fields():
    assert [c["id"] for c in crm.search_contacts("Bob Smith Acme")["results"]] == ["P2"]
    assert crm.search_contacts("Sam Lee Hooli")["results"][0]["id"] == "P5"
    assert crm.search_contacts("nobody here")["count"] == 0
    with pytest.raises(ValueError):
        crm.search_contacts("   ")


def test_get_contact_includes_deals_and_notes():
    c = crm.get_contact("P1")
    assert c["company_name"] == "Acme Corp"
    assert {d["id"] for d in c["deals"]} == {"D1", "D2"}
    assert c["notes"][0]["id"] == "N1"


def test_get_contact_missing():
    with pytest.raises(ValueError, match="not found"):
        crm.get_contact("P99")


def test_add_note_persists():
    n = crm.add_note("P1", "Called Jane", deal_id="D1")
    assert n["id"] == "N2"
    assert any(x["text"] == "Called Jane" for x in db.snapshot()["notes"])


def test_add_note_validation():
    with pytest.raises(ValueError):
        crm.add_note("P99", "x")
    with pytest.raises(ValueError):
        crm.add_note("P1", "  ")
    with pytest.raises(ValueError):
        crm.add_note("P1", "x", deal_id="D99")


def test_update_deal_stage():
    crm.update_deal_stage("D2", "negotiation")
    assert {d["id"]: d["stage"] for d in db.snapshot()["deals"]}["D2"] == "negotiation"
    with pytest.raises(ValueError, match="Invalid stage"):
        crm.update_deal_stage("D2", "won")


def test_list_deals_filters():
    assert {d["id"] for d in crm.list_deals(company_id="C1")["results"]} == {"D1", "D2"}
    assert [d["id"] for d in crm.list_deals(stage="closed_lost")["results"]] == ["D5"]


def test_create_contact_duplicate_email():
    assert crm.create_contact("New", "new@acme.com", "C1")["id"] == "P8"
    with pytest.raises(ValueError, match="already exists"):
        crm.create_contact("Dup", "JANE@acme.com")


# Calendar
def test_list_events_range_and_attendee():
    assert [
        e["id"] for e in cal.list_events("2026-03-02", "2026-03-06", "peter@initech.com")["results"]
    ] == [
        "E2",
        "E5",
    ]


def test_find_free_slots_thursday():
    slots = cal.find_free_slots("2026-03-05", 30)["free_start_times"]
    assert slots[0] == "2026-03-05T09:00"
    assert "2026-03-05T10:00" not in slots and "2026-03-05T13:30" not in slots
    assert "2026-03-05T11:00" in slots


def test_find_free_slots_duration_respects_gaps():
    # Thursday gap 11:00-13:00 fits 120 min, 15:00-17:00 fits 120 min, 09:00-10:00 does not.
    slots = cal.find_free_slots("2026-03-05", 120)["free_start_times"]
    assert slots == ["2026-03-05T11:00", "2026-03-05T15:00"]


def test_create_event_and_conflict():
    ev = cal.create_event("Demo", "2026-03-05T09:00", 30, ["jane@acme.com"])
    assert ev["end"] == "2026-03-05T09:30"
    with pytest.raises(ValueError, match="conflicts"):
        cal.create_event("Clash", "2026-03-05T09:15", 30)


def test_move_event_keeps_duration_and_detects_conflict():
    moved = cal.move_event("E2", "2026-03-11T10:00")
    assert moved["end"] == "2026-03-11T11:00"
    with pytest.raises(ValueError, match="conflicts"):
        cal.move_event("E4", "2026-03-05T14:30")


def test_cancel_event():
    cal.cancel_event("E7")
    assert all(e["id"] != "E7" for e in db.snapshot()["events"])
    with pytest.raises(ValueError):
        cal.cancel_event("E7")


def test_bad_datetime_message():
    with pytest.raises(ValueError, match="Invalid datetime"):
        cal.create_event("x", "tomorrow 3pm")


# Docs
def test_list_documents_newest_first():
    assert docs.list_documents()["results"][0]["id"] == "DOC1"


def test_search_documents_ranks_title_match():
    res = docs.search_documents("Globex pilot")["results"]
    assert res[0]["id"] == "DOC3"
    assert docs.search_documents("quantum entanglement") == {"count": 0, "results": []}


def test_read_and_create_document():
    assert "$50,000" in docs.read_document("DOC1")["content"]
    d = docs.create_document("Notes", "hello")
    assert d["id"] == "DOC6"
    with pytest.raises(ValueError):
        docs.read_document("DOC99")
