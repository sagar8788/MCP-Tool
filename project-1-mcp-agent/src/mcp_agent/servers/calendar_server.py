"""Mock calendar MCP server (FastMCP, stdio). Times are naive local ISO strings."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta

from mcp.server.fastmcp import FastMCP

from .db import connect, listing, next_id

FMT = "%Y-%m-%dT%H:%M"
mcp = FastMCP("calendar", log_level="WARNING")


def _parse_dt(value: str) -> datetime:
    try:
        return datetime.strptime(value, FMT)
    except ValueError as exc:
        raise ValueError(
            f"Invalid datetime {value!r}. Use YYYY-MM-DDTHH:MM, e.g. 2026-03-05T14:00"
        ) from exc


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid date {value!r}. Use YYYY-MM-DD, e.g. 2026-03-05") from exc


def _row(r) -> dict:
    return {
        "id": r["id"],
        "title": r["title"],
        "start": r["start"],
        "end": r["end"],
        "attendees": json.loads(r["attendees"]),
    }


def _busy(conn, day: date, ignore_id: str | None = None) -> list[tuple[datetime, datetime]]:
    rows = conn.execute("SELECT * FROM events WHERE substr(start, 1, 10) = ?", (day.isoformat(),))
    return [
        (datetime.strptime(r["start"], FMT), datetime.strptime(r["end"], FMT))
        for r in rows
        if r["id"] != ignore_id
    ]


def _conflicts(conn, start: datetime, end: datetime, ignore_id: str | None = None) -> bool:
    return any(s < end and start < e for s, e in _busy(conn, start.date(), ignore_id))


def list_events(start_date: str, end_date: str, attendee_email: str | None = None) -> dict:
    """List calendar events from start_date to end_date inclusive (YYYY-MM-DD).

    Optionally keep only events that include attendee_email. Sorted by start time.
    """
    s, e = _parse_date(start_date), _parse_date(end_date)
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM events WHERE substr(start,1,10) >= ? AND substr(start,1,10) <= ? ORDER BY start",
            (s.isoformat(), e.isoformat()),
        ).fetchall()
    events = [_row(r) for r in rows]
    if attendee_email:
        events = [
            ev for ev in events if attendee_email.lower() in [a.lower() for a in ev["attendees"]]
        ]
    return listing(events)


def find_free_slots(
    date: str, duration_min: int = 30, work_start: str = "09:00", work_end: str = "17:00"
) -> dict:
    """Find free start times on a day (YYYY-MM-DD) for a meeting of duration_min minutes.

    Candidate starts are on 30-minute marks inside working hours. Returns ISO start times in
    chronological order, so the first item is the earliest free slot.
    """
    if duration_min <= 0:
        raise ValueError("duration_min must be positive")
    day = _parse_date(date)
    ws = datetime.combine(day, datetime.strptime(work_start, "%H:%M").time())
    we = datetime.combine(day, datetime.strptime(work_end, "%H:%M").time())
    with connect() as conn:
        busy = _busy(conn, day)
    slots, cur = [], ws
    while cur + timedelta(minutes=duration_min) <= we:
        end = cur + timedelta(minutes=duration_min)
        if not any(s < end and cur < e for s, e in busy):
            slots.append(cur.strftime(FMT))
        cur += timedelta(minutes=30)
    return listing(slots, "free_start_times")


def create_event(
    title: str, start: str, duration_min: int = 30, attendee_emails: list[str] | None = None
) -> dict:
    """Create an event at start (YYYY-MM-DDTHH:MM) lasting duration_min minutes.

    Fails if it overlaps an existing event. Use find_free_slots first.
    """
    s = _parse_dt(start)
    if duration_min <= 0:
        raise ValueError("duration_min must be positive")
    e = s + timedelta(minutes=duration_min)
    with connect() as conn:
        if _conflicts(conn, s, e):
            raise ValueError(
                f"Time slot {start} for {duration_min} min conflicts with an existing event"
            )
        eid = next_id(conn, "events", "E")
        conn.execute(
            "INSERT INTO events (id, title, start, end, attendees) VALUES (?,?,?,?,?)",
            (eid, title, s.strftime(FMT), e.strftime(FMT), json.dumps(attendee_emails or [])),
        )
    return {
        "id": eid,
        "title": title,
        "start": s.strftime(FMT),
        "end": e.strftime(FMT),
        "attendees": attendee_emails or [],
    }


def move_event(event_id: str, new_start: str) -> dict:
    """Move an event to new_start (YYYY-MM-DDTHH:MM), keeping its duration. Fails on conflict."""
    ns = _parse_dt(new_start)
    with connect() as conn:
        r = conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        if r is None:
            raise ValueError(f"Event {event_id!r} not found")
        dur = datetime.strptime(r["end"], FMT) - datetime.strptime(r["start"], FMT)
        ne = ns + dur
        if _conflicts(conn, ns, ne, ignore_id=event_id):
            raise ValueError(f"New time {new_start} conflicts with an existing event")
        conn.execute(
            "UPDATE events SET start = ?, end = ? WHERE id = ?",
            (ns.strftime(FMT), ne.strftime(FMT), event_id),
        )
    return {
        "id": event_id,
        "title": r["title"],
        "start": ns.strftime(FMT),
        "end": ne.strftime(FMT),
        "attendees": json.loads(r["attendees"]),
    }


def cancel_event(event_id: str) -> dict:
    """Cancel (delete) an event by id."""
    with connect() as conn:
        cur = conn.execute("DELETE FROM events WHERE id = ?", (event_id,))
        if cur.rowcount == 0:
            raise ValueError(f"Event {event_id!r} not found")
    return {"id": event_id, "status": "cancelled"}


for _fn in (list_events, find_free_slots, create_event, move_event, cancel_event):
    mcp.tool()(_fn)

if __name__ == "__main__":
    mcp.run()
