"""Shared SQLite state for the mock CRM, calendar and document servers.

All three servers read the file named by ``MCP_STATE_DB``. The eval harness calls
``reset_db`` before each task and ``snapshot`` afterwards to check the final state.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

TODAY = "2026-03-02"  # Monday. Fixed so that tasks and results are reproducible.
SEED_PATH = Path(__file__).parent / "seed.json"

SCHEMA = """
CREATE TABLE companies (id TEXT PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE contacts (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL,
  company_id TEXT, title TEXT, phone TEXT);
CREATE TABLE deals (
  id TEXT PRIMARY KEY, company_id TEXT NOT NULL, name TEXT NOT NULL,
  stage TEXT NOT NULL, amount INTEGER NOT NULL);
CREATE TABLE notes (
  id TEXT PRIMARY KEY, contact_id TEXT NOT NULL, deal_id TEXT,
  text TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE events (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, start TEXT NOT NULL, end TEXT NOT NULL,
  attendees TEXT NOT NULL DEFAULT '[]');
CREATE TABLE documents (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL);
"""

TABLES = ["companies", "contacts", "deals", "notes", "events", "documents"]


def db_path() -> str:
    path = os.environ.get("MCP_STATE_DB")
    if not path:
        path = str(Path(tempfile.gettempdir()) / "mcp_agent_state.db")
        os.environ["MCP_STATE_DB"] = path
    return path


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    """Open the state DB, commit on success, roll back on error, always close."""
    path = db_path()
    if not Path(path).exists():
        reset_db(path)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def reset_db(path: str | None = None, seed: str | Path | None = None) -> str:
    """Recreate the database from a seed file. Returns the DB path."""
    path = path or db_path()
    seed_data = json.loads(Path(seed or SEED_PATH).read_text(encoding="utf-8"))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        p.unlink()
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    for table in TABLES:
        for row in seed_data.get(table, []):
            if table == "events":
                row = {**row, "attendees": json.dumps(row.get("attendees", []))}
            cols = ", ".join(row)
            marks = ", ".join("?" for _ in row)
            conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", list(row.values()))
    conn.commit()
    conn.close()
    return path


def snapshot(path: str | None = None) -> dict[str, list[dict]]:
    """Return every table as a list of dicts (events get decoded attendees)."""
    conn = sqlite3.connect(path or db_path())
    conn.row_factory = sqlite3.Row
    out: dict[str, list[dict]] = {}
    for table in TABLES:
        rows = [dict(r) for r in conn.execute(f"SELECT * FROM {table}")]
        if table == "events":
            for r in rows:
                r["attendees"] = json.loads(r["attendees"])
        out[table] = rows
    conn.close()
    return out


def listing(items: list, key: str = "results") -> dict:
    """Wrap a list so that an empty result is explicit instead of an empty tool response."""
    return {"count": len(items), key: items}


def next_id(conn: sqlite3.Connection, table: str, prefix: str) -> str:
    n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    existing = {r[0] for r in conn.execute(f"SELECT id FROM {table}")}
    n += 1
    while f"{prefix}{n}" in existing:
        n += 1
    return f"{prefix}{n}"
