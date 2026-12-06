"""Mock CRM MCP server (FastMCP, stdio)."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from .db import TODAY, connect, listing, next_id

STAGES = ["qualified", "proposal", "negotiation", "closed_won", "closed_lost"]

mcp = FastMCP("crm", log_level="WARNING")


def search_contacts(query: str) -> dict:
    """Search CRM contacts by name, email or company name.

    Every word of the query must appear (case-insensitive) in the contact's name, email or
    company, so "Jane Acme" finds Jane Doe at Acme Corp.

    Returns a list of contacts with id, name, email, title and company. Several people can
    share a name, so check the company and email before choosing one.
    """
    tokens = query.lower().split()
    if not tokens:
        raise ValueError("query must not be empty")
    # Every word must appear in the name, email or company name.
    clause = " AND ".join(
        "(lower(p.name) LIKE ? OR lower(p.email) LIKE ? OR lower(c.name) LIKE ?)" for _ in tokens
    )
    params = [f"%{t}%" for t in tokens for _ in range(3)]
    with connect() as conn:
        rows = conn.execute(
            f"""SELECT p.id, p.name, p.email, p.title, p.company_id, c.name AS company_name
               FROM contacts p LEFT JOIN companies c ON c.id = p.company_id
               WHERE {clause} ORDER BY p.id""",  # noqa: S608 - only placeholders are interpolated
            params,
        ).fetchall()
    return listing([dict(r) for r in rows])


def get_contact(contact_id: str) -> dict:
    """Get one contact by id (for example "P1"), with company, open deals and notes."""
    with connect() as conn:
        row = conn.execute(
            """SELECT p.*, c.name AS company_name FROM contacts p
               LEFT JOIN companies c ON c.id = p.company_id WHERE p.id = ?""",
            (contact_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Contact {contact_id!r} not found")
        deals = conn.execute(
            "SELECT id, name, stage, amount FROM deals WHERE company_id = ?", (row["company_id"],)
        ).fetchall()
        notes = conn.execute(
            "SELECT id, deal_id, text, created_at FROM notes WHERE contact_id = ?", (contact_id,)
        ).fetchall()
    return {**dict(row), "deals": [dict(d) for d in deals], "notes": [dict(n) for n in notes]}


def list_deals(company_id: str | None = None, stage: str | None = None) -> dict:
    """List deals, optionally filtered by company_id (for example "C1") and/or stage.

    Valid stages: qualified, proposal, negotiation, closed_won, closed_lost.
    """
    sql = (
        "SELECT d.id, d.name, d.stage, d.amount, d.company_id, c.name AS company_name "
        "FROM deals d JOIN companies c ON c.id = d.company_id WHERE 1=1"
    )
    args: list[str] = []
    if company_id:
        sql += " AND d.company_id = ?"
        args.append(company_id)
    if stage:
        sql += " AND d.stage = ?"
        args.append(stage)
    with connect() as conn:
        return listing([dict(r) for r in conn.execute(sql + " ORDER BY d.id", args)])


def add_note(contact_id: str, text: str, deal_id: str | None = None) -> dict:
    """Add a note to a contact, optionally linked to a deal. Returns the created note."""
    if not text.strip():
        raise ValueError("Note text must not be empty")
    with connect() as conn:
        if conn.execute("SELECT 1 FROM contacts WHERE id = ?", (contact_id,)).fetchone() is None:
            raise ValueError(f"Contact {contact_id!r} not found")
        if (
            deal_id
            and conn.execute("SELECT 1 FROM deals WHERE id = ?", (deal_id,)).fetchone() is None
        ):
            raise ValueError(f"Deal {deal_id!r} not found")
        note_id = next_id(conn, "notes", "N")
        conn.execute(
            "INSERT INTO notes (id, contact_id, deal_id, text, created_at) VALUES (?,?,?,?,?)",
            (note_id, contact_id, deal_id, text, TODAY),
        )
    return {"id": note_id, "contact_id": contact_id, "deal_id": deal_id, "text": text}


def update_deal_stage(deal_id: str, stage: str) -> dict:
    """Move a deal to a new stage.

    Valid stages: qualified, proposal, negotiation, closed_won, closed_lost.
    """
    if stage not in STAGES:
        raise ValueError(f"Invalid stage {stage!r}. Valid stages: {', '.join(STAGES)}")
    with connect() as conn:
        cur = conn.execute("UPDATE deals SET stage = ? WHERE id = ?", (stage, deal_id))
        if cur.rowcount == 0:
            raise ValueError(f"Deal {deal_id!r} not found")
    return {"id": deal_id, "stage": stage}


def create_contact(
    name: str, email: str, company_id: str | None = None, title: str | None = None
) -> dict:
    """Create a new contact. Fails if the email already exists."""
    with connect() as conn:
        if conn.execute(
            "SELECT 1 FROM contacts WHERE lower(email) = ?", (email.lower(),)
        ).fetchone():
            raise ValueError(f"A contact with email {email!r} already exists")
        if (
            company_id
            and conn.execute("SELECT 1 FROM companies WHERE id = ?", (company_id,)).fetchone()
            is None
        ):
            raise ValueError(f"Company {company_id!r} not found")
        cid = next_id(conn, "contacts", "P")
        conn.execute(
            "INSERT INTO contacts (id, name, email, company_id, title) VALUES (?,?,?,?,?)",
            (cid, name, email, company_id, title),
        )
    return {"id": cid, "name": name, "email": email, "company_id": company_id, "title": title}


for _fn in (search_contacts, get_contact, list_deals, add_note, update_deal_stage, create_contact):
    mcp.tool()(_fn)

if __name__ == "__main__":
    mcp.run()
