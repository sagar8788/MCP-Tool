"""Mock document-store MCP server (FastMCP, stdio)."""

from __future__ import annotations

import re

from mcp.server.fastmcp import FastMCP

from .db import TODAY, connect, listing, next_id

mcp = FastMCP("docs", log_level="WARNING")


def list_documents() -> dict:
    """List all documents (id, title, created_at), newest first."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, title, created_at FROM documents ORDER BY created_at DESC, id"
        ).fetchall()
    return listing([dict(r) for r in rows])


def search_documents(query: str) -> dict:
    """Keyword search over document titles and contents.

    Returns matching documents (id, title, created_at, snippet), best match first. A document
    matches when it contains any query word of 3+ letters.
    """
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) >= 3]
    if not words:
        return listing([])
    with connect() as conn:
        rows = conn.execute("SELECT * FROM documents").fetchall()
    results = []
    for r in rows:
        text = f"{r['title']} {r['content']}".lower()
        score = sum(text.count(w) for w in words) + 2 * sum(w in r["title"].lower() for w in words)
        if score:
            results.append(
                (
                    score,
                    {
                        "id": r["id"],
                        "title": r["title"],
                        "created_at": r["created_at"],
                        "snippet": r["content"][:120],
                    },
                )
            )
    results.sort(key=lambda t: (-t[0], t[1]["id"]))
    return listing([d for _, d in results])


def read_document(doc_id: str) -> dict:
    """Read the full content of a document by id (for example "DOC1")."""
    with connect() as conn:
        r = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    if r is None:
        raise ValueError(f"Document {doc_id!r} not found")
    return dict(r)


def create_document(title: str, content: str) -> dict:
    """Create a new document and return its id."""
    if not title.strip() or not content.strip():
        raise ValueError("title and content must not be empty")
    with connect() as conn:
        did = next_id(conn, "documents", "DOC")
        conn.execute(
            "INSERT INTO documents (id, title, content, created_at) VALUES (?,?,?,?)",
            (did, title, content, TODAY),
        )
    return {"id": did, "title": title}


for _fn in (list_documents, search_documents, read_document, create_document):
    mcp.tool()(_fn)

if __name__ == "__main__":
    mcp.run()
