import pytest

from mcp_agent.servers import db


@pytest.fixture(autouse=True)
def state_db(tmp_path, monkeypatch):
    path = str(tmp_path / "state.db")
    monkeypatch.setenv("MCP_STATE_DB", path)
    db.reset_db(path)
    return path
