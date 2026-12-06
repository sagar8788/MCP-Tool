"""Start the MCP servers (stdio) and expose their tools as LangChain tools."""

from __future__ import annotations

import os
import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

SERVERS = ("crm", "calendar", "docs")
SRC_DIR = str(Path(__file__).resolve().parents[2])


def _server_env(db_path: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}  # keep keys out
    env["MCP_STATE_DB"] = db_path
    env["FASTMCP_LOG_LEVEL"] = "WARNING"
    env["PYTHONPATH"] = SRC_DIR + os.pathsep + env.get("PYTHONPATH", "")
    return env


@asynccontextmanager
async def open_tools(
    db_path: str, servers: tuple[str, ...] = SERVERS
) -> AsyncIterator[list[BaseTool]]:
    """Launch the servers against ``db_path`` and yield their tools. Cleans up on exit."""
    env = _server_env(db_path)
    client = MultiServerMCPClient(
        {
            name: {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-m", f"mcp_agent.servers.{name}_server"],
                "env": env,
            }
            for name in servers
        }
    )
    async with AsyncExitStack() as stack:
        tools: list[BaseTool] = []
        for name in servers:
            session = await stack.enter_async_context(client.session(name))
            tools.extend(await load_mcp_tools(session))
        yield tools
