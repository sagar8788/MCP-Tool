"""LangGraph agent: LLM node -> tool node -> LLM node ... until no more tool calls."""

from __future__ import annotations

import operator
import time
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from ..servers.db import TODAY
from ..trajectory import Step

SYSTEM_PROMPT = f"""You are a business assistant with tools for a CRM, a calendar and a document store.
Today is Monday {TODAY}. "This week" means {TODAY} to 2026-03-06. Working hours are 09:00-17:00.

Rules:
- Use the tools to find facts. Never invent ids, emails, dates or document contents.
- Look things up before you change them. Do not repeat identical tool calls.
- If a name matches more than one contact, or the request is missing information you cannot
  look up, ask the user a short clarifying question instead of guessing. Do not change any data
  in that case.
- If something requested does not exist (no such document, contact or free slot), say so
  plainly. Do not make up a substitute.
- If a tool returns an error, read it, fix the arguments and retry, or explain the problem.
- Datetimes use the format YYYY-MM-DDTHH:MM.
- When finished, give a short final answer that states what you did and the key facts."""


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: Annotated[list[dict], operator.add]
    llm_calls: int
    error: str | None


def text_of(content: Any) -> str:
    """Flatten message or tool content (str or list of blocks) into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts)
    return str(content)


def _is_error(text: str) -> bool:
    return text.startswith("Error executing tool") or text.startswith("Error:")


def build_graph(llm: BaseChatModel, tools: list[BaseTool], max_steps: int = 12):
    """Compile the agent graph. ``max_steps`` limits the number of tool calls per run."""
    by_name = {t.name: t for t in tools}
    bound = llm.bind_tools(tools)

    async def agent_node(state: AgentState) -> dict:
        last_err = ""
        for _ in range(2):  # one retry for malformed tool calls
            try:
                resp = await bound.ainvoke(state["messages"])
                return {"messages": [resp], "llm_calls": state.get("llm_calls", 0) + 1}
            except Exception as exc:  # provider errors end the run but are recorded
                last_err = f"{type(exc).__name__}: {exc}"
        return {
            "messages": [AIMessage(content="")],
            "error": last_err,
            "llm_calls": state.get("llm_calls", 0) + 1,
        }

    async def tool_node(state: AgentState) -> dict:
        msgs, steps = [], []
        for call in state["messages"][-1].tool_calls:
            tool = by_name.get(call["name"])
            t0 = time.perf_counter()
            if tool is None:
                text, err = f"Error: unknown tool {call['name']!r}", True
            else:
                try:
                    text = text_of(await tool.ainvoke(call["args"]))
                    err = _is_error(text)
                except Exception as exc:
                    text, err = f"Error: {type(exc).__name__}: {exc}", True
            steps.append(
                Step(
                    tool=call["name"],
                    args=call["args"],
                    result=text,
                    error=err,
                    latency_ms=(time.perf_counter() - t0) * 1000,
                ).model_dump()
            )
            msgs.append(
                ToolMessage(
                    content=text,
                    tool_call_id=call["id"],
                    name=call["name"],
                    status="error" if err else "success",
                )
            )
        return {"messages": msgs, "steps": steps}

    def route(state: AgentState) -> str:
        if state.get("error"):
            return END
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None) and len(state.get("steps", [])) < max_steps:
            return "tools"
        return END

    g = StateGraph(AgentState)
    g.add_node("agent", agent_node)
    g.add_node("tools", tool_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile()
