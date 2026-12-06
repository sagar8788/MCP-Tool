"""A scripted chat model so the agent can be tested with no network."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def tool_call(name: str, args: dict, id: str | None = None) -> dict:
    return {"name": name, "args": args, "id": id or f"call_{name}", "type": "tool_call"}


class ScriptedLLM(BaseChatModel):
    """Returns the pre-written AI messages in order. ``bind_tools`` is a no-op."""

    script: list[Any]
    index: int = 0
    model_name: str = "scripted"

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs):
        if self.index >= len(self.script):
            msg = AIMessage(content="(script exhausted)")
        else:
            msg = self.script[self.index]
            self.index += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])
