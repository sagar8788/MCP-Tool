"""Optional Langfuse tracing. Does nothing when keys are not configured.

Langfuse's own LangChain handler (SDK v2) imports ``langchain.callbacks``, which no longer
exists in LangChain 1.x. This module has a small LangChain callback handler that writes
traces with the Langfuse v2 client instead. It records one trace per agent run with nested
spans for graph nodes, a generation per LLM call (with token usage) and a span per tool call.
"""

from __future__ import annotations

import logging
import os
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

log = logging.getLogger(__name__)

# LangGraph wraps every node in several internal runnables. Only these produce spans.
SPAN_CHAINS = {"LangGraph", "agent", "tools"}


def tracing_enabled() -> bool:
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def _clip(value: Any, limit: int = 4000) -> Any:
    text = value if isinstance(value, str) else repr(value)
    return text[:limit]


def _msg(m: Any) -> dict:
    content = getattr(m, "content", m)
    out = {"role": getattr(m, "type", "unknown"), "content": _clip(content, 2000)}
    if getattr(m, "tool_calls", None):
        out["tool_calls"] = m.tool_calls
    return out


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "content") and hasattr(obj, "type"):
        return _msg(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return _clip(obj, 500)


class LangfuseTracer(BaseCallbackHandler):
    raise_error = False
    run_inline = True  # keep start/end events ordered

    def __init__(self, client, name: str, session_id: str | None, metadata: dict, tags: list[str]):
        self.client = client
        self.trace = client.trace(name=name, session_id=session_id, metadata=metadata, tags=tags)
        self._runs: dict[UUID, Any] = {}
        self._passthrough: set[UUID] = set()

    @property
    def trace_id(self) -> str:
        return self.trace.id

    def _parent(self, parent_run_id: UUID | None):
        return self._runs.get(parent_run_id, self.trace) if parent_run_id else self.trace

    # chains (graph nodes)
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name") or ""
        parent = self._parent(parent_run_id)
        if name in SPAN_CHAINS:
            self._runs[run_id] = parent.span(name=name, input=_jsonable(inputs))
        else:
            # Pass-through: children of this run attach to the nearest recorded ancestor.
            self._runs[run_id] = parent
            self._passthrough.add(run_id)

    def _close_chain(self, run_id, **kwargs) -> None:
        obs = self._runs.pop(run_id, None)
        if run_id in self._passthrough:
            self._passthrough.discard(run_id)
        elif obs is not None:
            self._end(obs, **kwargs)

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        self._close_chain(run_id, output=_jsonable(outputs))

    def on_chain_error(self, error, *, run_id, **kwargs):
        self._close_chain(run_id, level="ERROR", status_message=str(error)[:500])

    # LLM calls
    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, **kwargs):
        params = kwargs.get("invocation_params", {}) or {}
        model = params.get("model") or params.get("model_name") or (serialized or {}).get("name")
        self._runs[run_id] = self._parent(parent_run_id).generation(
            name="llm",
            model=model,
            input=[[_msg(m) for m in batch] for batch in messages][0],
            model_parameters={
                k: v for k, v in params.items() if k in ("temperature", "max_tokens")
            },
        )

    def on_llm_end(self, response, *, run_id, **kwargs):
        gen = self._runs.pop(run_id, None)
        if gen is None:
            return
        msg = getattr(response.generations[0][0], "message", None)
        usage = getattr(msg, "usage_metadata", None) or {}
        self._end(
            gen,
            output=_msg(msg) if msg is not None else response.generations[0][0].text,
            usage={
                "input": usage.get("input_tokens"),
                "output": usage.get("output_tokens"),
                "unit": "TOKENS",
            },
        )

    def on_llm_error(self, error, *, run_id, **kwargs):
        gen = self._runs.pop(run_id, None)
        if gen is not None:
            self._end(gen, level="ERROR", status_message=str(error)[:500])

    # tools
    def on_tool_start(
        self, serialized, input_str, *, run_id, parent_run_id=None, inputs=None, **kwargs
    ):
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        self._runs[run_id] = self._parent(parent_run_id).span(
            name=f"tool:{name}", input=_jsonable(inputs) if inputs else input_str
        )

    def on_tool_end(self, output, *, run_id, **kwargs):
        span = self._runs.pop(run_id, None)
        if span is not None:
            self._end(span, output=_clip(getattr(output, "content", output)))

    def on_tool_error(self, error, *, run_id, **kwargs):
        span = self._runs.pop(run_id, None)
        if span is not None:
            self._end(span, level="ERROR", status_message=str(error)[:500])

    @staticmethod
    def _end(obs, **kwargs) -> None:
        try:
            obs.end(**kwargs)
        except Exception as exc:
            log.debug("langfuse end failed: %s", exc)

    def finish(self, output: str | None = None) -> str:
        try:
            self.trace.update(output=output)
            self.client.flush()
        except Exception as exc:
            log.warning("Langfuse flush failed: %s", exc)
        return self.trace.id


def make_handler(
    trace_name: str,
    session_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    tags: list[str] | None = None,
) -> LangfuseTracer | None:
    """Return a tracer, or None if tracing is off or Langfuse is unavailable."""
    if not tracing_enabled():
        return None
    try:
        from langfuse import Langfuse

        client = Langfuse(host=os.environ.get("LANGFUSE_HOST", "http://localhost:3000"))
        return LangfuseTracer(client, trace_name, session_id, metadata or {}, tags or [])
    except Exception as exc:  # tracing must never break a run
        log.warning("Langfuse disabled: %s", exc)
        return None


def finish(handler: LangfuseTracer | None, output: str | None = None) -> str | None:
    """Flush the handler and return the trace id."""
    return handler.finish(output) if handler is not None else None


def trace_url(trace_id: str | None) -> str | None:
    if not trace_id:
        return None
    return f"{os.environ.get('LANGFUSE_HOST', 'http://localhost:3000')}/trace/{trace_id}"
