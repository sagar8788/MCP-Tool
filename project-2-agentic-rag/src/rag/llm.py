"""The single place where LLM clients are created.

``get_llm()`` returns a LangChain chat model for Groq, Gemini or Ollama. Optional extras:
an on-disk response cache (makes eval runs reproducible and saves free-tier quota) and a
client-side rate limiter.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.caches import RETURN_VAL_TYPE, BaseCache
from langchain_core.language_models import BaseChatModel
from langchain_core.load import dumps, loads
from langchain_core.rate_limiters import InMemoryRateLimiter

load_dotenv()

DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b",
    "gemini": "gemini-2.5-flash",
    "ollama": "qwen2.5:7b",
}


class FileCache(BaseCache):
    """LangChain LLM cache that stores one JSON file per (prompt, llm_string) key."""

    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, prompt: str, llm_string: str) -> Path:
        key = hashlib.sha256(f"{llm_string}\x00{prompt}".encode()).hexdigest()
        return self.dir / f"{key}.json"

    def lookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        p = self._path(prompt, llm_string)
        if not p.exists():
            return None
        return loads(p.read_text(encoding="utf-8"))

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        self._path(prompt, llm_string).write_text(dumps(list(return_val)), encoding="utf-8")

    def clear(self, **kwargs: Any) -> None:
        for f in self.dir.glob("*.json"):
            f.unlink()


def get_llm(
    provider: str | None = None,
    model: str | None = None,
    temperature: float = 0.0,
    use_cache: bool | None = None,
) -> BaseChatModel:
    """Create a chat model.

    provider: ``groq`` | ``gemini`` | ``ollama`` (default from ``LLM_PROVIDER``).
    model: model name (default from ``LLM_MODEL``, then a per-provider default).
    use_cache: enable the disk cache. Defaults to on when ``LLM_CACHE_DIR`` is set.
    """
    provider = (provider or os.environ.get("LLM_PROVIDER") or "gemini").lower()
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"Unknown provider {provider!r}. Use one of {sorted(DEFAULT_MODELS)}")
    if not model:
        # LLM_MODEL belongs to LLM_PROVIDER, so only use it when the providers match.
        env_provider = (os.environ.get("LLM_PROVIDER") or "gemini").lower()
        env_model = os.environ.get("LLM_MODEL") if env_provider == provider else None
        model = env_model or DEFAULT_MODELS[provider]

    interval = float(os.environ.get("LLM_MIN_INTERVAL_S", "0") or 0)
    # Local models have no request quota, so pacing only applies to hosted APIs.
    limiter = (
        InMemoryRateLimiter(requests_per_second=1 / interval)
        if interval > 0 and provider != "ollama"
        else None
    )

    cache: BaseCache | None = None
    cache_dir = os.environ.get("LLM_CACHE_DIR")
    if use_cache is None:
        use_cache = bool(cache_dir)
    if use_cache:
        cache = FileCache(cache_dir or ".llm_cache")

    common: dict[str, Any] = {"temperature": temperature, "cache": cache}
    if limiter is not None:
        common["rate_limiter"] = limiter

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, max_retries=6, **common)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, max_retries=6, **common)
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=model,
        base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
        # Without a cap a small local model can loop and generate for hours on CPU.
        num_predict=int(os.environ.get("OLLAMA_NUM_PREDICT", "700")),
        # Judge prompts measured at most about 2,100 tokens, so the 4096 default fits.
        num_ctx=int(os.environ.get("OLLAMA_NUM_CTX", "4096")),
        client_kwargs={"timeout": float(os.environ.get("OLLAMA_TIMEOUT_S", "600"))},
        **common,
    )


def get_judge_llm(temperature: float = 0.0) -> BaseChatModel:
    """The local Ollama judge model (``JUDGE_MODEL``, default qwen2.5:7b)."""
    return get_llm(
        "ollama",
        os.environ.get("JUDGE_MODEL", DEFAULT_MODELS["ollama"]),
        temperature,
        use_cache=True if os.environ.get("LLM_CACHE_DIR") else None,
    )


def model_id(llm: BaseChatModel) -> str:
    return str(getattr(llm, "model_name", None) or getattr(llm, "model", "unknown"))
