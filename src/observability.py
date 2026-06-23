"""Optional LangSmith tracing and third-party log suppression.

When a langsmith key is present, LLM/embedding calls and agent steps are traced.
Without it everything is a no-op.
"""

from __future__ import annotations

import logging
import os
import warnings
from typing import Any

_TRACING_ENABLED = False

_NOISY_LOGGERS = (
    "docling",
    "docling_core",
    "bm25s",
    "RapidOCR",
    "rapidocr",
    "fastembed",
    "qdrant_client",
    "httpx",
    "urllib3",
    "sentence_transformers",
    "transformers",
)


def quiet_libraries() -> None:
    """Silence noisy third-party logs and progress bars."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("DOCLING_DISABLE_PROGRESS", "1")
    warnings.filterwarnings("ignore", message="Cannot enable progress bars")
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)


def setup_tracing(config: Any) -> bool:
    """Enable LangSmith tracing from config. Returns True if enabled."""
    global _TRACING_ENABLED
    if not getattr(config, "has_langsmith", False):
        return False
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = config.langsmith_api_key
    os.environ["LANGSMITH_PROJECT"] = config.langsmith_project
    _TRACING_ENABLED = True
    return True


def maybe_wrap_openai(client: Any) -> Any:
    """Wrap an OpenAI client for tracing when enabled, otherwise return it as-is."""
    if not _TRACING_ENABLED:
        return client
    try:
        from langsmith.wrappers import wrap_openai

        return wrap_openai(client)
    except Exception:
        return client


def traceable(func=None, **kwargs):
    """langsmith.traceable with a no-op fallback when langsmith is unavailable."""

    def decorator(fn):
        try:
            from langsmith import traceable as _lst

            return _lst(**kwargs)(fn)
        except Exception:
            return fn

    return decorator(func) if callable(func) else decorator
