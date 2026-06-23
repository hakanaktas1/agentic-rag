"""Loads settings from config.json (gitignored; holds the API keys)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

_DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config.json"


@dataclass
class EmbeddingConfig:
    provider: str = "ollama"
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen3-embedding:0.6b"
    dim: int = 1024


@dataclass
class Config:
    openrouter_api_key: str = ""
    base_url: str = "https://openrouter.ai/api/v1"
    chat_model: str = "deepseek/deepseek-v4-flash"
    vision_model: str = "google/gemini-2.5-flash"
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    langsmith_api_key: str = ""
    langsmith_project: str = "agentic-doc-qa"

    @property
    def has_api_key(self) -> bool:
        return self.openrouter_api_key.startswith("sk-or-")

    @property
    def has_langsmith(self) -> bool:
        return bool(self.langsmith_api_key.strip())


def load_config(path: str | Path | None = None) -> Config:
    cfg_path = Path(path) if path else _DEFAULT_PATH
    if not cfg_path.exists():
        return Config()

    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    emb = raw.get("embedding", {})
    return Config(
        openrouter_api_key=raw.get("openrouter_api_key", ""),
        base_url=raw.get("base_url", "https://openrouter.ai/api/v1"),
        chat_model=raw.get("chat_model", "deepseek/deepseek-v4-flash"),
        vision_model=raw.get("vision_model", "google/gemini-2.5-flash"),
        langsmith_api_key=raw.get("langsmith_api_key", ""),
        langsmith_project=raw.get("langsmith_project", "agentic-doc-qa"),
        embedding=EmbeddingConfig(
            provider=emb.get("provider", "ollama"),
            base_url=emb.get("base_url", "http://localhost:11434/v1"),
            model=emb.get("model", "qwen3-embedding:0.6b"),
            dim=emb.get("dim", 1024),
        ),
    )
