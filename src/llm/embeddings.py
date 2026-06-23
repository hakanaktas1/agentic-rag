"""Embedding providers behind a common interface.

Default is local Ollama (qwen3-embedding). Since Ollama exposes an OpenAI-compatible
endpoint, switching to OpenAI is just a base_url/api_key change. All embedders return
L2-normalized vectors so cosine similarity reduces to a dot product.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable


@runtime_checkable
class EmbeddingModel(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_one(self, text: str) -> list[float]: ...


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return list(vec) if norm == 0 else [x / norm for x in vec]


class _OpenAICompatibleEmbedder:
    """Base for any provider speaking the OpenAI /v1/embeddings protocol."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None,
        api_key: str,
        dim: int,
        batch_size: int = 64,
    ) -> None:
        from openai import OpenAI

        from src.observability import maybe_wrap_openai

        self.model = model
        self.dim = dim
        self.batch_size = batch_size
        self._client = maybe_wrap_openai(OpenAI(base_url=base_url, api_key=api_key))

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = []
        safe = [t if t.strip() else " " for t in texts]
        try:
            for i in range(0, len(safe), self.batch_size):
                resp = self._client.embeddings.create(
                    model=self.model, input=safe[i : i + self.batch_size]
                )
                out.extend(_l2_normalize(d.embedding) for d in resp.data)
        except Exception as exc:
            raise RuntimeError(
                f"Embedding request failed ({self.model}): {exc}. "
                "Is Ollama running and the model pulled?"
            ) from exc
        return out

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


class OllamaEmbedder(_OpenAICompatibleEmbedder):
    """Local qwen3-embedding via Ollama."""

    def __init__(
        self,
        model: str = "qwen3-embedding:0.6b",
        *,
        base_url: str = "http://localhost:11434/v1",
        dim: int = 1024,
        batch_size: int = 64,
    ) -> None:
        super().__init__(
            model, base_url=base_url, api_key="ollama", dim=dim, batch_size=batch_size
        )


class OpenAIEmbedder(_OpenAICompatibleEmbedder):
    """OpenAI text-embedding-3 (requires OPENAI_API_KEY)."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        api_key: str | None = None,
        dim: int = 1536,
        batch_size: int = 64,
    ) -> None:
        import os

        super().__init__(
            model,
            base_url=None,
            api_key=api_key or os.environ.get("OPENAI_API_KEY", ""),
            dim=dim,
            batch_size=batch_size,
        )


class MockEmbedder:
    """Deterministic bag-of-words hash embedder for tests (no external service)."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]

    def embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in text.lower().split():
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        return _l2_normalize(vec)


def as_embed_fn(model: EmbeddingModel):
    """Adapt an embedder to the chunker's embed_fn signature."""

    def _fn(texts: Sequence[str]) -> list[list[float]]:
        return model.embed(texts)

    return _fn
