"""In-memory hybrid index (dense cosine + BM25, fused with RRF).

Used by tests and as a lightweight fallback; the production path is qdrant_index.
"""

from __future__ import annotations

from dataclasses import dataclass

import bm25s
import numpy as np

from src.llm.embeddings import EmbeddingModel
from src.preprocessing.models import Chunk


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None


class HybridIndex:
    def __init__(self, embedder: EmbeddingModel, *, rrf_k: int = 60) -> None:
        self.embedder = embedder
        self.rrf_k = rrf_k
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None
        self._bm25: bm25s.BM25 | None = None

    def build(
        self, chunks: list[Chunk], *, vectors: np.ndarray | None = None
    ) -> "HybridIndex":
        """Build the dense + sparse index. Precomputed vectors skip embedding."""
        if not chunks:
            raise ValueError("Index needs at least one chunk.")
        self._chunks = chunks
        corpus = [c.embedding_text for c in chunks]

        if vectors is not None:
            if len(vectors) != len(chunks):
                raise ValueError("Vector count does not match chunk count.")
            self._matrix = np.asarray(vectors, dtype=np.float32)
        else:
            self._matrix = np.asarray(self.embedder.embed(corpus), dtype=np.float32)

        tokens = bm25s.tokenize(corpus, stopwords="en", show_progress=False)
        self._bm25 = bm25s.BM25()
        self._bm25.index(tokens, show_progress=False)
        return self

    @property
    def size(self) -> int:
        return len(self._chunks)

    def _dense_ranking(self, query: str, k: int) -> list[int]:
        assert self._matrix is not None
        q = np.asarray(self.embedder.embed_one(query), dtype=np.float32)
        return np.argsort(-(self._matrix @ q))[:k].tolist()

    def _sparse_ranking(self, query: str, k: int) -> list[int]:
        assert self._bm25 is not None
        q_tokens = bm25s.tokenize(query, stopwords="en", show_progress=False)
        results, _ = self._bm25.retrieve(
            q_tokens, k=min(k, self.size), show_progress=False
        )
        return [int(i) for i in results[0]]

    def search(self, query: str, *, k: int = 5, pool: int = 20) -> list[ScoredChunk]:
        """Fuse dense and sparse rankings with Reciprocal Rank Fusion."""
        if self.size == 0:
            return []
        pool = min(pool, self.size)
        dense = self._dense_ranking(query, pool)
        sparse = self._sparse_ranking(query, pool)

        dense_rank = {idx: r for r, idx in enumerate(dense)}
        sparse_rank = {idx: r for r, idx in enumerate(sparse)}

        fused: dict[int, float] = {}
        for ranks in (dense_rank, sparse_rank):
            for idx, r in ranks.items():
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (self.rrf_k + r)

        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [
            ScoredChunk(
                chunk=self._chunks[idx],
                score=score,
                dense_rank=dense_rank.get(idx),
                sparse_rank=sparse_rank.get(idx),
            )
            for idx, score in ranked
        ]
