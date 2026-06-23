"""Qdrant hybrid index: dense + BM25 sparse with RRF fusion, fully local.

Dense vectors come from the embedder (or a cache); sparse vectors from FastEmbed BM25.
Persisted to disk when a path is given. The same interface as HybridIndex.
"""

from __future__ import annotations

from src.llm.embeddings import EmbeddingModel
from src.preprocessing.models import Chunk
from src.retrieval.index import ScoredChunk

_BM25_MODEL = "Qdrant/bm25"


class QdrantHybridIndex:
    def __init__(
        self,
        embedder: EmbeddingModel,
        *,
        collection: str = "documents",
        location: str = ":memory:",
        path: str | None = None,
        client=None,
        sparse_model=None,
    ) -> None:
        """
        Args:
            path: persist the collection to this directory (overrides location).
            client: shared QdrantClient (multi-document setups share one client
                because the persistent store allows a single client at a time).
            sparse_model: shared FastEmbed BM25 model to avoid reloading it.
        """
        self.embedder = embedder
        self.collection = collection
        self.location = location
        self.path = path
        self._chunks: list[Chunk] = []
        self._client = client
        self._owns_client = client is None
        self._sparse_model = sparse_model

    def _lazy_init(self) -> None:
        if self._client is None:
            from qdrant_client import QdrantClient

            self._client = (
                QdrantClient(path=self.path)
                if self.path
                else QdrantClient(location=self.location)
            )
        if self._sparse_model is None:
            from fastembed import SparseTextEmbedding

            self._sparse_model = SparseTextEmbedding(_BM25_MODEL)

    def has_collection(self, expected_count: int) -> bool:
        """True if a persisted collection already holds expected_count points."""
        self._lazy_init()
        try:
            return (
                self._client.collection_exists(self.collection)
                and self._client.count(self.collection).count == expected_count
            )
        except Exception:
            return False

    def attach(self, chunks: list[Chunk]) -> "QdrantHybridIndex":
        """Bind to an existing collection without re-upserting (vectors on disk)."""
        self._lazy_init()
        self._chunks = chunks
        return self

    def _sparse(self, texts: list[str]):
        from qdrant_client import models

        return [
            models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())
            for e in self._sparse_model.embed(texts)
        ]

    def build(
        self, chunks: list[Chunk], *, vectors: "list[list[float]] | None" = None
    ) -> "QdrantHybridIndex":
        """Create the dense + sparse collection. Skips work if already persisted."""
        from qdrant_client import models

        if not chunks:
            raise ValueError("Index needs at least one chunk.")
        self._lazy_init()
        self._chunks = chunks

        if self.has_collection(len(chunks)):
            return self

        corpus = [c.embedding_text for c in chunks]
        dense = vectors if vectors is not None else self.embedder.embed(corpus)
        sparse = self._sparse(corpus)

        if self._client.collection_exists(self.collection):
            self._client.delete_collection(self.collection)
        self._client.create_collection(
            self.collection,
            vectors_config={
                "dense": models.VectorParams(
                    size=len(dense[0]), distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        points = [
            models.PointStruct(
                id=i,
                vector={"dense": dense[i], "sparse": sparse[i]},
                payload={"chunk_idx": i},
            )
            for i in range(len(chunks))
        ]
        self._client.upsert(self.collection, points)
        return self

    @property
    def size(self) -> int:
        return len(self._chunks)

    def close(self) -> None:
        """Release the persistent directory lock (only if we own the client)."""
        if self._client is not None and self._owns_client:
            self._client.close()
            self._client = None

    def search(self, query: str, *, k: int = 5, pool: int = 20) -> list[ScoredChunk]:
        """Hybrid search: dense + sparse prefetch fused by Qdrant RRF."""
        from qdrant_client import models

        if self.size == 0:
            return []
        q_dense = self.embedder.embed_one(query)
        q_sparse = self._sparse([query])[0]

        res = self._client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(query=q_dense, using="dense", limit=pool),
                models.Prefetch(query=q_sparse, using="sparse", limit=pool),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=k,
            with_payload=True,
        )
        return [
            ScoredChunk(chunk=self._chunks[p.payload["chunk_idx"]], score=p.score)
            for p in res.points
        ]
