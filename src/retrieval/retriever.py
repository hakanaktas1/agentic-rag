"""Parent-child retrieval: search small chunks, return the full parent section."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.observability import traceable
from src.preprocessing.models import Chunk, Document, Node
from src.retrieval.index import HybridIndex


@dataclass
class RetrievedContext:
    """A retrieved section: the full parent text plus the chunks that matched."""

    node_id: str
    title: str
    breadcrumb: str
    text: str
    page_start: int
    page_end: int
    score: float
    supporting_chunk_ids: list[str] = field(default_factory=list)
    doc_id: str = ""

    @property
    def source(self) -> str:
        return f"{self.doc_id} › {self.breadcrumb}" if self.doc_id else self.breadcrumb


class Retriever:
    def __init__(
        self, document: Document, index: HybridIndex, *, max_context_chars: int = 6000
    ) -> None:
        self.document = document
        self.index = index
        self.max_context_chars = max_context_chars
        self._node_by_id: dict[str, Node] = {n.id: n for n in document.all_nodes()}

    def close(self) -> None:
        close = getattr(self.index, "close", None)
        if callable(close):
            close()

    @traceable(name="retriever.retrieve", run_type="retriever")
    def retrieve(
        self, query: str, *, k: int = 3, pool: int = 20
    ) -> list[RetrievedContext]:
        """Search chunks, then expand and merge matches up to their parent sections."""
        scored = self.index.search(query, k=pool, pool=pool)

        by_parent: dict[str, dict] = {}
        for sc in scored:
            entry = by_parent.setdefault(
                sc.chunk.parent_id, {"score": sc.score, "chunk_ids": []}
            )
            entry["score"] = max(entry["score"], sc.score)
            entry["chunk_ids"].append(sc.chunk.id)

        ranked = sorted(by_parent.items(), key=lambda kv: -kv[1]["score"])[:k]

        contexts: list[RetrievedContext] = []
        for pid, entry in ranked:
            node = self._node_by_id.get(pid)
            if node is None:
                continue
            text = node.text
            if len(text) > self.max_context_chars:
                text = text[: self.max_context_chars].rsplit(" ", 1)[0] + " […]"
            contexts.append(
                RetrievedContext(
                    node_id=node.id,
                    title=node.title,
                    breadcrumb=node.breadcrumb,
                    text=text,
                    page_start=node.page_start,
                    page_end=node.page_end,
                    score=entry["score"],
                    supporting_chunk_ids=entry["chunk_ids"],
                    doc_id=self.document.doc_id,
                )
            )
        return contexts


class MultiDocRetriever:
    """Searches every document and merges results by score.

    Cross-document RRF scores are not directly comparable, so the agent usually scopes
    a query to one document via `get`; this is the unscoped fallback.
    """

    def __init__(self, retrievers: dict[str, Retriever]) -> None:
        self.retrievers = retrievers

    def retrieve(
        self, query: str, *, k: int = 3, per_doc: int = 3
    ) -> list[RetrievedContext]:
        pooled: list[RetrievedContext] = []
        for retriever in self.retrievers.values():
            pooled.extend(retriever.retrieve(query, k=per_doc))
        pooled.sort(key=lambda c: -c.score)
        return pooled[:k]

    def document_ids(self) -> list[str]:
        return list(self.retrievers)

    def get(self, doc_id: str) -> Retriever | None:
        """Return one document's retriever, matching partial names."""
        if doc_id in self.retrievers:
            return self.retrievers[doc_id]
        for did, r in self.retrievers.items():
            if doc_id.lower() in did.lower():
                return r
        return None

    def close(self) -> None:
        for r in self.retrievers.values():
            r.close()
