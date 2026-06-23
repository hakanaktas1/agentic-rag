"""Top-level wiring: build a single-document orchestrator or a multi-document corpus.

Parse and embeddings are cached to disk and the Qdrant collection persists, so a
document is processed at most once.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from src.agents.orchestrator import Orchestrator
from src.config import Config, load_config
from src.llm.client import LLMClient
from src.llm.embeddings import EmbeddingModel, OllamaEmbedder, as_embed_fn
from src.preprocessing.chunker import chunk_document
from src.preprocessing.loader import load_document
from src.preprocessing.models import Document
from src.retrieval.qdrant_index import QdrantHybridIndex
from src.retrieval.retriever import MultiDocRetriever, Retriever


def _doc_id(pdf_path: Path) -> str:
    """Stable cache id from the file name and a content hash."""
    h = hashlib.md5(pdf_path.read_bytes()).hexdigest()[:8]
    return f"{pdf_path.stem}_{h}"


def build_index(
    pdf_path: str | Path,
    embedder: EmbeddingModel,
    *,
    cache_dir: str | Path = ".cache",
    semantic: bool = False,
    use_cache: bool = True,
) -> tuple[Document, QdrantHybridIndex]:
    """Build (or load from cache) a Document and its persistent Qdrant index."""
    path = Path(pdf_path)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    doc_id = _doc_id(path)
    doc_cache = cache / f"{doc_id}.doc.json"
    qdrant_path = str(cache / "qdrant")

    index = QdrantHybridIndex(embedder, collection=doc_id, path=qdrant_path)

    document = None
    if use_cache and doc_cache.exists():
        document = Document.model_validate_json(doc_cache.read_text(encoding="utf-8"))
        if index.has_collection(len(document.all_chunks())):
            index.attach(document.all_chunks())
            return document, index

    if document is None:
        embed_fn = as_embed_fn(embedder) if semantic else None
        document = chunk_document(load_document(path), embed_fn=embed_fn)
        doc_cache.write_text(document.model_dump_json(), encoding="utf-8")
    index.build(document.all_chunks())
    return document, index


def build_system(
    pdf_path: str | Path,
    *,
    config: Config | None = None,
    semantic: bool = False,
    use_cache: bool = True,
) -> Orchestrator:
    """Build a single-document orchestrator (the CLI entry point)."""
    cfg = config or load_config()
    embedder = OllamaEmbedder(
        model=cfg.embedding.model,
        base_url=cfg.embedding.base_url,
        dim=cfg.embedding.dim,
    )
    document, index = build_index(
        pdf_path, embedder, semantic=semantic, use_cache=use_cache
    )
    retriever = Retriever(document, index)
    return Orchestrator(document, retriever, LLMClient(cfg), pdf_path=str(pdf_path))


def build_corpus(
    pdf_paths: list[str | Path],
    *,
    config: Config | None = None,
    cache_dir: str | Path = ".cache",
) -> tuple[MultiDocRetriever, dict[str, Document], dict[str, str]]:
    """Build a multi-document retriever. All collections share one client and BM25 model
    because the persistent store allows a single client at a time.
    """
    from fastembed import SparseTextEmbedding
    from qdrant_client import QdrantClient

    cfg = config or load_config()
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    embedder = OllamaEmbedder(
        model=cfg.embedding.model,
        base_url=cfg.embedding.base_url,
        dim=cfg.embedding.dim,
    )
    client = QdrantClient(path=str(cache / "qdrant"))
    sparse_model = SparseTextEmbedding("Qdrant/bm25")

    retrievers: dict[str, Retriever] = {}
    documents: dict[str, Document] = {}
    paths: dict[str, str] = {}

    for pdf_path in pdf_paths:
        path = Path(pdf_path)
        doc_id = _doc_id(path)
        doc_cache = cache / f"{doc_id}.doc.json"

        if doc_cache.exists():
            document = Document.model_validate_json(
                doc_cache.read_text(encoding="utf-8")
            )
        else:
            document = chunk_document(load_document(path))
            doc_cache.write_text(document.model_dump_json(), encoding="utf-8")

        index = QdrantHybridIndex(
            embedder, collection=doc_id, client=client, sparse_model=sparse_model
        )
        if index.has_collection(len(document.all_chunks())):
            index.attach(document.all_chunks())
        else:
            index.build(document.all_chunks())

        retrievers[doc_id] = Retriever(document, index)
        documents[doc_id] = document
        paths[doc_id] = str(path)

    return MultiDocRetriever(retrievers), documents, paths
