"""Retrieval tests using MockEmbedder and the in-memory HybridIndex (no services)."""

from __future__ import annotations

from src.llm.embeddings import MockEmbedder
from src.preprocessing.models import Chunk, Document, Node
from src.retrieval.index import HybridIndex
from src.retrieval.retriever import MultiDocRetriever, Retriever


def _chunk(cid: str, text: str, parent: str = "p") -> Chunk:
    return Chunk(id=cid, text=text, parent_id=parent, token_count=len(text.split()))


def test_mock_embedder_normalized_and_deterministic() -> None:
    emb = MockEmbedder(dim=32)
    v1 = emb.embed_one("retrieval augmented generation")
    v2 = emb.embed_one("retrieval augmented generation")
    assert v1 == v2
    assert abs(sum(x * x for x in v1) ** 0.5 - 1.0) < 1e-6


def test_hybrid_search_ranks_relevant_chunk_first() -> None:
    chunks = [
        _chunk("c0", "multi head attention uses eight parallel heads"),
        _chunk("c1", "the model was trained with the adam optimizer"),
        _chunk("c2", "bleu score on english to german translation task"),
    ]
    index = HybridIndex(MockEmbedder(dim=64)).build(chunks)
    result = index.search("how many attention heads are used", k=1)
    assert result[0].chunk.id == "c0"


def _single_doc() -> Document:
    leaf = Node(
        id="d::s1",
        title="3.2 Attention",
        level=2,
        section_path=["3 Model", "3.2 Attention"],
        text="Full section text: the model employs eight attention heads, h=8.",
        chunks=[_chunk("d::s1::c0", "eight attention heads h=8", parent="d::s1")],
    )
    root = Node(id="d::root", title="d", children=[leaf])
    return Document(doc_id="docA", source_path="a.pdf", root=root)


def test_retriever_expands_chunk_to_parent_section() -> None:
    doc = _single_doc()
    index = HybridIndex(MockEmbedder()).build(doc.all_chunks())
    retriever = Retriever(doc, index)
    ctx = retriever.retrieve("attention heads", k=1)
    assert ctx[0].node_id == "d::s1"
    assert "Full section text" in ctx[0].text
    assert ctx[0].doc_id == "docA"


def test_parent_text_truncated_to_cap() -> None:
    long_text = "word " * 5000
    leaf = Node(
        id="d::s1", title="1 X", section_path=["1 X"], text=long_text,
        chunks=[_chunk("d::s1::c0", "word word word", parent="d::s1")],
    )
    doc = Document(doc_id="docA", source_path="a.pdf", root=Node(id="r", title="d", children=[leaf]))
    index = HybridIndex(MockEmbedder()).build(doc.all_chunks())
    retriever = Retriever(doc, index, max_context_chars=500)
    ctx = retriever.retrieve("word", k=1)
    assert len(ctx[0].text) <= 520


def _two_doc_corpus() -> MultiDocRetriever:
    def build(doc_id: str, text: str) -> Retriever:
        leaf = Node(id=f"{doc_id}::s1", title="1 X", section_path=["1 X"], text=text,
                    chunks=[_chunk(f"{doc_id}::s1::c0", text, parent=f"{doc_id}::s1")])
        doc = Document(doc_id=doc_id, source_path=f"{doc_id}.pdf",
                       root=Node(id=f"{doc_id}::r", title=doc_id, children=[leaf]))
        return Retriever(doc, HybridIndex(MockEmbedder()).build(doc.all_chunks()))

    return MultiDocRetriever({
        "transformer_paper": build("transformer_paper", "multi head attention with eight heads"),
        "rag_paper": build("rag_paper", "dense passage retriever and bart generator"),
    })


def test_multidoc_scoped_retrieval_targets_named_document() -> None:
    multi = _two_doc_corpus()
    scoped = multi.get("rag")
    assert scoped is not None
    ctx = scoped.retrieve("dense passage retriever", k=1)
    assert ctx[0].doc_id == "rag_paper"


def test_multidoc_lists_document_ids() -> None:
    multi = _two_doc_corpus()
    assert set(multi.document_ids()) == {"transformer_paper", "rag_paper"}
    assert multi.get("no_such_doc") is None
