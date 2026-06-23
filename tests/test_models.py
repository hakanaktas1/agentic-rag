from __future__ import annotations

from src.preprocessing.models import Chunk, Document, Node


def _sample_doc() -> Document:
    leaf = Node(
        id="d::s2",
        title="2.1 Models",
        level=2,
        section_path=["2 Methods", "2.1 Models"],
        text="Section text.",
        chunks=[
            Chunk(
                id="d::s2::c0",
                text="chunk body",
                context_prefix="2 Methods › 2.1 Models",
                parent_id="d::s2",
                token_count=2,
            )
        ],
    )
    container = Node(id="d::s1", title="2 Methods", level=1, children=[leaf])
    root = Node(id="d::root", title="d", level=0, children=[container])
    return Document(doc_id="d", source_path="d.pdf", page_count=5, root=root)


def test_embedding_text_combines_prefix_and_body() -> None:
    chunk = Chunk(id="c", text="body", context_prefix="A › B", parent_id="p")
    assert chunk.embedding_text == "A › B\n\nbody"


def test_embedding_text_without_prefix() -> None:
    chunk = Chunk(id="c", text="body", context_prefix="", parent_id="p")
    assert chunk.embedding_text == "body"


def test_breadcrumb_uses_section_path() -> None:
    node = Node(id="n", title="2.1 Models", section_path=["2 Methods", "2.1 Models"])
    assert node.breadcrumb == "2 Methods › 2.1 Models"


def test_is_leaf() -> None:
    parent = Node(id="p", title="P", children=[Node(id="c", title="C")])
    assert parent.is_leaf is False
    assert parent.children[0].is_leaf is True


def test_all_chunks_and_nodes_traversal() -> None:
    doc = _sample_doc()
    assert len(doc.all_nodes()) == 3  # root + container(2 Methods) + leaf(2.1 Models)
    assert len(doc.all_chunks()) == 1
    assert doc.all_chunks()[0].parent_id == "d::s2"


def test_outline_dict_excludes_chunks_when_requested() -> None:
    doc = _sample_doc()
    outline = doc.root.outline_dict(with_chunks=False)
    assert "chunks" not in str(outline)
    assert outline["children"][0]["title"] == "2 Methods"
    assert outline["children"][0]["children"][0]["title"] == "2.1 Models"
