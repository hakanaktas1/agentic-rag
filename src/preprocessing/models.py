"""Core data models shared across preprocessing, retrieval and agents."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A retrievable text span inside a section."""

    id: str
    text: str
    context_prefix: str = ""
    parent_id: str
    page_start: int = 0
    page_end: int = 0
    token_count: int = 0

    @property
    def embedding_text(self) -> str:
        """Text used for indexing: contextual prefix prepended to the chunk body."""
        if self.context_prefix:
            return f"{self.context_prefix}\n\n{self.text}"
        return self.text


class Node(BaseModel):
    """A section in the document tree. Leaf nodes carry text and chunks."""

    id: str
    title: str
    level: int = 0
    section_path: list[str] = Field(default_factory=list)
    page_start: int = 0
    page_end: int = 0
    text: str = ""
    children: list["Node"] = Field(default_factory=list)
    chunks: list[Chunk] = Field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return not self.children

    @property
    def breadcrumb(self) -> str:
        return " › ".join(self.section_path) if self.section_path else self.title

    def iter_nodes(self) -> "list[Node]":
        nodes: list[Node] = [self]
        for child in self.children:
            nodes.extend(child.iter_nodes())
        return nodes

    def iter_chunks(self) -> list[Chunk]:
        chunks: list[Chunk] = list(self.chunks)
        for child in self.children:
            chunks.extend(child.iter_chunks())
        return chunks

    def outline_dict(self, *, with_chunks: bool = True) -> dict:
        """Nested dict of the subtree. Container nodes hold children, leaves hold chunks."""
        node: dict = {
            "id": self.id,
            "title": self.title,
            "level": self.level,
            "page_start": self.page_start,
            "page_end": self.page_end,
        }
        if self.children:
            node["children"] = [
                c.outline_dict(with_chunks=with_chunks) for c in self.children
            ]
        elif with_chunks and self.chunks:
            node["n_chunks"] = len(self.chunks)
            node["chunks"] = [
                {
                    "id": ch.id,
                    "token_count": ch.token_count,
                    "context_prefix": ch.context_prefix,
                    "text": ch.text,
                }
                for ch in self.chunks
            ]
        return node


class Document(BaseModel):
    """A parsed document: root tree plus metadata."""

    doc_id: str
    source_path: str
    page_count: int = 0
    root: Node

    def all_nodes(self) -> list[Node]:
        return self.root.iter_nodes()

    def all_chunks(self) -> list[Chunk]:
        return self.root.iter_chunks()


Node.model_rebuild()
