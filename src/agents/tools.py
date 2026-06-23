"""Tools the CLI orchestrator calls, wrapping retrieval and vision."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.preprocessing.models import Document, Node
from src.retrieval.retriever import RetrievedContext, Retriever

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_outline",
            "description": "Return the document's section hierarchy (titles + pages).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_document",
            "description": (
                "Hybrid search over the document; returns the full text of the most "
                "relevant sections. Use for factual answers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "k": {
                        "type": "integer",
                        "description": "Number of sections to return (1-5)",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "view_figure",
            "description": (
                "Inspect a PDF page as an image to answer figure/chart/table questions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Question about the page"},
                    "page": {"type": "integer", "description": "Page number (1-based)"},
                },
                "required": ["query", "page"],
            },
        },
    },
]


def _render_page(pdf_path: str | Path, page_no_1based: int, out_dir: Path) -> Path:
    import fitz

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"page_{page_no_1based}.png"
    if out_path.exists():
        return out_path
    doc = fitz.open(str(pdf_path))
    try:
        pix = doc[page_no_1based - 1].get_pixmap(matrix=fitz.Matrix(2, 2))
        pix.save(str(out_path))
    finally:
        doc.close()
    return out_path


class ToolExecutor:
    """Routes tool calls to the retriever/vision and accumulates retrieved context."""

    def __init__(
        self,
        document: Document,
        retriever: Retriever,
        *,
        llm: Any | None = None,
        pdf_path: str | Path | None = None,
        render_dir: str | Path = ".cache/figures",
    ) -> None:
        self.document = document
        self.retriever = retriever
        self.llm = llm
        self.pdf_path = pdf_path
        self.render_dir = Path(render_dir)
        self.gathered: dict[str, RetrievedContext] = {}

    def get_outline(self) -> str:
        lines: list[str] = []

        def walk(node: Node, depth: int) -> None:
            if node.level > 0:
                lines.append(f"{'  ' * (depth - 1)}- {node.title} (p.{node.page_start + 1})")
            for child in node.children:
                walk(child, depth + 1)

        walk(self.document.root, 0)
        return "\n".join(lines)

    def search_document(self, query: str, k: int = 3) -> str:
        contexts = self.retriever.retrieve(query, k=max(1, min(k, 5)))
        if not contexts:
            return "No results found."
        for c in contexts:
            self.gathered[c.node_id] = c
        return "\n\n".join(
            f"### [{c.breadcrumb}] (p.{c.page_start + 1})\n{c.text.strip()}"
            for c in contexts
        )

    def view_figure(self, query: str, page: int) -> str:
        if self.llm is None or self.pdf_path is None:
            return "Figure inspection is disabled in this session."
        try:
            img = _render_page(self.pdf_path, page, self.render_dir)
            return self.llm.ask_image(f"Looking at page {page} of the document: {query}", img)
        except Exception as exc:
            return f"Figure inspection failed: {exc}"

    def dispatch(self, name: str, arguments: str) -> str:
        try:
            args = json.loads(arguments) if arguments else {}
        except json.JSONDecodeError:
            return f"Invalid argument JSON: {arguments!r}"

        if name == "get_outline":
            return self.get_outline()
        if name == "search_document":
            return self.search_document(args.get("query", ""), args.get("k", 3))
        if name == "view_figure":
            return self.view_figure(args.get("query", ""), args.get("page", 1))
        return f"Unknown tool: {name}"
