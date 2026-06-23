"""Parse a PDF into a Document tree with Docling.

Docling does not assign reliable heading levels, so depth is derived from the section
number prefix ("2.1" -> depth 2). Unnumbered headings go to the top level.
"""

from __future__ import annotations

import functools
import re
from pathlib import Path

from .models import Document, Node

_SECTION_NUM = re.compile(r"^\s*(\d+(?:\.\d+)*)\b")


def _depth_from_title(title: str) -> int:
    match = _SECTION_NUM.match(title)
    if not match:
        return 1
    return match.group(1).count(".") + 1


@functools.lru_cache(maxsize=8)
def _build_converter(do_ocr: bool):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = do_ocr
    opts.do_table_structure = True
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def _item_page(item) -> int:
    prov = getattr(item, "prov", None)
    return max(0, prov[0].page_no - 1) if prov else 0


def load_document(pdf_path: str | Path, *, do_ocr: bool = False) -> Document:
    """Parse a PDF into a section tree. Chunking happens separately in the chunker."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    try:
        result = _build_converter(do_ocr).convert(str(path))
        dl_doc = result.document
    except Exception as exc:
        raise RuntimeError(f"Failed to parse PDF ({path.name}): {exc}") from exc

    doc_id = path.stem
    root = Node(id=f"{doc_id}::root", title=doc_id, level=0, section_path=[])

    stack: dict[int, Node] = {0: root}
    current_leaf = root
    section_counter = 0
    page_count = getattr(dl_doc, "num_pages", lambda: 0)()

    for item, _ in dl_doc.iterate_items():
        label = str(getattr(item, "label", ""))
        text = (getattr(item, "text", "") or "").strip()

        if "section_header" in label and text:
            section_counter += 1
            depth = _depth_from_title(text)
            page = _item_page(item)
            parent = root
            for d in range(depth - 1, -1, -1):
                if d in stack:
                    parent = stack[d]
                    break
            node = Node(
                id=f"{doc_id}::s{section_counter}",
                title=text,
                level=depth,
                section_path=[*parent.section_path, text]
                if parent is not root
                else [text],
                page_start=page,
                page_end=page,
            )
            parent.children.append(node)
            stack[depth] = node
            for d in list(stack):
                if d > depth:
                    del stack[d]
            current_leaf = node

        elif text and label not in {"page_header", "page_footer"}:
            sep = "\n\n" if current_leaf.text else ""
            current_leaf.text += sep + text
            current_leaf.page_end = max(current_leaf.page_end, _item_page(item))

    if not root.children and not root.text:
        try:
            root.text = dl_doc.export_to_markdown()
        except Exception:
            root.text = ""

    page_count = page_count or _max_page(root) + 1
    return Document(
        doc_id=doc_id, source_path=str(path), page_count=page_count, root=root
    )


def _max_page(node: Node) -> int:
    return max((n.page_end for n in node.iter_nodes()), default=0)
