"""Inspect preprocessing output: section tree, sample chunks, and outline JSON.

    python scripts/inspect_preprocessing.py data/rag_lewis_2020.pdf
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.observability import quiet_libraries
from src.preprocessing.chunker import chunk_document
from src.preprocessing.loader import load_document
from src.preprocessing.models import Document, Node

quiet_libraries()


def print_tree(node: Node, indent: int = 0) -> None:
    if node.level > 0:
        flag = f"{len(node.chunks)} chunk" if node.is_leaf else "container"
        print(
            f"{'  ' * indent}L{node.level} p{node.page_start}-{node.page_end} "
            f"[{len(node.text):5d}c] [{flag:>10}]  {node.title[:50]}"
        )
    child_indent = indent + (1 if node.level > 0 else 0)
    for child in node.children:
        print_tree(child, child_indent)


def show_sample_chunks(doc: Document, n_sections: int = 3) -> None:
    leaves = [n for n in doc.all_nodes() if n.chunks]
    print(f"\n{'=' * 70}\nSAMPLE CHUNKS ({n_sections} sections)\n{'=' * 70}")
    for node in leaves[:n_sections]:
        print(f"\n{node.title}  ({len(node.chunks)} chunks, parent_id={node.id})")
        for ch in node.chunks:
            preview = ch.text[:160].replace("\n", " ")
            print(f"  {ch.id}  ({ch.token_count} tokens)")
            print(f"    context_prefix: {ch.context_prefix!r}")
            print(f"    text: {preview}...")


def main() -> None:
    pdf = sys.argv[1] if len(sys.argv) > 1 else "data/rag_lewis_2020.pdf"
    print(f"Parsing {pdf} ...")
    doc = chunk_document(load_document(pdf))

    all_chunks = doc.all_chunks()
    leaves = [n for n in doc.all_nodes() if n.is_leaf and n.text.strip()]
    tokens = [c.token_count for c in all_chunks]
    print(f"\n{'=' * 70}\nDOCUMENT SUMMARY\n{'=' * 70}")
    print(f"  doc_id    : {doc.doc_id}")
    print(f"  pages     : {doc.page_count}")
    print(f"  nodes     : {len(doc.all_nodes())}")
    print(f"  leaves    : {len(leaves)}")
    print(f"  chunks    : {len(all_chunks)}")
    if tokens:
        print(f"  tokens    : min={min(tokens)} avg={sum(tokens) // len(tokens)} max={max(tokens)}")

    print(f"\n{'=' * 70}\nSECTION TREE\n{'=' * 70}")
    print_tree(doc.root)
    show_sample_chunks(doc)

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    outline_path = out_dir / f"{doc.doc_id}.outline.json"
    outline_path.write_text(
        json.dumps(doc.root.outline_dict(with_chunks=False), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    chunks_path = out_dir / f"{doc.doc_id}.chunks.json"
    chunks_path.write_text(
        json.dumps(doc.root.outline_dict(with_chunks=True), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved {outline_path} and {chunks_path}")


if __name__ == "__main__":
    main()
