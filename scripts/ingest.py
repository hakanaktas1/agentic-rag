"""Ingest data/*.pdf into the persistent Qdrant store.

    python scripts/ingest.py            # all PDFs under data/
    python scripts/ingest.py a.pdf b.pdf
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.llm.embeddings import OllamaEmbedder
from src.observability import quiet_libraries
from src.pipeline import build_index


def main() -> None:
    quiet_libraries()
    args = sys.argv[1:]
    pdfs = [Path(a) for a in args] if args else sorted(Path("data").glob("*.pdf"))
    if not pdfs:
        print("No PDFs found.")
        return

    cfg = load_config()
    print(f"Ingesting {len(pdfs)} document(s) into .cache/qdrant ...\n")

    for pdf in pdfs:
        # One client per document; the persistent store allows a single client at a time.
        embedder = OllamaEmbedder(
            model=cfg.embedding.model,
            base_url=cfg.embedding.base_url,
            dim=cfg.embedding.dim,
        )
        t0 = time.time()
        document, index = build_index(pdf, embedder)
        print(
            f"  {pdf.name:38s} {len(document.all_chunks()):4d} chunks  "
            f"({time.time() - t0:5.1f}s)"
        )
        index.close()

    print("\nDone.")


if __name__ == "__main__":
    main()
