"""Splits leaf sections into retrievable chunks with a contextual prefix.

If an embedder is supplied, sentences are split at semantic boundaries; otherwise
they are packed deterministically to a token target.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from .models import Chunk, Document, Node

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[0-9])")

_NOISE_SECTION = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\s+)?(?:references|bibliography|acknowledge?ments?)\s*$",
    re.IGNORECASE,
)

EmbedFn = Callable[[Sequence[str]], "Sequence[Sequence[float]]"]


def is_noise_section(title: str) -> bool:
    """Skip references/bibliography/acknowledgments — noise for QA."""
    return bool(_NOISE_SECTION.match(title.strip()))


def count_tokens(text: str) -> int:
    try:
        import tiktoken

        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return int(len(text.split()) * 1.3) + 1


def split_sentences(text: str) -> list[str]:
    parts = _SENT_SPLIT.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    import math

    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _semantic_breakpoints(
    sentences: list[str], embed_fn: EmbedFn, *, percentile: float = 90.0
) -> set[int]:
    """Cut points where adjacent-sentence similarity drops below a percentile."""
    if len(sentences) < 3:
        return set()
    vecs = embed_fn(sentences)
    distances = [1.0 - _cosine(vecs[i], vecs[i + 1]) for i in range(len(vecs) - 1)]
    if not distances:
        return set()
    ordered = sorted(distances)
    idx = min(len(ordered) - 1, int(percentile / 100.0 * len(ordered)))
    threshold = ordered[idx]
    return {i + 1 for i, d in enumerate(distances) if d > threshold}


def _pack_sentences(
    sentences: list[str],
    *,
    target_tokens: int,
    max_tokens: int,
    min_tokens: int,
    breakpoints: set[int],
) -> list[str]:
    chunks: list[str] = []
    cur: list[str] = []
    cur_tok = 0

    for i, sent in enumerate(sentences):
        stok = count_tokens(sent)
        if stok > max_tokens:
            if cur:
                chunks.append(" ".join(cur))
                cur, cur_tok = [], 0
            chunks.extend(_hard_split(sent, max_tokens))
            continue

        would_overflow = cur_tok + stok > max_tokens
        reached_target = cur_tok >= target_tokens
        at_boundary = (not breakpoints) or (i in breakpoints)

        if cur and (would_overflow or (reached_target and at_boundary)):
            chunks.append(" ".join(cur))
            cur, cur_tok = [], 0

        cur.append(sent)
        cur_tok += stok

    if cur:
        chunks.append(" ".join(cur))

    # Merge a too-small trailing chunk. Pop first so the negative index stays valid.
    if len(chunks) >= 2 and count_tokens(chunks[-1]) < min_tokens:
        last = chunks.pop()
        chunks[-1] = chunks[-1] + " " + last
    return chunks


def _hard_split(text: str, max_tokens: int) -> list[str]:
    words = text.split()
    out, cur = [], []
    for w in words:
        cur.append(w)
        if count_tokens(" ".join(cur)) >= max_tokens:
            out.append(" ".join(cur))
            cur = []
    if cur:
        out.append(" ".join(cur))
    return out


def chunk_node(
    node: Node,
    doc_id: str,
    *,
    target_tokens: int = 256,
    max_tokens: int = 512,
    min_tokens: int = 100,
    embed_fn: EmbedFn | None = None,
) -> list[Chunk]:
    """Split a leaf node's text into chunks. Sections under max_tokens stay whole."""
    text = node.text.strip()
    if not text:
        return []

    prefix = node.breadcrumb
    if count_tokens(text) <= max_tokens:
        texts = [text]
    else:
        sentences = split_sentences(text)
        breakpoints = _semantic_breakpoints(sentences, embed_fn) if embed_fn else set()
        texts = _pack_sentences(
            sentences,
            target_tokens=target_tokens,
            max_tokens=max_tokens,
            min_tokens=min_tokens,
            breakpoints=breakpoints,
        )

    return [
        Chunk(
            id=f"{node.id}::c{i}",
            text=body,
            context_prefix=prefix,
            parent_id=node.id,
            page_start=node.page_start,
            page_end=node.page_end,
            token_count=count_tokens(body),
        )
        for i, body in enumerate(texts)
    ]


def chunk_document(
    doc: Document,
    *,
    target_tokens: int = 256,
    max_tokens: int = 512,
    min_tokens: int = 100,
    embed_fn: EmbedFn | None = None,
) -> Document:
    """Chunk every leaf section in place and return the document."""
    for node in doc.all_nodes():
        if not node.is_leaf:
            continue
        if node.text.strip() and not is_noise_section(node.title):
            node.chunks = chunk_node(
                node,
                doc.doc_id,
                target_tokens=target_tokens,
                max_tokens=max_tokens,
                min_tokens=min_tokens,
                embed_fn=embed_fn,
            )
        else:
            node.chunks = []
    return doc
