from __future__ import annotations

from src.preprocessing.chunker import chunk_node, count_tokens, is_noise_section
from src.preprocessing.models import Node


def _node(text: str, title: str = "1 Introduction") -> Node:
    return Node(id="d::s1", title=title, section_path=[title], text=text)


def test_short_section_single_chunk() -> None:
    chunks = chunk_node(_node("A short section. Only two short sentences here."), "d")
    assert len(chunks) == 1


def test_long_section_respects_max_tokens() -> None:
    text = " ".join(
        f"Sentence {i} explains a distinct idea about transformers here." for i in range(80)
    )
    chunks = chunk_node(_node(text), "d", target_tokens=256, max_tokens=512)
    assert len(chunks) >= 2
    assert all(c.token_count <= 512 for c in chunks)


def test_no_duplication_or_content_loss() -> None:
    # Regression for the min-floor merge index-shift bug.
    text = " ".join(f"AAA{i}ZZZ is a unique marker sentence in the text." for i in range(120))
    chunks = chunk_node(_node(text), "d")
    joined = " ".join(c.text for c in chunks)
    for i in range(120):
        assert joined.count(f"AAA{i}ZZZ") == 1


def test_contextual_prefix_in_embedding_text() -> None:
    node = Node(
        id="d::s1",
        title="2.1 Models",
        section_path=["2 Methods", "2.1 Models"],
        text="A long body. " * 200,
    )
    chunks = chunk_node(node, "d")
    assert chunks[0].context_prefix == "2 Methods › 2.1 Models"
    assert chunks[0].context_prefix in chunks[0].embedding_text


def test_noise_sections_detected() -> None:
    assert is_noise_section("References")
    assert is_noise_section("8 References")
    assert is_noise_section("Acknowledgments")
    assert is_noise_section("Bibliography")
    assert not is_noise_section("2 Methods")
    assert not is_noise_section("3.2 Attention")


def test_count_tokens_positive() -> None:
    assert count_tokens("hello world transformers") > 0
    assert count_tokens("") >= 0
