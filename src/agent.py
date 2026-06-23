"""Multi-document agent built with LangChain create_agent (LangGraph Studio compatible).

Loads every document in the corpus and exposes retrieval/outline/vision/validation as
tools. retrieve_context can scope to one document for accurate grounding.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.tools import ToolExecutor
from src.agents.validator import Validator
from src.config import load_config
from src.llm.client import LLMClient
from src.observability import quiet_libraries, setup_tracing
from src.pipeline import build_corpus

quiet_libraries()
_cfg = load_config()
setup_tracing(_cfg)

_DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
_pdfs = sorted(_DATA_DIR.glob("*.pdf"))

_corpus, _documents, _paths = build_corpus(_pdfs, config=_cfg)
_llm = LLMClient(_cfg)
_validator = Validator(_llm)

_executors: dict[str, ToolExecutor] = {
    doc_id: ToolExecutor(
        _documents[doc_id], _corpus.retrievers[doc_id], llm=_llm, pdf_path=_paths[doc_id]
    )
    for doc_id in _documents
}

# Friendly title (drop the hash suffix) -> doc_id.
_titles = {doc_id.rsplit("_", 1)[0]: doc_id for doc_id in _documents}

# Sections retrieved this turn, so cross_check can reuse them without searching again.
_retrieved: dict = {}
_RETRIEVED_CAP = 8


def _resolve(name: str) -> str | None:
    if name in _documents:
        return name
    for title, doc_id in _titles.items():
        if name.lower() in title.lower() or name.lower() in doc_id.lower():
            return doc_id
    return None


@tool
def list_documents() -> str:
    """List the documents available to answer questions about (with section counts)."""
    return "\n".join(
        f"- {title} ({len(_documents[doc_id].all_nodes())} sections, "
        f"{_documents[doc_id].page_count} pages)"
        for title, doc_id in _titles.items()
    )


@tool(response_format="content_and_artifact")
def retrieve_context(query: str, document: str = ""):
    """Search for the most relevant sections (full text), tagged with source document.

    If the question is about a SPECIFIC document, pass its name (from list_documents)
    as `document` to scope the search to that document only — this is more accurate.
    Leave `document` empty ONLY for genuinely cross-document questions. Prefer a
    single well-formed query.
    """
    if document and (scoped := _corpus.get(document)) is not None:
        contexts = scoped.retrieve(query, k=4)
    else:
        contexts = _corpus.retrieve(query, k=4)
    if not contexts:
        return "No relevant sections found.", []
    for c in contexts:
        _retrieved[f"{c.doc_id}:{c.node_id}"] = c
    while len(_retrieved) > _RETRIEVED_CAP:
        _retrieved.pop(next(iter(_retrieved)))
    serialized = "\n\n".join(
        f"[{c.source}] (p.{c.page_start + 1})\n{c.text.strip()}" for c in contexts
    )
    artifact = [{"document": c.doc_id, "section": c.breadcrumb} for c in contexts]
    return serialized, artifact


@tool
def get_outline(document: str) -> str:
    """Return the section hierarchy of a specific document (partial names work)."""
    doc_id = _resolve(document)
    if doc_id is None:
        return f"Document '{document}' not found. Call list_documents first."
    return _executors[doc_id].get_outline()


@tool
def view_figure(document: str, query: str, page: int) -> str:
    """Inspect a page image of a document to answer a figure/chart question (1-based page)."""
    doc_id = _resolve(document)
    if doc_id is None:
        return f"Document '{document}' not found. Call list_documents first."
    return _executors[doc_id].view_figure(query, page)


@tool
def cross_check(question: str, answer: str) -> str:
    """Validate a drafted answer against the sources retrieved this turn (no new search).

    Returns the grounding verdict, confidence and any unsupported claims. Call at most
    once, right before the final answer.
    """
    contexts = list(_retrieved.values()) or _corpus.retrieve(question, k=4)
    result = _validator.check(question, answer, contexts)
    return (
        f"grounded={result.grounded} confidence={result.confidence:.2f} "
        f"issues={result.issues or 'none'}"
    )


_SYSTEM_PROMPT = """You are a question-answering agent over a COLLECTION of documents
(research papers). You answer using ONLY the provided tools.

Strategy:
1. If you are unsure which document is relevant, call list_documents.
2. Identify the target document. If the question is about ONE document (it names or
   clearly refers to a specific paper), pass that document name to retrieve_context
   so the search is SCOPED to it — this is far more accurate. Only leave the document
   empty for genuinely cross-document questions. Prefer a SINGLE well-formed query.
3. Use get_outline(document) to inspect one document's structure when needed.
4. For figure/chart/table image questions, call view_figure(document, page).
5. Before your FINAL answer, call cross_check EXACTLY ONCE to verify grounding.

Efficiency rules:
- Do NOT repeat a search you already did. Retrieved sections stay available.
- cross_check reuses already-retrieved sources; do not retrieve again for it.

Answer rules:
- Base every claim ONLY on retrieved content. Never invent facts.
- Cite the SOURCE DOCUMENT and section, e.g. "(see: lost_in_the_middle › 2.2 Models)".
- If no document contains the answer, say so explicitly.
- Keep the final answer concise and accurate."""


_model = ChatOpenAI(
    model=_cfg.chat_model,
    base_url=_cfg.base_url,
    api_key=_cfg.openrouter_api_key,
    temperature=0,
)

# Short-term (thread-level) memory for direct use. Under langgraph dev the platform
# provides its own persistence, so we skip the checkpointer there.
_checkpointer = None if "langgraph_api" in sys.modules else InMemorySaver()

agent = create_agent(
    _model,
    tools=[list_documents, retrieve_context, get_outline, view_figure, cross_check],
    system_prompt=_SYSTEM_PROMPT,
    middleware=[ModelCallLimitMiddleware(run_limit=8, exit_behavior="end")],
    checkpointer=_checkpointer,
)
