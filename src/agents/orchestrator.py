"""Tool-calling orchestrator with a validation feedback loop (CLI entry point)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.agents.tools import TOOL_SCHEMAS, ToolExecutor
from src.agents.validator import ValidationResult, Validator
from src.observability import traceable
from src.preprocessing.models import Document
from src.retrieval.retriever import Retriever

_ORCHESTRATOR_SYSTEM = """You are a document question-answering agent. You answer
questions about a single long document using ONLY the provided tools.

Strategy (mimic how a human reads a document):
1. If unsure where the answer is, call get_outline to see the document structure.
2. Call search_document to retrieve the relevant section(s). You may search more
   than once with refined queries.
3. For questions about a figure, chart, table image or visual layout, call
   view_figure with the relevant page number.
4. Once you have enough evidence, write a concise, accurate answer.

Rules:
- Base every claim ONLY on retrieved content. Never invent facts.
- Always cite the section title(s) you used, e.g. "(see: 3.2.2 Multi-Head Attention)".
- If the document does not contain the answer, say so explicitly.
- Keep the final answer focused and short."""


@dataclass
class AgentAnswer:
    question: str
    answer: str
    citations: list[str] = field(default_factory=list)
    validation: ValidationResult | None = None
    trace: list[str] = field(default_factory=list)


class Orchestrator:
    def __init__(
        self,
        document: Document,
        retriever: Retriever,
        llm: Any,
        *,
        pdf_path: str | Path | None = None,
        max_steps: int = 6,
        max_retries: int = 1,
    ) -> None:
        self.document = document
        self.retriever = retriever
        self.llm = llm
        self.pdf_path = pdf_path
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.validator = Validator(llm)

    def close(self) -> None:
        self.retriever.close()

    @traceable(name="orchestrator.answer", run_type="chain")
    def answer(self, question: str) -> AgentAnswer:
        """Run the tool loop, validate, and retry once if the answer isn't grounded."""
        executor = ToolExecutor(
            self.document, self.retriever, llm=self.llm, pdf_path=self.pdf_path
        )
        trace: list[str] = []
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _ORCHESTRATOR_SYSTEM},
            {"role": "user", "content": question},
        ]

        draft = self._run_tool_loop(messages, executor, trace)
        contexts = list(executor.gathered.values())
        validation = self.validator.check(question, draft, contexts)

        retries = 0
        while not validation.grounded and retries < self.max_retries:
            retries += 1
            trace.append(f"validation retry {retries}: {validation.feedback}")
            messages.append({"role": "assistant", "content": draft})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"A validator found issues with your answer: {validation.feedback}. "
                        f"Issues: {validation.issues}. Search again if needed and produce a "
                        "corrected, source-grounded answer."
                    ),
                }
            )
            draft = self._run_tool_loop(messages, executor, trace)
            contexts = list(executor.gathered.values())
            validation = self.validator.check(question, draft, contexts)

        return AgentAnswer(
            question=question,
            answer=draft,
            citations=[c.breadcrumb for c in contexts],
            validation=validation,
            trace=trace,
        )

    def _run_tool_loop(
        self, messages: list[dict], executor: ToolExecutor, trace: list[str]
    ) -> str:
        for _ in range(self.max_steps):
            msg = self.llm.chat(messages, tools=TOOL_SCHEMAS)
            tool_calls = getattr(msg, "tool_calls", None)
            if not tool_calls:
                return msg.content or ""

            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )
            for tc in tool_calls:
                result = executor.dispatch(tc.function.name, tc.function.arguments)
                trace.append(f"{tc.function.name}({tc.function.arguments})")
                messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": result}
                )

        messages.append(
            {"role": "user", "content": "You have enough information. Write the final answer."}
        )
        return (self.llm.chat(messages).content) or ""
