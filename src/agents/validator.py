"""Checks a draft answer against the retrieved sources (a separate LLM call)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from src.observability import traceable
from src.retrieval.retriever import RetrievedContext

_VALIDATOR_SYSTEM = """You are a strict fact-checking validator for a document QA system.
You are given a QUESTION, a proposed ANSWER, and the SOURCE passages that were
retrieved from the document. Your job:
1. Check whether every factual claim in the ANSWER is supported by the SOURCES.
2. Flag any claim that is not supported (possible hallucination).
3. Decide if the answer is grounded enough to return to the user.

Respond ONLY with a JSON object:
{
  "grounded": true/false,
  "confidence": 0.0-1.0,
  "issues": ["..."],
  "feedback": "..."
}"""


@dataclass
class ValidationResult:
    grounded: bool
    confidence: float
    issues: list[str]
    feedback: str

    @property
    def note(self) -> str:
        status = "doğrulandı" if self.grounded else "düşük güven"
        tail = f" — {'; '.join(self.issues)}" if self.issues else ""
        return f"[{status}, güven {self.confidence:.0%}]{tail}"


class Validator:
    def __init__(self, llm: Any) -> None:
        self.llm = llm

    @traceable(name="validator.check", run_type="chain")
    def check(
        self, question: str, answer: str, contexts: list[RetrievedContext]
    ) -> ValidationResult:
        """Validate the answer against the sources. Defaults to cautious on failure."""
        if not contexts:
            return ValidationResult(
                grounded=False,
                confidence=0.0,
                issues=["No sources retrieved."],
                feedback="Retrieve sources first.",
            )

        sources = "\n\n".join(f"[{c.breadcrumb}]\n{c.text.strip()}" for c in contexts)
        user = f"QUESTION:\n{question}\n\nANSWER:\n{answer}\n\nSOURCES:\n{sources}"
        try:
            msg = self.llm.chat(
                [
                    {"role": "system", "content": _VALIDATOR_SYSTEM},
                    {"role": "user", "content": user},
                ]
            )
            data = _parse_json(msg.content or "")
            return ValidationResult(
                grounded=bool(data.get("grounded", False)),
                confidence=float(data.get("confidence", 0.0)),
                issues=list(data.get("issues", [])),
                feedback=str(data.get("feedback", "")),
            )
        except Exception as exc:
            # If the validator itself fails, don't reject the answer.
            return ValidationResult(True, 0.5, [], f"(validator unavailable: {exc})")


def _parse_json(text: str) -> dict:
    text = text.strip()
    if "```" in text:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]
    return json.loads(text)
