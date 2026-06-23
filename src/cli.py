"""Command-line interface for single-document question answering."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.agents.orchestrator import AgentAnswer, Orchestrator
from src.config import load_config
from src.observability import quiet_libraries, setup_tracing
from src.pipeline import build_system


def _print_answer(res: AgentAnswer) -> None:
    print("\n" + "─" * 60)
    print(f"CEVAP:\n{res.answer}\n")
    if res.citations:
        uniq = list(dict.fromkeys(res.citations))
        print("KAYNAKLAR: " + " | ".join(uniq[:5]))
    if res.validation:
        print("DOĞRULAMA: " + res.validation.note)
    if res.trace:
        print("AJAN İZİ:  " + "  →  ".join(t[:60] for t in res.trace))
    print("─" * 60)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Agentic document question answering")
    parser.add_argument("--pdf", required=True, help="PDF path")
    parser.add_argument("--question", "-q", help="Single question (else interactive)")
    parser.add_argument("--semantic", action="store_true", help="Enable semantic chunking")
    parser.add_argument("--no-cache", action="store_true", help="Ignore the index cache")
    args = parser.parse_args(argv)
    quiet_libraries()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"ERROR: PDF not found: {pdf_path}", file=sys.stderr)
        return 1

    config = load_config()
    if not config.has_api_key:
        print("ERROR: missing 'openrouter_api_key' in config.json.", file=sys.stderr)
        return 1

    tracing = setup_tracing(config)
    print(f"LangSmith tracing: {'on → ' + config.langsmith_project if tracing else 'off'}")
    print(f"Processing document (first run may take a while): {pdf_path.name} ...")

    try:
        orch: Orchestrator = build_system(
            pdf_path, config=config, semantic=args.semantic, use_cache=not args.no_cache
        )
    except Exception as exc:
        print(f"ERROR: failed to build system: {exc}", file=sys.stderr)
        return 1

    print(
        f"Ready. Document: {orch.document.doc_id} "
        f"({len(orch.document.all_nodes())} sections, {len(orch.document.all_chunks())} chunks)"
    )

    try:
        if args.question:
            _print_answer(orch.answer(args.question))
            return 0

        print("\nInteractive mode — type a question, 'exit' to quit.\n")
        while True:
            try:
                q = input("Soru> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not q:
                continue
            if q.lower() in {"exit", "quit", "q", "çık"}:
                return 0
            try:
                _print_answer(orch.answer(q))
            except Exception as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
    finally:
        orch.close()


if __name__ == "__main__":
    raise SystemExit(main())
