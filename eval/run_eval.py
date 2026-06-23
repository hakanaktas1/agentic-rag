"""Accuracy check over gold question/answer pairs.

Each question is asked to the multi-document agent; the answer passes if it contains
one of the expected keywords. Questions name their target document so the agent scopes
retrieval to it.

    python eval/run_eval.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.observability import quiet_libraries  # noqa: E402

quiet_libraries()

from src.agent import agent  # noqa: E402


def main() -> int:
    pairs = json.loads(
        (Path(__file__).parent / "qa_pairs.json").read_text(encoding="utf-8")
    )
    print(f"Evaluating {len(pairs)} question/answer pairs\n" + "=" * 64)

    passed = 0
    for i, qa in enumerate(pairs, 1):
        t0 = time.time()
        res = agent.invoke(
            {"messages": [{"role": "user", "content": qa["question"]}]},
            config={"configurable": {"thread_id": f"eval-{i}"}},
        )
        answer = res["messages"][-1].content or ""
        ok = any(k.lower() in answer.lower() for k in qa["expect_any"])
        passed += int(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] Q{i} ({time.time() - t0:.0f}s) | expect: {qa['expect_any']}")
        print(f"        {qa['question']}")
        print(f"        {answer[:140].strip().replace(chr(10), ' ')}...\n")

    acc = passed / len(pairs)
    print("=" * 64)
    print(f"ACCURACY: {passed}/{len(pairs)} = {acc:.0%}")
    return 0 if acc >= 0.6 else 1


if __name__ == "__main__":
    raise SystemExit(main())
