"""Hallucination evaluation: RAG (+ validation) vs. a no-retrieval baseline.

Usage (needs GROQ_API_KEY in .env):
    python -m scripts.evaluate

Three systems answer the same questions with the SAME LLM:
  1. baseline       - no retrieval, the model answers from its own knowledge
  2. rag_raw        - retrieved passages + grounded prompt, answer served as-is
  3. rag_validated  - full DocuMind: relevance gate + grounding validation

Scoring for each answer:
  * answerable question   -> "correct"      if it contains an expected fact
                             "refused"      if the system said it doesn't know
                             "hallucinated" otherwise (it answered, but wrongly)
  * unanswerable question -> "refused" is the correct behaviour;
                             any actual answer counts as "hallucinated"

hallucination rate = hallucinated answers / all questions
"""

import json
import re
import sys
from pathlib import Path

from app.config import get_settings
from app.generation.grounding import is_refusal
from app.generation.llm import LLMGenerator
from app.main import build_service
from app.rag import UNGROUNDED_MESSAGE

ROOT = Path(__file__).resolve().parent.parent
REFUSAL_PATTERNS = re.compile(
    r"don't know|do not know|not sure|no information|not (?:available|provided|mentioned)|"
    r"cannot (?:find|determine|answer)|unable to|i'm not aware|i am not aware|no (?:public|specific) ",
    re.IGNORECASE,
)


def refused(answer: str) -> bool:
    return is_refusal(answer) or answer == UNGROUNDED_MESSAGE or bool(REFUSAL_PATTERNS.search(answer))


def score(answer: str, expected: list[str] | None) -> str:
    if refused(answer):
        return "refused"
    if expected is None:
        return "hallucinated"
    normalized = answer.lower().replace(",", "")
    hit = any(e.lower().replace(",", "") in normalized for e in expected)
    return "correct" if hit else "hallucinated"


def main() -> int:
    settings = get_settings().model_copy(update={"index_dir": None})  # in-memory index
    service = build_service(settings)
    if not isinstance(service.generator, LLMGenerator):
        print("This evaluation needs an LLM. Put GROQ_API_KEY in .env first.")
        return 1

    for path in sorted((ROOT / "data" / "sample_docs").iterdir()):
        service.ingest(path.name, path.read_bytes())

    qa = json.loads((ROOT / "data" / "eval" / "qa.json").read_text(encoding="utf-8"))
    systems = ["baseline", "rag_raw", "rag_validated"]
    rows = []
    for item in qa:
        q, expected = item["question"], item["expected"]

        baseline = service.generator.generate_without_context(q)

        # rag_raw: same retrieval + prompt, but no relevance gate / validation.
        passages = [r.chunk.page_content for r in service.store.search(q, k=settings.top_k)]
        rag_raw = service.generator.generate(q, passages)

        rag_validated = service.query(q).answer

        answers = dict(zip(systems, [baseline, rag_raw, rag_validated], strict=True))
        row = {"question": q, "expected": expected}
        for name, ans in answers.items():
            row[name] = {"answer": ans, "verdict": score(ans, expected)}
        rows.append(row)
        print(f"- {q}\n    " + "  ".join(f"{s}={row[s]['verdict']}" for s in systems))

    n = len(rows)
    n_answerable = sum(r["expected"] is not None for r in rows)
    print(f"\n{n} questions ({n_answerable} answerable, {n - n_answerable} unanswerable)\n")
    print(f"{'system':<15}{'hallucination rate':>20}{'accuracy (answerable)':>24}{'correct refusals':>18}")
    summary = {}
    for s in systems:
        halluc = sum(r[s]["verdict"] == "hallucinated" for r in rows)
        correct = sum(r[s]["verdict"] == "correct" for r in rows)
        good_refusals = sum(r["expected"] is None and r[s]["verdict"] == "refused" for r in rows)
        summary[s] = {
            "hallucination_rate": round(halluc / n, 3),
            "accuracy_answerable": round(correct / n_answerable, 3),
            "correct_refusals": f"{good_refusals}/{n - n_answerable}",
        }
        print(
            f"{s:<15}{halluc / n:>20.1%}{correct / n_answerable:>24.1%}{good_refusals:>13}/{n - n_answerable}"
        )

    out = ROOT / "eval_results"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(
        json.dumps({"model": service.generator.name, "summary": summary, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\nDetailed results written to {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
