"""Application entry point: interactive Q&A, single question, or Q1-Q5 assessment."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from src.config import PROJECT_ROOT
from src.rag_pipeline import Pipeline

ASSESSMENT_QUESTIONS = [
    "I have 72% attendance this semester. How many attendance marks will I receive, and am I eligible to appear for the final examination?",
    "Within how many days after recovery must a student submit supporting documents for Medical Leave? What happens if the documents are submitted after this period?",
    "What is the monthly subscription fee for using the campus swimming pool and indoor squash court?",
    "What minimum percentage of batch-student support is required to propose a new student club, and which authority reviews the proposal first?",
    "What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network?",
]


def run_assessment(pipeline: Pipeline) -> list[dict]:
    results = []
    for number, question in enumerate(ASSESSMENT_QUESTIONS, start=1):
        if number > 1:
            time.sleep(13)  # stay under the free-tier 5 requests/minute quota
        retrieved = pipeline.retrieve_context(question)
        result = pipeline.answer(question)
        entry = {
            "id": f"Q{number}",
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
            "retrieved_chunks": [
                {"chunk_id": c.chunk_id, "page": c.page_number, "distance": round(c.distance, 4)}
                for c in retrieved
            ],
        }
        results.append(entry)
        print(f"\n{entry['id']}. {question}")
        print(json.dumps({"answer": entry["answer"], "sources": entry["sources"]}, indent=2))

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": pipeline.settings.gemini_model,
        "embedding_model": pipeline.settings.embedding_model,
        "results": results,
    }
    path = output_dir / "assessment_results.json"
    path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved assessment results to {path}")
    return results


def interactive(pipeline: Pipeline) -> None:
    print("University Academic & Hostel Policy Advisor — type a question ('exit' to quit).")
    while True:
        try:
            question = input("\nQ: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question.lower() in {"exit", "quit"}:
            return
        if not question:
            continue
        result = pipeline.answer(question)
        print("A:", result["answer"])
        print("Sources:", ", ".join(result["sources"]) if result["sources"] else "(none)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ask", metavar="QUESTION", help="Answer a single question and exit.")
    parser.add_argument("--eval", action="store_true", help="Run assessment questions Q1-Q5.")
    parser.add_argument("--reindex", action="store_true", help="Force re-index the PDF.")
    args = parser.parse_args()

    pipeline = Pipeline()
    if pipeline.reindexed:
        print("Index built from the PDF (first run or source changed).")
    else:
        print("Loaded existing ChromaDB index (no re-embedding).")

    if args.reindex:
        pipeline.store.ensure_index(force=True)
        print("Re-indexed.")
        return 0
    if args.eval:
        run_assessment(pipeline)
        return 0
    if args.ask:
        print(json.dumps(pipeline.answer(args.ask), indent=2))
        return 0
    interactive(pipeline)
    return 0


if __name__ == "__main__":
    sys.exit(main())
