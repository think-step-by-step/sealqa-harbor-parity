"""Evaluate SealQA predictions using GPT-4o-mini LLM-as-judge.

Reads predictions from run_original_claude_code.py and grades each answer
using the same LLM-as-judge protocol as the Harbor adapter.

Usage:
    python eval_sealqa.py --predictions predictions.json
    python eval_sealqa.py --predictions predictions.json --output scored_results.json
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def llm_judge(predicted: str, expected: str, question: str) -> bool:
    """Grade using GPT-4o-mini, matching the SealQA evaluation protocol."""
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    prompt = (
        "You are an expert evaluator. Given a question, the correct (gold) answer, "
        "and a model's predicted answer, determine if the prediction is correct.\n\n"
        f"Question: {question}\n"
        f"Gold Answer: {expected}\n"
        f"Predicted Answer: {predicted}\n\n"
        "Choose one:\n"
        "A) CORRECT - The predicted answer is factually equivalent to the gold answer.\n"
        "B) INCORRECT - The predicted answer is factually wrong or substantially different.\n"
        "C) NOT_ATTEMPTED - The model did not provide a meaningful answer.\n\n"
        "Respond with ONLY the letter: A, B, or C."
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1,
        temperature=0.0,
    )

    verdict = response.choices[0].message.content.strip().upper()
    return verdict == "A"


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate SealQA predictions with GPT-4o-mini LLM-as-judge"
    )
    parser.add_argument(
        "--predictions",
        type=str,
        required=True,
        help="Path to predictions JSON from run_original_claude_code.py",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="scored_results.json",
        help="Output file for scored results (default: scored_results.json)",
    )
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        logger.error("OPENAI_API_KEY is required for LLM-as-judge grading")
        sys.exit(1)

    predictions = json.loads(Path(args.predictions).read_text())
    logger.info(f"Loaded {len(predictions)} predictions from {args.predictions}")

    correct = 0
    total = 0
    scored = []

    for entry in predictions:
        idx = entry["idx"]
        question = entry["question"]
        expected = entry["expected"]
        predicted = entry.get("predicted")

        if predicted is None:
            logger.info(f"Question {idx}: no answer — INCORRECT")
            scored.append({**entry, "correct": False, "judge": "no_answer"})
            total += 1
            continue

        try:
            is_correct = llm_judge(predicted, expected, question)
        except Exception as e:
            logger.error(f"Question {idx}: judge failed — {e}")
            scored.append({**entry, "correct": False, "judge": "error"})
            total += 1
            continue

        verdict = "CORRECT" if is_correct else "INCORRECT"
        logger.info(f"Question {idx}: {verdict}")

        if is_correct:
            correct += 1
        total += 1

        scored.append({**entry, "correct": is_correct, "judge": "llm"})

    accuracy = correct / total if total > 0 else 0.0
    summary = {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "results": scored,
    }

    Path(args.output).write_text(json.dumps(summary, indent=2))
    logger.info(f"Accuracy: {correct}/{total} = {accuracy:.1%}")
    logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
