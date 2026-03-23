"""Run SealQA questions through Claude Code CLI (original benchmark side).

Invokes Claude Code on each SealQA question in a temp workspace, collects
the agent's answer from answer.txt, and saves raw predictions to a JSON file.

Usage:
    python run_original_claude_code.py --model claude-haiku-4-5
    python run_original_claude_code.py --model claude-haiku-4-5 --limit 5
    python run_original_claude_code.py --model claude-haiku-4-5 --concurrency 10
"""

import argparse
import json
import logging
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = (Path(__file__).parent / "original_prompt.md").read_text()


def load_dataset(subset: str = "seal_0"):
    """Load SealQA dataset from HuggingFace."""
    from datasets import load_dataset as hf_load

    ds = hf_load("vtllms/sealqa", name=subset, split="test")
    logger.info(f"Loaded {len(ds)} questions from SealQA ({subset})")
    return ds


def run_claude_code(
    question: str, model: str, workdir: Path, timeout: int
) -> str | None:
    """Run Claude Code CLI on a question and return the answer."""
    prompt = PROMPT_TEMPLATE.replace("{question}", question)

    cmd = [
        "claude",
        "-p",
        prompt,
        "--model",
        model,
        "--allowedTools",
        "Bash,Read,Write,Edit",
    ]

    try:
        subprocess.run(cmd, cwd=workdir, timeout=timeout, capture_output=True)
    except subprocess.TimeoutExpired:
        logger.warning(f"Claude Code timed out after {timeout}s")
        return None
    except FileNotFoundError:
        logger.error("'claude' CLI not found. Is Claude Code installed?")
        sys.exit(1)

    answer_file = workdir / "answer.txt"
    if answer_file.exists():
        return answer_file.read_text().strip()
    return None


def run_question(idx: int, record: dict, model: str, timeout: int) -> dict:
    """Run a single question and return the result."""
    question = record["question"]
    expected = record["answer"]

    logger.info(f"Question {idx}: {question[:80]}...")

    with tempfile.TemporaryDirectory() as tmpdir:
        predicted = run_claude_code(question, model, Path(tmpdir), timeout)

    if predicted:
        logger.info(f"  Predicted: {predicted[:100]}")
    else:
        logger.info("  No answer produced")

    return {
        "idx": idx,
        "question": question,
        "expected": expected,
        "predicted": predicted,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run SealQA through Claude Code CLI for parity evaluation"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="claude-haiku-4-5",
        help="Claude model to use (default: claude-haiku-4-5)",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default="seal_0",
        choices=["seal_0", "seal_hard", "longseal"],
        help="SealQA subset (default: seal_0)",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Limit to first N questions"
    )
    parser.add_argument(
        "--ids",
        type=int,
        nargs="+",
        default=None,
        help="Specific question indices to run",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of parallel agent invocations (default: 1)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Agent timeout per question in seconds (default: 600)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="predictions.json",
        help="Output file for predictions (default: predictions.json)",
    )
    args = parser.parse_args()

    dataset = load_dataset(args.subset)

    if args.ids is not None:
        indices = args.ids
    elif args.limit is not None:
        indices = list(range(min(args.limit, len(dataset))))
    else:
        indices = list(range(len(dataset)))

    logger.info(
        f"Model: {args.model}, Questions: {len(indices)}, Concurrency: {args.concurrency}"
    )

    results = []
    if args.concurrency <= 1:
        for idx in indices:
            result = run_question(idx, dataset[idx], args.model, args.timeout)
            results.append(result)
    else:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {
                pool.submit(
                    run_question, idx, dataset[idx], args.model, args.timeout
                ): idx
                for idx in indices
            }
            for future in as_completed(futures):
                results.append(future.result())
        results.sort(key=lambda r: r["idx"])

    answered = sum(1 for r in results if r["predicted"] is not None)
    logger.info(f"Completed: {answered}/{len(results)} questions produced answers")

    Path(args.output).write_text(json.dumps(results, indent=2))
    logger.info(f"Predictions saved to {args.output}")


if __name__ == "__main__":
    main()
