"""Export predictions from a Harbor job into the same format as run_original_claude_code.py.

Reads each trial's verifier output and agent answer to produce a predictions JSON
that can be fed into eval_sealqa.py or compare_scores.py.

Usage:
    python export_harbor_predictions.py --job-dir /path/to/harbor/jobs/2026-03-22__19-31-34
    python export_harbor_predictions.py --job-dir /path/to/jobs/run1 --output harbor_predictions.json
"""

import argparse
import json
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def extract_trial_results(job_dir: Path) -> list[dict]:
    """Extract per-task results from a Harbor job directory."""
    results = []

    for trial_dir in sorted(job_dir.iterdir()):
        if not trial_dir.is_dir():
            continue

        result_file = trial_dir / "result.json"
        if not result_file.exists():
            continue

        trial_result = json.loads(result_file.read_text())

        # Extract task ID from trial name (format: {task_id}__{random})
        trial_name = trial_dir.name
        task_id = trial_name.split("__")[0]

        # Get reward
        reward_file = trial_dir / "verifier" / "reward.txt"
        reward = None
        if reward_file.exists():
            try:
                reward = float(reward_file.read_text().strip())
            except ValueError:
                pass

        # Get test stdout for debugging
        test_stdout_file = trial_dir / "verifier" / "test-stdout.txt"
        test_stdout = ""
        if test_stdout_file.exists():
            test_stdout = test_stdout_file.read_text()

        # Extract predicted/expected from test stdout if available
        predicted = None
        expected = None
        for line in test_stdout.splitlines():
            if line.startswith("Predicted: "):
                predicted = line[len("Predicted: "):]
            elif line.startswith("Expected: "):
                expected = line[len("Expected: "):]

        results.append({
            "idx": int(task_id),
            "trial_name": trial_name,
            "reward": reward,
            "predicted": predicted,
            "expected": expected,
            "correct": reward == 1.0,
        })

    results.sort(key=lambda r: r["idx"])
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Export Harbor job results to predictions JSON"
    )
    parser.add_argument(
        "--job-dir",
        type=str,
        required=True,
        help="Path to Harbor job directory (e.g., jobs/2026-03-22__19-31-34)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="harbor_scored_results.json",
        help="Output file (default: harbor_scored_results.json)",
    )
    args = parser.parse_args()

    job_dir = Path(args.job_dir)
    if not job_dir.exists():
        logger.error(f"Job directory not found: {job_dir}")
        raise SystemExit(1)

    results = extract_trial_results(job_dir)
    correct = sum(1 for r in results if r["correct"])
    total = len(results)
    accuracy = correct / total if total > 0 else 0.0

    summary = {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "results": results,
    }

    Path(args.output).write_text(json.dumps(summary, indent=2))
    logger.info(f"Exported {total} trials: {correct}/{total} = {accuracy:.1%}")
    logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
