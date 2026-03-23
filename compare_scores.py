"""Compare original vs Harbor parity scores for SealQA.

Reads scored result files from both the original and Harbor runs,
computes per-trial accuracy and aggregate statistics, and prints
a comparison table.

Usage:
    python compare_scores.py --original scored_results.json --harbor harbor_scored_results.json
    python compare_scores.py --original-dir results/original/ --harbor-dir results/harbor/
"""

import argparse
import json
import math
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_scored(path: Path) -> dict:
    """Load a scored results JSON file."""
    return json.loads(path.read_text())


def load_trial_accuracies(directory: Path) -> list[float]:
    """Load accuracies from multiple trial result files in a directory."""
    accuracies = []
    for f in sorted(directory.glob("*.json")):
        data = json.loads(f.read_text())
        accuracies.append(data["accuracy"])
    return accuracies


def mean_and_se(values: list[float]) -> tuple[float, float]:
    """Compute mean and standard error."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    m = sum(values) / n
    if n == 1:
        return m, 0.0
    variance = sum((x - m) ** 2 for x in values) / (n - 1)
    se = math.sqrt(variance / n)
    return m, se


def format_pct(mean: float, se: float) -> str:
    """Format as percentage with standard error."""
    if se == 0:
        return f"{mean * 100:.1f}%"
    return f"{mean * 100:.1f} +/- {se * 100:.1f}%"


def main():
    parser = argparse.ArgumentParser(
        description="Compare original vs Harbor SealQA parity scores"
    )
    parser.add_argument(
        "--original",
        type=str,
        help="Path to a single original scored results JSON",
    )
    parser.add_argument(
        "--harbor",
        type=str,
        help="Path to a single Harbor scored results JSON",
    )
    parser.add_argument(
        "--original-dir",
        type=str,
        help="Directory of original trial result JSONs (for multi-trial)",
    )
    parser.add_argument(
        "--harbor-dir",
        type=str,
        help="Directory of Harbor trial result JSONs (for multi-trial)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="comparison.json",
        help="Output file for comparison summary (default: comparison.json)",
    )
    args = parser.parse_args()

    # Load original scores
    if args.original_dir:
        original_accs = load_trial_accuracies(Path(args.original_dir))
    elif args.original:
        data = load_scored(Path(args.original))
        original_accs = [data["accuracy"]]
    else:
        logger.error("Provide --original or --original-dir")
        raise SystemExit(1)

    # Load Harbor scores
    if args.harbor_dir:
        harbor_accs = load_trial_accuracies(Path(args.harbor_dir))
    elif args.harbor:
        data = load_scored(Path(args.harbor))
        harbor_accs = [data["accuracy"]]
    else:
        logger.error("Provide --harbor or --harbor-dir")
        raise SystemExit(1)

    orig_mean, orig_se = mean_and_se(original_accs)
    harb_mean, harb_se = mean_and_se(harbor_accs)

    print("\n" + "=" * 50)
    print("SealQA Parity Comparison")
    print("=" * 50)
    print(f"Original:  {format_pct(orig_mean, orig_se)}  (n={len(original_accs)} trials)")
    print(f"Harbor:    {format_pct(harb_mean, harb_se)}  (n={len(harbor_accs)} trials)")
    print(f"Delta:     {(harb_mean - orig_mean) * 100:+.1f}%")
    print("=" * 50)

    print("\nPer-trial accuracies:")
    print(f"  Original: {[f'{a*100:.1f}%' for a in original_accs]}")
    print(f"  Harbor:   {[f'{a*100:.1f}%' for a in harbor_accs]}")

    comparison = {
        "benchmark": "seal0",
        "metric": "accuracy",
        "original": {
            "mean": round(orig_mean, 4),
            "se": round(orig_se, 4),
            "formatted": format_pct(orig_mean, orig_se),
            "trials": [round(a, 4) for a in original_accs],
        },
        "harbor": {
            "mean": round(harb_mean, 4),
            "se": round(harb_se, 4),
            "formatted": format_pct(harb_mean, harb_se),
            "trials": [round(a, 4) for a in harbor_accs],
        },
        "delta": round(harb_mean - orig_mean, 4),
    }

    Path(args.output).write_text(json.dumps(comparison, indent=2))
    logger.info(f"Comparison saved to {args.output}")


if __name__ == "__main__":
    main()
