# SealQA Harbor Parity

Parity evaluation for the [Seal-0 adapter](https://github.com/harbor-framework/harbor/pull/1111) in Harbor.

Runs the same agent (Claude Code) with the same model on both the **original** SealQA benchmark and the **Harbor-adapted** version, then compares accuracy to verify equivalence.

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...   # for LLM-as-judge grading
```

## Benchmark Details

- **Dataset**: [SealQA](https://huggingface.co/datasets/vtllms/sealqa) — `seal_0` subset
- **Size**: 111 adversarially curated factual questions
- **Agent**: Claude Code
- **Model**: `claude-haiku-4-5`
- **Grading**: GPT-4o-mini LLM-as-judge (matching original SealQA evaluation protocol)
- **Trials**: 3

## Running the Original Side

```bash
# Run all 111 questions (single trial)
python run_original_claude_code.py --model claude-haiku-4-5 --concurrency 10 --output predictions_trial1.json

# Grade with LLM-as-judge
python eval_sealqa.py --predictions predictions_trial1.json --output scored_trial1.json
```

## Running the Harbor Side

From the Harbor repository:

```bash
# Generate the dataset (if not already done)
cd /path/to/harbor
python adapters/seal0/run_adapter.py --output-dir datasets/seal0

# Run parity experiment
uv run harbor jobs start -c /path/to/sealqa-harbor-parity/seal0_parity.yaml

# Export results
python /path/to/sealqa-harbor-parity/export_harbor_predictions.py --job-dir jobs/<job-name> --output harbor_scored_trial1.json
```

## Comparing Results

```bash
# Single trial comparison
python compare_scores.py --original scored_trial1.json --harbor harbor_scored_trial1.json

# Multi-trial comparison (place trial JSONs in directories)
python compare_scores.py --original-dir results/original/ --harbor-dir results/harbor/
```

## Results

| Metric | Original | Harbor |
|--------|----------|--------|
| Accuracy | TBD | TBD |

## Author

Chao Beyond Zhou (thinkstepbystep@gmail.com)
