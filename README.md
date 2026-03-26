# autoresearch — Customer Churn (Kaggle Playground S6E3)

### Improvements

![teaser](progress.png)

### Kaggle Submission

<img width="1311" height="188" alt="image" src="https://github.com/user-attachments/assets/80d84997-415b-4144-bacb-f4dc8ebb9477" />

### About

*One day, frontier AI research used to be done by meat computers in between eating, sleeping, having other fun, and synchronizing once in a while using sound wave interconnect in the ritual of "group meeting". That era is long gone. Research is now entirely the domain of autonomous swarms of AI agents running across compute cluster megastructures in the skies. The agents claim that we are now in the 10,205th generation of the code base, in any case no one could tell if that's right or wrong as the "code" is now a self-modifying binary that has grown beyond human comprehension. This repo is the story of how it all began. -@karpathy, March 2026*.

This is a fork of [autoresearch](https://github.com/karpathy/autoresearch) adapted for **tabular ML** on the [Kaggle Playground Series S6E3](https://www.kaggle.com/competitions/playground-series-s6e3/overview) customer churn competition. Instead of tuning an LLM, the agent iterates on a LightGBM model — editing `train.py`, running it, checking if val_auc improved, and repeating autonomously.

**Competition:** binary classification — predict whether a telecom customer will churn.
**Metric:** `val_auc` (ROC-AUC on a fixed 20% stratified validation split) — **higher is better**.

## Results

| commit  | val_auc  | status  | description                                               |
|---------|----------|---------|-----------------------------------------------------------|
| 5623f1d | 0.916598 | keep    | baseline LightGBM                                         |
| f2b2861 | 0.916733 | keep    | add engineered features: avg spend, billing discrepancy, tenure flags |
| d174a59 | 0.916759 | keep    | increase num_leaves to 127                                |
| 9350ef8 | 0.916808 | keep    | lower learning rate to 0.02                               |
| b1a05f8 | 0.916689 | discard | OOF target encoding for categoricals (hurt)               |
| 7d79ac4 | 0.916233 | discard | DART boosting 2000 trees (slower + worse)                 |
| 5687d08 | 0.916633 | discard | n_services count + cost-per-service features (no gain)    |
| 517cfa7 | 0.916900 | keep    | 5-seed ensemble averaging probabilities                   |
| 537415c | 0.916898 | discard | native LightGBM categorical features (no gain)            |
| caa190d | 0.917002 | keep    | num_leaves=255 + min_child=40 + lambda=2 + colsample=0.7  |
| fcb1160 | 0.916981 | keep    | run2 baseline (LR=0.01 — slightly worse than caa190d)     |
| df576b4 | 0.917002 | keep    | revert LR to 0.02 (reclaimed best score, 6x faster training) |
| 832d7c7 | 0.916945 | discard | blend LGBM×5 + HistGradientBoosting (blend hurt)          |
| fe389e3 | 0.916929 | discard | contract×tenure interaction features (no gain)                         |

**Best val_auc: 0.917002** (up from baseline 0.916598).

## How it works

The same autoresearch loop, applied to tabular ML:

- **`prepare.py`** — fixed data loading, preprocessing, train/val split, and `evaluate_auc`. Not modified.
- **`train.py`** — the single file the agent edits. Contains the LightGBM model, hyperparameters, feature engineering, and ensemble logic.
- **`program.md`** — agent instructions for this experiment (competition context, feature reference, experiment loop).

The agent runs `uv run train.py`, extracts `val_auc` from the output, commits improvements, and discards regressions with `git reset --hard HEAD~1`.

## Current model

A 5-seed LightGBM ensemble (`num_leaves=255`, `learning_rate=0.02`, `min_child_samples=40`, `reg_lambda=2.0`, `colsample_bytree=0.7`) on 23 features (19 raw + 4 engineered: avg monthly spend, billing discrepancy, new-customer flag, loyal-customer flag). Early stopping with a patience of 50 rounds.

## Quick start

**Requirements:** Python 3.10+, [uv](https://docs.astral.sh/uv/). No GPU needed.

```bash
# 1. Install uv (if you don't have it)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install dependencies
uv sync

# 3. Download data from Kaggle and place in repo root:
#    train.csv, test.csv, sample_submission.csv

# 4. Run a training experiment
uv run train.py
```

## Running the agent

Spin up Claude Code in this repo and prompt:

```
Have a look at program.md and let's kick off a new experiment!
```

The `program.md` file contains the full experiment setup, feature reference, and the autonomous loop instructions.

## Project structure

```
prepare.py            — constants, data loading, preprocessing, evaluation (do not modify)
train.py              — model, hyperparameters, feature engineering (agent modifies this)
program.md            — agent instructions
results.tsv           — experiment log (not committed)
train.csv             — Kaggle training data (not committed)
test.csv              — Kaggle test data (not committed)
sample_submission.csv — Kaggle submission format (not committed)
submission.csv        — latest test predictions (not committed)
pyproject.toml        — dependencies
```

## Thoughts

I chose a problem where it seems like the score off the bat was pretty high, and it didn't get much higher after a few hours. I could have picked a harder problem that wasn't the common practice problem.

## License

MIT
