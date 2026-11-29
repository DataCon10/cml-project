# Predicting hypertension from 11 health measurements

Alice Pagani & Conor Kelly · Computational Machine Learning

Expected test ROC-AUC: **0.783 (± 0.008)**

## How to run

1. Put `hypertension_train.csv` and `hypertension_test_features.csv` in `data/`.
2. Install: `uv sync` (on a Mac, also `brew install libomp`).
3. Run: `uv run python src/train_and_predict_final.py`

In about a minute this writes `predictions.csv` (the submission) and
`permutation_importance.csv` (slide 12).

## Files

- `src/train_and_predict_final.py`: the final model (data → features → 3 models → equal blend → predictions)
- `src/eda_extended.py`: exploratory analysis
- `EXPERIMENTS.md`: every experiment we ran and its result
- `exp/`: older pipeline, kept for reference

Note: the model AUCs in the slides average three repeated 10-fold splits, so they
differ slightly from the single split this script prints. The blend's AUC (0.7833)
is the same either way.
