# Predicting hypertension from 11 health measurements

Alice Pagani & Conor Kelly · Computational Machine Learning course project

An equal-weight blend of a spline logistic regression, CatBoost and LightGBM,
evaluated with 10-fold stratified cross-validation. Expected test ROC-AUC: **0.783 (± 0.008)**.

## How to run

1. Put the two data files in `data/` (they are not committed):
   - `data/hypertension_train.csv`
   - `data/hypertension_test_features.csv`
2. Install the dependencies (Python 3.11+):
   ```bash
   uv sync            # or: pip install numpy pandas scikit-learn catboost lightgbm
   ```
   On a Mac, LightGBM also needs OpenMP: `brew install libomp`.
3. Run the pipeline from the project root:
   ```bash
   uv run python src/train_and_predict_final.py
   ```
   It takes about a minute and is fully reproducible (fixed seed 42).

## What it produces

| File | Contents |
|---|---|
| `predictions.csv` | `id,score` for the 5,655 test participants (the submission) |
| `permutation_importance.csv` | AUC drop when each feature is shuffled (slide 12) |
| console output | out-of-fold ROC-AUC, PR-AUC and log loss per model and for the blend, per-fold spread, and the expected chance variation on the test set |

## Where the numbers in the slides come from

- **The final script** (`src/train_and_predict_final.py`) runs one 10-fold split. It reproduces the blend's
  AUC (0.7833), the fold range (0.768–0.805), the ±0.008 test-set noise and the permutation importances.
- **The model AUCs on slides 8–9 and the experiment table on slide 11** are averages over three repeated
  10-fold splits, from the experiment scripts. Because the individual model AUCs average three splits, they
  differ slightly from the single-split numbers the final script prints (e.g. logistic regression 0.7816 vs 0.7813).
  The blend's AUC is 0.7833 either way. All experiments and their results are listed in `EXPERIMENTS.md`.
- **The exploratory analysis** (slides 4–5) is in `src/eda_extended.py` (a marimo notebook).

## Repository layout

```
src/train_and_predict_final.py   final pipeline: data → features → models → blend → predictions
src/eda_extended.py              exploratory data analysis (marimo)
exp/                             earlier and alternative pipelines kept for reference
EXPERIMENTS.md                   every experiment we ran and its result
```
