git add EXPERIMENTS.md src/train_and_predict_v2.py pyproject.toml uv.lock"""
Hypertension Risk Prediction Pipeline (NHANES)

Predicts hypertension probability from NHANES demographic, anthropometric,
lifestyle, and clinical laboratory features using a 3-family ensemble.

Inputs:
  - data/hypertension_train.csv          (n=16,962 labeled training records)
  - data/hypertension_test_features.csv  (n=5,655 unlabeled test records)

Output:
  - predictions.csv                      (columns: id, score)

Usage:
  uv run python src/train_and_predict.py

Pipeline Overview:
  1. Load training and test datasets.
  2. Engineer 7 domain features on top of 11 raw features (18 total).
  3. Train & evaluate five models across 10-fold Stratified CV, averaging
     each model's 10 fold predictors on the test set:
       - Developer 1 (`create_linear_models`): Quantile-Normal + 5-knot Cubic
         Spline L2 Logistic Regression.
       - Developer 2 (`create_boosted_tree_models`): CatBoost & LightGBM,
         each averaged over 3 random seeds.
       - Developer 3 (`create_comparison_boosted_models`): XGBoost &
         HistGradientBoosting (tuned, 3 seeds), evaluated for comparison.
  4. Learn convex ensemble weights minimizing out-of-fold Log-Loss over the
     models in ENSEMBLE_MODELS, and report an honest (nested) estimate where
     the weights are learned without the fold being scored.
  5. Save weighted test probability predictions to `predictions.csv`.
  6. Permutation feature importance (LightGBM, held-out folds) for the report.

Changes from v1 (all measured with 3 x 10-fold CV on identical splits; see
EXPERIMENTS.md): seed averaging for the boosted trees, XGBoost and
HistGradientBoosting added as evaluated alternatives, nested ensemble estimate,
test-set noise estimate, permutation importance. Features, the logistic
regression and the CatBoost/LightGBM settings are unchanged: every tested
alternative scored within noise or below them.
"""

import os

# Restrict BLAS/OpenMP threads before importing scientific libraries to prevent
# thread oversubscription inside joblib.Parallel CV workers.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from datetime import datetime
from pathlib import Path
import time
from catboost import CatBoostClassifier
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, SplineTransformer


# =============================================================================
# Feature Column Definitions (11 Raw + 7 Engineered = 18 Total)
# =============================================================================
CONTINUOUS_COLS = [
    # Raw clinical measurements
    "RIDAGEYR", "BMXBMI",
    "LBXTC", "LBDHDD", "LBXTR", "LBXGLU", "LBXSCR", "LBXSBU",
    # Engineered clinical features
    "non_hdl_chol", "tc_hdl_ratio", "tyg_bmi", "bun_scr_ratio", "bmi_x_age",
]

BINARY_COLS = [
    # Lifestyle flags
    "smoker", "vigorous_pa", "moderate_pa",
    # Missingness indicators
    "no_mec_exam", "blood_missing_bmi_present",
]

# Models blended into the submission. XGBoost and HistGradientBoosting are
# still trained and reported, but adding them to the blend did not improve the
# nested CV AUC (see EXPERIMENTS.md), so the simpler 3-model blend is kept.
ENSEMBLE_MODELS = ["Logistic Regression", "CatBoost", "LightGBM"]

# Random seeds averaged for each boosted-tree model (seed bagging).
BOOSTING_SEEDS = (42, 43, 44)


# =============================================================================
# Logging Helper
# =============================================================================
def log_step(message: str) -> None:
    """Print a message prefixed with the current [HH:MM:SS] timestamp."""
    now = datetime.now().strftime("%H:%M:%S")
    print(f"[{now}] {message}", flush=True)


# =============================================================================
# Seed Bagging Wrapper
# =============================================================================
class SeedBag(BaseEstimator, ClassifierMixin):
    """
    Train the same model with several random seeds and average the predicted
    probabilities. Each seed sees different row/feature subsamples, so the
    average is a little more stable than any single run (a small-scale version
    of bagging). In CV this changed AUC by only +0.0001, but it makes the
    submitted probabilities less dependent on one lucky or unlucky seed.
    """

    def __init__(self, base, seeds=BOOSTING_SEEDS, seed_param="random_state"):
        self.base = base
        self.seeds = seeds
        self.seed_param = seed_param

    def fit(self, X, y):
        self.models_ = []
        for seed in self.seeds:
            model = clone(self.base).set_params(**{self.seed_param: seed})
            model.fit(X, y)
            self.models_.append(model)
        self.classes_ = self.models_[0].classes_
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models_], axis=0)


# =============================================================================
# Step 1: Load Datasets
# =============================================================================
def load_datasets(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load training and test CSV files from `data_dir`."""
    t0 = time.perf_counter()
    log_step("Step 1/6: Loading training and test datasets...")

    df_train = pd.read_csv(data_dir / "hypertension_train.csv")
    df_test = pd.read_csv(data_dir / "hypertension_test_features.csv")

    elapsed = time.perf_counter() - t0
    log_step(
        f"          Loaded train={df_train.shape} and test={df_test.shape} in {elapsed:.2f}s"
    )
    return df_train, df_test


# =============================================================================
# Step 2: Feature Engineering
# =============================================================================
def engineer_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive 7 clinical and missingness features from the 11 raw predictors.

    NHANES raw codes used:
      - RIDAGEYR: Age in years
      - BMXBMI: Body mass index (kg/m^2)
      - LBXTC / LBDHDD: Total cholesterol / HDL cholesterol (mg/dL)
      - LBXTR / LBXGLU: Triglycerides / Fasting glucose (mg/dL)
      - LBXSBU / LBXSCR: Blood urea nitrogen / Serum creatinine (mg/dL)
    """
    X = df.drop(columns=["id", "label"], errors="ignore").copy()

    # Informative NHANES exam/lab participation regimes
    X["no_mec_exam"] = (X["BMXBMI"].isna() & X["LBXTC"].isna()).astype(int)
    X["blood_missing_bmi_present"] = (X["BMXBMI"].notna() & X["LBXTC"].isna()).astype(int)

    # Cardiometabolic and renal clinical ratios/indices
    X["non_hdl_chol"] = X["LBXTC"] - X["LBDHDD"]
    X["tc_hdl_ratio"] = X["LBXTC"] / X["LBDHDD"]
    X["tyg_bmi"] = np.log((X["LBXTR"] * X["LBXGLU"]) / 2.0) * X["BMXBMI"]
    X["bun_scr_ratio"] = X["LBXSBU"] / X["LBXSCR"]

    # Centered Age x BMI interaction (captures steeper BMI effect in younger adults)
    X["bmi_x_age"] = (X["BMXBMI"] - 28.0) * (X["RIDAGEYR"] - 50.0)

    # Convert infinities from division by zero or invalid logs to NaN for downstream imputation
    return X.replace([np.inf, -np.inf], np.nan)


# =============================================================================
# Model Definitions (Developer 1 & Developer 2)
# =============================================================================
def create_linear_models() -> dict:
    """
    [Developer 1] Construct the regularized spline logistic regression pipeline.

    Continuous features undergo median imputation, quantile-normal mapping, and
    5-knot cubic spline expansion to model smooth non-linear biomarker curves.
    Binary indicators use mode imputation. Internal 5-fold CV selects L2 penalty
    strength (`l1_ratios=(0.0,)`); `n_jobs=1` avoids nested parallelism inside CV.
    """
    continuous_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("quantile_normal", QuantileTransformer(output_distribution="normal", random_state=42)),
        ("splines", SplineTransformer(n_knots=5, degree=3, knots="quantile", include_bias=False)),
    ])

    logreg_preprocessor = ColumnTransformer(
        transformers=[
            ("continuous", continuous_pipe, CONTINUOUS_COLS),
            ("binary", SimpleImputer(strategy="most_frequent"), BINARY_COLS),
        ],
        remainder="drop",
    )

    logreg_model = Pipeline([
        ("preprocess", logreg_preprocessor),
        ("clf", LogisticRegressionCV(
            Cs=np.logspace(-3, 1, 12),
            cv=5,
            l1_ratios=(0.0,),
            solver="lbfgs",
            scoring="roc_auc",
            max_iter=1000,
            use_legacy_attributes=False,
            random_state=42,
            n_jobs=1,
        )),
    ])

    return {"Logistic Regression": logreg_model}


def create_boosted_tree_models() -> dict:
    """
    [Developer 2] Construct two complementary gradient-boosted tree classifiers.

      - CatBoost: Shallow regularized oblivious trees (`depth=4`, `l2_leaf_reg=12.0`).
      - LightGBM: Leaf-wise extra-trees (`colsample_bytree=1.0`, `colsample_bynode=0.6`)
        keeping dominant features like age available at tree roots while regularizing
        deeper splits. Both run single-threaded (`thread_count=1` / `n_jobs=1`) for
        parallel outer CV.
    """
    cat_model = CatBoostClassifier(
        iterations=750,
        learning_rate=0.02,
        depth=4,
        l2_leaf_reg=12.0,
        random_strength=2.0,
        subsample=0.8,
        eval_metric="Logloss",
        random_seed=42,
        verbose=0,
        thread_count=1,
    )

    lgbm_model = LGBMClassifier(
        n_estimators=700,
        learning_rate=0.015,
        num_leaves=8,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=1.0,
        colsample_bynode=0.6,
        reg_lambda=12.0,
        extra_trees=True,
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )

    # Settings unchanged from v1: a 14-trial LightGBM search found nothing better
    # (best 0.7830 vs 0.7831). Each model is now averaged over 3 seeds.
    return {
        "CatBoost": SeedBag(cat_model, seed_param="random_seed"),
        "LightGBM": SeedBag(lgbm_model, seed_param="random_state"),
    }


def create_comparison_boosted_models() -> dict:
    """
    [Developer 3] XGBoost and scikit-learn's HistGradientBoosting, tuned by a
    10-trial random search each. The number of trees was chosen with staged
    predictions on the CV folds (the CV analogue of early stopping).

      - XGBoost: depth-3 trees, strong regularisation (`min_child_weight=50`,
        `reg_lambda=12`), 50% of features per split. 3x10-fold AUC 0.7822.
      - HistGradientBoosting: 8-leaf trees, at least 200 people per leaf,
        50% of features per split. Handles missing values natively. AUC 0.7817.

    Both score slightly below CatBoost/LightGBM (0.783) and did not improve the
    blend, so they are reported for comparison and left out of ENSEMBLE_MODELS.
    """
    xgb_model = XGBClassifier(
        n_estimators=500,
        learning_rate=0.015,
        max_depth=3,
        min_child_weight=50.0,
        reg_lambda=12.0,
        subsample=0.8,
        colsample_bynode=0.5,
        tree_method="hist",
        random_state=42,
        n_jobs=1,
    )

    hgb_model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.03,
        max_leaf_nodes=8,
        min_samples_leaf=200,
        l2_regularization=5.0,
        max_features=0.5,
        early_stopping=False,
        random_state=42,
    )

    return {
        "XGBoost": SeedBag(xgb_model, seed_param="random_state"),
        "HistGradientBoosting": SeedBag(hgb_model, seed_param="random_state"),
    }


# =============================================================================
# Step 3: 10-Fold Cross-Validation & Test Bagging
# =============================================================================
def _fit_one_fold(
    model,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a fresh clone on one training fold and predict validation and test probabilities."""
    m = clone(model)
    m.fit(X_train.iloc[train_idx], y_train[train_idx])
    val_prob = m.predict_proba(X_train.iloc[val_idx])[:, 1]
    test_prob = m.predict_proba(X_test)[:, 1]
    return val_idx, val_prob, test_prob


def evaluate_and_predict_with_cv(
    models: dict,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    list[dict],
    list[tuple[np.ndarray, np.ndarray]],
]:
    """
    Evaluate each model via parallel 10-fold Stratified CV.

    Returns out-of-fold validation probabilities, the arithmetic mean of the
    10 fold models' test probabilities, per-model summary metrics, and CV splits.
    """
    log_step("Step 3/6: Evaluating & bagging models with 10-Fold Stratified CV...")
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    cv_splits = list(cv.split(X_train, y_train))

    oof_predictions: dict[str, np.ndarray] = {}
    test_predictions: dict[str, np.ndarray] = {}
    summary_rows: list[dict] = []

    for name, model in models.items():
        t0 = time.perf_counter()
        log_step(f"          -> Running 10-fold CV + test bagging for {name}...")

        fold_results = Parallel(n_jobs=-1)(
            delayed(_fit_one_fold)(model, X_train, y_train, X_test, train_idx, val_idx)
            for train_idx, val_idx in cv_splits
        )

        oof_prob = np.zeros(len(y_train), dtype=float)
        fold_test_probs = []
        for val_idx, val_prob, test_prob in fold_results:
            oof_prob[val_idx] = val_prob
            fold_test_probs.append(test_prob)

        bagged_test_prob = np.mean(fold_test_probs, axis=0)

        elapsed = time.perf_counter() - t0
        auc = roc_auc_score(y_train, oof_prob)
        pr_auc = average_precision_score(y_train, oof_prob)
        loss = log_loss(y_train, oof_prob)

        oof_predictions[name] = oof_prob
        test_predictions[name] = bagged_test_prob
        summary_rows.append({
            "Model": name,
            "OOF ROC-AUC": round(auc, 4),
            "OOF PR-AUC": round(pr_auc, 4),
            "OOF Log-Loss": round(loss, 4),
            "Time (s)": round(elapsed, 2),
        })
        log_step(
            f"             Done in {elapsed:.2f}s | "
            f"ROC-AUC: {auc:.4f} | PR-AUC: {pr_auc:.4f} | Log-Loss: {loss:.4f}"
        )

    return oof_predictions, test_predictions, summary_rows, cv_splits


# =============================================================================
# Step 4: Ensemble Weight Optimization
# =============================================================================
def _learn_blend_weights(prob_matrix: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Minimize Log-Loss over the simplex (w >= 0, sum(w) = 1): a smooth, strictly
    proper objective yielding well-calibrated ensemble probabilities.
    """
    n_models = prob_matrix.shape[1]
    result = minimize(
        fun=lambda w: log_loss(y, np.clip(prob_matrix @ w, 1e-7, 1 - 1e-7)),
        x0=np.ones(n_models) / n_models,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"ftol": 1e-12, "eps": 1e-4},
    )
    return result.x


def _auc_standard_error(auc: float, n_test: int, positive_rate: float) -> float:
    """Hanley & McNeil (1982) standard error of an AUC measured on n_test people."""
    n_pos = int(round(n_test * positive_rate))
    n_neg = n_test - n_pos
    q1 = auc / (2 - auc)
    q2 = 2 * auc ** 2 / (1 + auc)
    variance = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    return float(np.sqrt(variance))


def find_optimal_ensemble_weights(
    oof_predictions: dict[str, np.ndarray],
    y_train: np.ndarray,
    summary_rows: list[dict],
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    n_test: int,
) -> np.ndarray:
    """
    Learn convex probability-blending weights on out-of-fold predictions of the
    models in ENSEMBLE_MODELS using SLSQP, print the CV comparison table, an
    honest nested estimate and the test-set noise level, and return the weights.
    """
    t0 = time.perf_counter()
    log_step("Step 4/6: Optimizing ensemble weights on OOF predictions...")

    model_names = [name for name in ENSEMBLE_MODELS if name in oof_predictions]
    oof_matrix = np.column_stack([oof_predictions[name] for name in model_names])
    optimal_weights = _learn_blend_weights(oof_matrix, y_train)

    ensemble_prob = oof_matrix @ optimal_weights
    ensemble_auc = roc_auc_score(y_train, ensemble_prob)
    ensemble_pr_auc = average_precision_score(y_train, ensemble_prob)
    ensemble_loss = log_loss(y_train, ensemble_prob)
    elapsed = time.perf_counter() - t0

    fold_aucs = [
        roc_auc_score(y_train[val_idx], ensemble_prob[val_idx])
        for _, val_idx in cv_splits
    ]
    fold_mean = float(np.mean(fold_aucs))
    fold_std = float(np.std(fold_aucs, ddof=1))

    # Honest (nested) estimate: the in-sample AUC above uses weights learned on
    # the very predictions it scores, which is slightly optimistic. Here, each
    # fold is blended with weights learned only on the other 9 folds.
    nested_prob = np.zeros(len(y_train))
    for _, val_idx in cv_splits:
        train_mask = np.ones(len(y_train), dtype=bool)
        train_mask[val_idx] = False
        fold_weights = _learn_blend_weights(oof_matrix[train_mask], y_train[train_mask])
        nested_prob[val_idx] = oof_matrix[val_idx] @ fold_weights
    nested_auc = roc_auc_score(y_train, nested_prob)

    # How much the hidden-test AUC can move by chance alone (Hanley & McNeil
    # standard error for a test set of this size and class balance).
    test_se = _auc_standard_error(ensemble_auc, n_test=n_test, positive_rate=float(y_train.mean()))

    summary_rows.append({
        "Model": "Ensemble (Weighted Avg)",
        "OOF ROC-AUC": round(ensemble_auc, 4),
        "OOF PR-AUC": round(ensemble_pr_auc, 4),
        "OOF Log-Loss": round(ensemble_loss, 4),
        "Time (s)": round(elapsed, 2),
    })

    print("\n" + "=" * 82)
    print("MODEL COMPARISON (10-FOLD STRATIFIED CROSS-VALIDATION)")
    print("=" * 82)
    print(pd.DataFrame(summary_rows).to_string(index=False))

    print("\n" + "=" * 82)
    print("LEARNED ENSEMBLE WEIGHTS")
    print("=" * 82)
    for name, weight in zip(model_names, optimal_weights):
        print(f"  {name:22s}: {weight:.4f} ({weight * 100:.1f}%)")

    fold_str = ", ".join(f"{a:.4f}" for a in fold_aucs)
    print(f"\nPer-fold Ensemble ROC-AUC: [{fold_str}]")
    print(f"Per-fold ROC-AUC Mean ± Std: {fold_mean:.4f} ± {fold_std:.4f}")
    print(f"Nested ensemble ROC-AUC (weights learned without the scored fold): {nested_auc:.4f}")
    print(
        f"Expected chance variation on a {n_test:,}-person test set: ±{test_se:.4f} "
        f"(1 s.e.), so roughly {ensemble_auc - 2 * test_se:.3f}–{ensemble_auc + 2 * test_se:.3f} (95%)"
    )
    print(f">>> Estimated Test Set ROC-AUC (N2 Deliverable): {nested_auc:.4f} <<<\n")
    return optimal_weights


# =============================================================================
# Step 5: Save Final Predictions
# =============================================================================
def save_blended_predictions_csv(
    test_predictions: dict[str, np.ndarray],
    optimal_weights: np.ndarray,
    test_ids: pd.Series,
    output_csv: Path,
) -> None:
    """Blend each model's bagged test probabilities using `optimal_weights` and save CSV."""
    t0 = time.perf_counter()
    log_step("Step 5/6: Blending 10-fold test predictions and saving CSV...")

    model_names = [name for name in ENSEMBLE_MODELS if name in test_predictions]
    test_matrix = np.column_stack([test_predictions[name] for name in model_names])
    test_probs = test_matrix @ optimal_weights

    submission = pd.DataFrame({
        "id": test_ids.astype(int).to_numpy(),
        "score": test_probs,
    })
    submission.to_csv(output_csv, index=False)

    log_step(
        f"          Saved {len(submission):,} test predictions to: {output_csv} "
        f"in {time.perf_counter() - t0:.2f}s"
    )
    print("\nFirst 5 rows of predictions.csv:")
    print(submission.head().to_string(index=False))


# =============================================================================
# Step 6: Permutation Feature Importance (for the report)
# =============================================================================
def _importance_one_fold(model, X_train, y_train, train_idx, val_idx, n_shuffles, seed):
    """Fit on one fold, then measure the AUC drop on the held-out fold when each feature is shuffled."""
    rng = np.random.default_rng(seed)
    m = clone(model)
    m.fit(X_train.iloc[train_idx], y_train[train_idx])
    X_val, y_val = X_train.iloc[val_idx], y_train[val_idx]
    base_auc = roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])
    drops = {}
    for col in X_train.columns:
        losses = []
        for _ in range(n_shuffles):
            X_perm = X_val.copy()
            X_perm[col] = rng.permutation(X_perm[col].to_numpy())
            losses.append(base_auc - roc_auc_score(y_val, m.predict_proba(X_perm)[:, 1]))
        drops[col] = float(np.mean(losses))
    return drops


def permutation_importance_report(
    model, X_train: pd.DataFrame, y_train: np.ndarray, cv_splits, output_csv: Path, n_shuffles: int = 3
) -> None:
    """
    Shuffle one feature at a time in each held-out fold and record how much the
    AUC drops: a big drop means the model relied on that feature. Unlike
    impurity-based importance it is not biased toward features with many
    distinct values. Caveat: correlated features (e.g. the missingness flags and
    the raw lab values) share credit, so each can look less important alone.
    """
    t0 = time.perf_counter()
    log_step("Step 6/6: Permutation importance (LightGBM, held-out folds)...")
    fold_drops = Parallel(n_jobs=-1)(
        delayed(_importance_one_fold)(model, X_train, y_train, tr, va, n_shuffles, i)
        for i, (tr, va) in enumerate(cv_splits)
    )
    table = pd.DataFrame(fold_drops)
    report = pd.DataFrame({
        "feature": table.columns,
        "mean_auc_drop": table.mean().to_numpy(),
        "std_across_folds": table.std(ddof=1).to_numpy(),
    }).sort_values("mean_auc_drop", ascending=False)
    report.to_csv(output_csv, index=False)
    print("\nPermutation importance (mean AUC drop when the feature is shuffled):")
    print(report.round(4).to_string(index=False))
    log_step(f"          Saved to {output_csv} in {time.perf_counter() - t0:.2f}s")


# =============================================================================
# Main Entrypoint
# =============================================================================
def main() -> None:
    """Execute the full training, cross-validation, ensembling, and prediction pipeline."""
    total_start = time.perf_counter()
    project_root = Path(__file__).resolve().parent.parent

    # Step 1: Load train and test CSVs
    df_train, df_test = load_datasets(project_root / "data")

    # Step 2: Engineer clinical & missingness features
    t0 = time.perf_counter()
    log_step("Step 2/6: Engineering clinical features...")
    X_train = engineer_clinical_features(df_train)
    y_train = df_train["label"].to_numpy()
    X_test = engineer_clinical_features(df_test)

    assert list(X_train.columns) == list(X_test.columns), "Train/test column mismatch"
    log_step(
        f"          Created {X_train.shape[1]} total features in "
        f"{time.perf_counter() - t0:.2f}s"
    )

    # Instantiate candidate models (Developers 1, 2 and 3)
    models = {
        **create_linear_models(),
        **create_boosted_tree_models(),
        **create_comparison_boosted_models(),
    }

    # Step 3: Evaluate models via 10-fold Stratified CV & collect bagged test predictions
    oof_predictions, test_predictions, summary_rows, cv_splits = (
        evaluate_and_predict_with_cv(models, X_train, y_train, X_test)
    )

    # Step 4: Learn convex ensemble weights on out-of-fold predictions
    optimal_weights = find_optimal_ensemble_weights(
        oof_predictions, y_train, summary_rows, cv_splits, n_test=len(X_test)
    )

    # Step 5: Write blended test predictions to predictions.csv
    save_blended_predictions_csv(
        test_predictions=test_predictions,
        optimal_weights=optimal_weights,
        test_ids=df_test["id"],
        output_csv=project_root / "predictions.csv",
    )

    # Step 6: Which measurements drive the predictions (single-seed LightGBM for speed)
    permutation_importance_report(
        create_boosted_tree_models()["LightGBM"].base,
        X_train, y_train, cv_splits,
        output_csv=project_root / "permutation_importance.csv",
    )

    total_elapsed = time.perf_counter() - total_start
    print()
    log_step(f"Pipeline finished in {total_elapsed:.2f}s total.")


if __name__ == "__main__":
    main()
