"""
Predicting Hypertension from 11 Health Measurements (NHANES)

End-to-end 10-fold cross-validation and prediction pipeline for the
Computational Machine Learning course project (Alice Pagani & Conor Kelly):
  1. Feature engineering (11 raw + 3 engineered = 14 features):
       - Skipped-exam flag (`no_mec_exam`) and no-blood-test flag
         (`blood_missing_bmi_present`)
       - Centered Age × BMI interaction (`bmi_x_age`)
  2. Linear model (`create_linear_models`):
       - Spline logistic regression (median imputation, quantile-normal
         transform, 5-knot cubic splines, L2 penalty chosen via inner 5-fold CV)
  3. Boosted tree models (`create_boosted_tree_models`):
       - CatBoost (shallow symmetric trees) and LightGBM (small leaf-wise
         extra-trees), handling missing values natively
  4. 10-fold stratified CV & equal 1/3 blend:
       - Scores each model out-of-fold, averages test predictions across
         10 folds and 3 models (30 fold models total), and writes `predictions.csv`
  5. Permutation importance (Slide 12):
       - Shuffles one feature at a time in each held-out fold to measure
         LightGBM's AUC drop and writes `permutation_importance.csv`

Note: The CV numbers printed here come from a single 10-fold split (seed 42).
The individual model AUCs in the presentation are averaged over 3 repeated
10-fold splits; the blend's AUC (0.7833) is the same either way.
"""

from pathlib import Path
import time
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, SplineTransformer


CONTINUOUS_COLS = [
    "RIDAGEYR", "BMXBMI",
    "LBXTC", "LBDHDD", "LBXTR", "LBXGLU", "LBXSCR", "LBXSBU",
    "bmi_x_age",
]

BINARY_COLS = [
    "smoker", "vigorous_pa", "moderate_pa",
    "no_mec_exam", "blood_missing_bmi_present",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the 3 engineered features that clearly helped in ablation (14 features total)."""
    X = df.drop(columns=["id", "label"], errors="ignore").copy()

    # Missingness flags capturing NHANES exam participation regimes (Slide 5)
    X["no_mec_exam"] = (X["BMXBMI"].isna() & X["LBXTC"].isna()).astype(int)
    X["blood_missing_bmi_present"] = (X["BMXBMI"].notna() & X["LBXTC"].isna()).astype(int)

    # Centered Age x BMI interaction for the linear model (Slide 7)
    X["bmi_x_age"] = (X["BMXBMI"] - 28.0) * (X["RIDAGEYR"] - 50.0)
    return X


def create_linear_models() -> dict:
    """Spline logistic regression: reshapes each measurement into a bell curve, then lets its effect bend."""
    continuous_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("quantile_normal", QuantileTransformer(output_distribution="normal", random_state=42)),
        ("splines", SplineTransformer(n_knots=5, degree=3, knots="quantile", include_bias=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("continuous", continuous_pipe, CONTINUOUS_COLS),
            ("binary", "passthrough", BINARY_COLS),
        ],
        remainder="drop",
    )

    logreg = Pipeline([
        ("preprocess", preprocessor),
        ("clf", LogisticRegressionCV(
            Cs=np.logspace(-3, 1, 12),
            cv=5,
            l1_ratios=(0.0,),
            solver="lbfgs",
            scoring="roc_auc",
            max_iter=1000,
            use_legacy_attributes=False,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    return {"Logistic Regression": logreg}


def create_boosted_tree_models() -> dict:
    """Boosted tree models (CatBoost and LightGBM); both handle missing values natively."""
    # Adds shallow, symmetric trees one at a time, each fixing the previous ones' mistakes
    catboost = CatBoostClassifier(
        iterations=750,
        learning_rate=0.02,
        depth=4,
        l2_leaf_reg=12.0,
        random_strength=2.0,
        subsample=0.8,
        eval_metric="Logloss",
        random_seed=42,
        verbose=0,
        thread_count=-1,
        allow_writing_files=False,
    )

    # Grows small trees leaf by leaf, with extra randomness so they differ more
    lightgbm = LGBMClassifier(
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
        n_jobs=-1,
        verbose=-1,
    )

    return {
        "CatBoost": catboost,
        "LightGBM": lightgbm,
    }


def evaluate_models(
    models: dict,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict]]:
    """Run 10-fold Stratified CV per model, returning OOF predictions, averaged test probs, and summary."""
    oof_preds: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}
    summary_rows: list[dict] = []

    for name, model in models.items():
        t0 = time.perf_counter()
        oof = np.zeros(len(y_train), dtype=float)
        fold_test_probs = []

        for train_idx, val_idx in cv_splits:
            m = clone(model)
            m.fit(X_train.iloc[train_idx], y_train[train_idx])
            oof[val_idx] = m.predict_proba(X_train.iloc[val_idx])[:, 1]
            fold_test_probs.append(m.predict_proba(X_test)[:, 1])

        test_prob = np.mean(fold_test_probs, axis=0)
        elapsed = time.perf_counter() - t0
        auc = roc_auc_score(y_train, oof)
        pr_auc = average_precision_score(y_train, oof)
        loss = log_loss(y_train, oof)

        oof_preds[name] = oof
        test_preds[name] = test_prob
        summary_rows.append({
            "Model": name,
            "OOF ROC-AUC": round(auc, 4),
            "OOF PR-AUC": round(pr_auc, 4),
            "OOF Log-Loss": round(loss, 4),
            "Time (s)": round(elapsed, 2),
        })
        print(f"  {name:20s} | ROC-AUC: {auc:.4f} | PR-AUC: {pr_auc:.4f} | Log-Loss: {loss:.4f} ({elapsed:.2f}s)")

    return oof_preds, test_preds, summary_rows


def auc_standard_error(auc: float, n_test: int, positive_rate: float) -> float:
    """Hanley & McNeil (1982) standard error of ROC-AUC on `n_test` samples."""
    n_pos = int(round(n_test * positive_rate))
    n_neg = n_test - n_pos
    q1 = auc / (2 - auc)
    q2 = 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    return float(np.sqrt(var))


def permutation_importance_report(
    model,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    output_csv: Path,
    n_shuffles: int = 3,
) -> None:
    """Shuffle each feature in every held-out fold and record the mean drop in ROC-AUC.

    The model is refitted on each training fold, so every importance is measured on
    people the model never saw. A large drop means the model relies on that feature.
    """
    t0 = time.perf_counter()
    fold_drops = []
    for fold, (train_idx, val_idx) in enumerate(cv_splits):
        rng = np.random.default_rng(fold)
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
        fold_drops.append(drops)

    table = pd.DataFrame(fold_drops)
    report = pd.DataFrame({
        "feature": table.columns,
        "mean_auc_drop": table.mean().to_numpy(),
        "std_across_folds": table.std(ddof=1).to_numpy(),
    }).sort_values("mean_auc_drop", ascending=False)
    report.to_csv(output_csv, index=False)
    print("Permutation importance (mean AUC drop when the feature is shuffled, LightGBM):")
    print(report.round(4).to_string(index=False))
    print(f"Saved to {output_csv} in {time.perf_counter() - t0:.2f}s")


def main() -> None:
    total_start = time.perf_counter()
    project_root = Path(__file__).resolve().parent.parent

    df_train = pd.read_csv(project_root / "data" / "hypertension_train.csv")
    df_test = pd.read_csv(project_root / "data" / "hypertension_test_features.csv")

    X_train = engineer_features(df_train)
    y_train = df_train["label"].to_numpy()
    X_test = engineer_features(df_test)
    print(f"Loaded train={df_train.shape}, test={df_test.shape}, features={X_train.shape[1]}")

    models = {
        **create_linear_models(),
        **create_boosted_tree_models(),
    }

    cv_splits = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X_train, y_train))
    oof_preds, test_preds, summary_rows = evaluate_models(models, X_train, y_train, X_test, cv_splits)

    # Simple equal 1/3 average across the three models — nothing extra to tune or overfit (Slide 10)
    ensemble_oof = np.mean(list(oof_preds.values()), axis=0)
    ensemble_test = np.mean(list(test_preds.values()), axis=0)

    ens_auc = roc_auc_score(y_train, ensemble_oof)
    ens_pr_auc = average_precision_score(y_train, ensemble_oof)
    ens_loss = log_loss(y_train, ensemble_oof)
    fold_aucs = [roc_auc_score(y_train[va], ensemble_oof[va]) for _, va in cv_splits]
    test_se = auc_standard_error(ens_auc, n_test=len(X_test), positive_rate=float(y_train.mean()))

    summary_rows.append({
        "Model": "Ensemble (Equal Avg)",
        "OOF ROC-AUC": round(ens_auc, 4),
        "OOF PR-AUC": round(ens_pr_auc, 4),
        "OOF Log-Loss": round(ens_loss, 4),
        "Time (s)": 0.0,
    })

    print("\n" + "=" * 78)
    print("MODEL COMPARISON (10-FOLD STRATIFIED CROSS-VALIDATION)")
    print("=" * 78)
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nPer-fold ROC-AUC Mean ± Std: {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs, ddof=1):.4f}")
    print(
        f"Expected chance variation on a {len(X_test):,}-person test set: ±{test_se:.4f} "
        f"(95% CI: {ens_auc - 2 * test_se:.3f}–{ens_auc + 2 * test_se:.3f})"
    )
    print(f">>> Estimated Test Set ROC-AUC (N2 Deliverable): {ens_auc:.4f} <<<\n")

    submission = pd.DataFrame({
        "id": df_test["id"].astype(int).to_numpy(),
        "score": ensemble_test,
    })
    output_csv = project_root / "predictions.csv"
    submission.to_csv(output_csv, index=False)
    print(f"Saved {len(submission):,} test predictions to {output_csv}.\n")

    # Which measurements drive the predictions (reported on slide 12)
    permutation_importance_report(
        models["LightGBM"], X_train, y_train, cv_splits,
        output_csv=project_root / "permutation_importance.csv",
    )
    print(f"\nTotal run time: {time.perf_counter() - total_start:.2f}s")


if __name__ == "__main__":
    main()
