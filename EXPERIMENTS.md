# Experiments log: hypertension prediction

All numbers are out-of-fold ROC-AUC from **3 repeats of 10-fold stratified cross-validation** (seeds 42, 7, 2026), so every variant was compared with the baseline on **identical splits**. A change counts as real only if it beats the baseline by clearly more than the fold-to-fold noise (|t| > 2 on the paired per-fold differences). Script: `src/train_and_predict_v2.py`.

## Headline

| | ROC-AUC |
| --- | --- |
| v1 ensemble, as reported by v1 (weights learned and scored on the same predictions) | 0.7835 |
| Ensemble, honest nested estimate (weights learned without the scored fold) | **0.7833** |
| Single folds of 1,700 people | 0.768 to 0.805 |
| Chance variation on the 5,655-person hidden test set | ±0.0077 (1 s.e.); 95% range ≈ 0.768–0.799 |

**Conclusion:** the v1 pipeline is already at this dataset's ceiling. None of the roughly 100 variants below (features, tuning, 11 model families, 6 ways of combining models) improved the AUC beyond noise. The hidden-test score will vary by about ±0.008 from luck alone, which is larger than any difference between the models we tried. Claims of 0.79–0.80 from a single 20% split (s.e. ≈ 0.010) are consistent with a true AUC of about 0.783.

## 1. Feature ablation

Remove one engineered feature (or add one candidate) and compare with the full 18-feature set.

| Change | Logistic | CatBoost | LightGBM | 3-model average |
| --- | --- | --- | --- | --- |
| Baseline (18 features) | 0.7816 | 0.7828 | 0.7831 | 0.7833 |
| Raw 11 features only | **−0.0088** | −0.0004 | +0.0000 | **−0.0018** |
| Drop `no_mec_exam` | **−0.0020** | +0.0004 | −0.0002 | **−0.0003** |
| Drop `blood_missing_bmi_present` | **−0.0008** | −0.0003 | −0.0002 | −0.0002 |
| Drop `bmi_x_age` | **−0.0028** | −0.0001 | +0.0000 | **−0.0005** |
| Drop `non_hdl_chol` / `tc_hdl_ratio` / `tyg_bmi` / `bun_scr_ratio` | ≈ 0 | ≈ 0 | ≈ 0 | ≈ 0 |
| Add TG/HDL, TyG, age ≥ 80 flag, missing count, glucose ≥ 126 flag, fasting-sample flag | ≤ 0 | ≈ 0 | ≈ 0 | ≤ 0 |

*Reading:* the engineered features matter for **logistic regression** (+0.009 in total), mainly the two missingness flags and age × BMI. A linear model cannot build interactions or "is this missing" signals by itself, while tree models discover them through splits. The four clinical ratios are neutral but harmless and were kept. None of the six candidate features helped.

## 2. Tuning (random search; number of trees chosen with staged predictions)

| Model | Trials | Best 3×10-fold AUC | Comparison |
| --- | --- | --- | --- |
| LightGBM | 14 | 0.7830 | v1 settings: 0.7831 → keep v1 |
| XGBoost | 10 | 0.7822 | below CatBoost and LightGBM |
| HistGradientBoosting | 10 | 0.7817 | below CatBoost and LightGBM |
| CatBoost | not run | – | LightGBM showed the plateau |

## 3. Logistic regression variants

| Variant | AUC | vs v1 |
| --- | --- | --- |
| v1: quantile-normal + 5-knot splines + L2 | 0.7816 | – |
| 8 knots | 0.7803 | −0.0014 |
| + pairwise interactions of the raw lab values | 0.7807 | −0.0010 |
| + pairwise interactions including lifestyle flags | 0.7805 | −0.0012 |

More flexibility overfits; v1 kept.

## 4. Seed averaging and blending (nested evaluation)

| Blend | Log-loss weights | Plain mean | Rank mean |
| --- | --- | --- | --- |
| v1: Logistic + CatBoost + LightGBM (1 seed) | 0.7833 | 0.7833 | 0.7833 |
| Same, boosted trees averaged over 3 seeds | 0.7833 | 0.7833 | 0.7833 |
| + XGBoost + HistGB | 0.7832 | 0.7832 | 0.7832 |
| + XGBoost | 0.7832 | 0.7833 | 0.7833 |
| + HistGB | 0.7832 | 0.7833 | 0.7833 |

Seed averaging alone: +0.0001 for CatBoost and LightGBM (noise). It is kept in v2 because it makes the submitted probabilities less dependent on one random seed, at no cost in accuracy.

## 5. Everything else we tried (round 2)

**Other model families**, each alone (3×10-fold):

| Model | AUC | vs LightGBM |
| --- | --- | --- |
| LightGBM, averaged over 10 seeds | 0.7832 | +0.0000 |
| CatBoost, averaged over 10 seeds | 0.7830 | −0.0001 |
| CatBoost, tuned (6-trial search) | 0.7829 | −0.0003 |
| LightGBM with monotonic constraints (risk can't fall with age or BMI) | 0.7829 | −0.0002 |
| Explainable Boosting Machine (EBM) | 0.7809 | −0.0023 |
| Random forest (500 trees, min leaf 50) | 0.7799 | −0.0033 |
| Extra trees | 0.7796 | −0.0035 |
| Neural network (MLP 64-32, 3 seeds) | 0.7781 | −0.0051 |
| RBF-kernel SVM (Nystroem approximation + logistic) | 0.7778 | −0.0054 |
| k-NN (k = 150, distance-weighted) | 0.7556 | −0.0276 |

**Combining methods**, nested (combination learned on 9 folds, scored on the 10th), against the v1 blend at 0.7833:

| Method | AUC | vs v1 |
| --- | --- | --- |
| All 14 models, log-loss weights | 0.7832 | −0.0001 |
| All 14 models, greedy ensemble selection (Caruana) maximising AUC | 0.7832 | −0.0001 |
| All 14 models, logistic-regression stacking | 0.7829 | −0.0003 |
| Same, stacking with age as an extra input | 0.7828 | −0.0003 |
| v1's 3 models, logistic stacking | 0.7832 | +0.0000 |
| v1's 3 models + any single extra model | 0.7832–0.7833 | −0.0001 to +0.0000 |

**A lesson in itself.** The best CatBoost trial scored 0.7833 on the single split used for the search, but 0.7829 when re-checked on all three repeats. A one-split "improvement" of +0.0005 was luck. That is exactly why every decision here is based on repeated CV.

**Conclusion of round 2:** About 30 more variants, none better than v1 beyond noise. Around 0.783 is the ceiling of these 11 measurements for every model family tested, linear, kernel, neural, bagged trees and boosted trees alike.

## 6. Permutation importance (LightGBM, held-out folds)

AUC drop when a feature is shuffled. Full table in `permutation_importance.csv`.

| Feature | AUC drop |
| --- | --- |
| Age | 0.239 |
| BMI | 0.008 |
| Missed the exam (`no_mec_exam`) | 0.006 |
| Age × BMI | 0.002 |
| Total cholesterol | 0.002 |
| Creatinine, smoker, no blood test | 0.001 each |
| All others | < 0.001 |

Age dominates; BMI and exam attendance follow. Blood pressure itself is not in the data, which is the main reason performance plateaus near 0.78.

## What changed in v2

1. CatBoost and LightGBM are averaged over 3 seeds (stability).
2. XGBoost and HistGradientBoosting (tuned) are trained and reported as evaluated alternatives; they are not in the blend.
3. A nested (honest) ensemble estimate is reported as the expected test AUC.
4. The test-set chance variation is printed.
5. Step 6 computes permutation importance for the report.

Unchanged: features, logistic regression, and the CatBoost and LightGBM settings.

## Environment used

Python 3.13, scikit-learn 1.9.1, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, lightgbm 4.7.0, catboost 1.2.10, xgboost 3.4.1. The code uses recent scikit-learn API (`l1_ratios` without `penalty`, `use_legacy_attributes`), so pin `scikit-learn>=1.9` and add `catboost`, `lightgbm`, `xgboost` and `scipy` to `pyproject.toml`.
