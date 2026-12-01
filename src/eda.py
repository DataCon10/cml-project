import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Exploratory data and feature analysis

    This notebook covers the dataset checks and feature analyses behind the final model:

    1. Missing values in train and test, and whether being missing relates to hypertension
    2. The two "skipped part of the exam" groups behind our missingness flags
    3. Duplicate rows: do identical people have identical labels?
    4. Train vs test: do the two files look alike?
    5. A statistical test for every feature (raw and engineered)
    6. Age-adjusted check: which links survive once we compare people of the same age?
    7. Strongly correlated feature pairs (multicollinearity)

    Each step ends with a short **"What this means"** note for the report.
    """)
    return


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path
    from scipy import stats
    from sklearn.metrics import roc_auc_score

    return Path, mo, np, pd, plt, roc_auc_score, stats


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Step 1: Load the data
    """)
    return


@app.cell
def _(Path, pd):
    current_dir = Path(__file__).parent
    data_dir = current_dir.parent / "data"

    df_train = pd.read_csv(data_dir / "hypertension_train.csv")
    df_test = pd.read_csv(data_dir / "hypertension_test_features.csv")

    continuous_cols = ["RIDAGEYR", "BMXBMI", "LBXTC", "LBDHDD", "LBXTR", "LBXGLU", "LBXSCR", "LBXSBU"]
    binary_cols = ["smoker", "vigorous_pa", "moderate_pa"]
    feature_cols = continuous_cols + binary_cols

    print("Train:", df_train.shape, " Test:", df_test.shape)
    print("Share with hypertension in train:", round(df_train["label"].mean(), 4))
    return binary_cols, continuous_cols, df_test, df_train, feature_cols


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Step 2: Missing values

    For each feature: how often it is missing in train and test, and the hypertension rate
    among people where it is missing vs present.
    """)
    return


@app.cell
def _(df_test, df_train, feature_cols, pd):
    missing_rows = []
    for _col in feature_cols:
        _is_missing = df_train[_col].isna()
        _rate_missing = None
        if _is_missing.sum() > 0:
            _rate_missing = round(df_train.loc[_is_missing, "label"].mean(), 3)
        missing_rows.append({
            "feature": _col,
            "missing_train_%": round(100 * _is_missing.mean(), 1),
            "missing_test_%": round(100 * df_test[_col].isna().mean(), 1),
            "hypertension_rate_if_missing": _rate_missing,
            "hypertension_rate_if_present": round(df_train.loc[~_is_missing, "label"].mean(), 3),
        })
    missing_table = pd.DataFrame(missing_rows)
    missing_table
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What this means**

    - Glucose and triglycerides are missing for 56–57% of people: NHANES measures them only in a
      **fasting subsample**, so this is by design, not an error. Being missing there says almost
      nothing about hypertension (25.6% vs 25.3%).
    - Cholesterol, HDL, creatinine and urea are missing for about 10% (no blood test), and BMI for 6%
      (no physical exam). People missing BMI have a much **lower** hypertension rate (17.6% vs 25.9%).
    - Train and test have the same missing shares, so the test set was drawn the same way.
    - Missing values must be handled: the boosted trees do it natively, and the logistic regression
      fills them with the median inside the pipeline.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Step 3: The two "skipped part of the exam" groups

    NHANES first interviews people at home, then invites them to a mobile examination centre (MEC)
    for body measurements and blood tests. Two groups stand out:

    - **No exam at all:** BMI and cholesterol both missing (flag `no_mec_exam`)
    - **Exam but no blood test:** BMI present, cholesterol missing (flag `blood_missing_bmi_present`)
    """)
    return


@app.cell
def _(df_train, pd):
    no_exam = df_train["BMXBMI"].isna() & df_train["LBXTC"].isna()
    exam_no_blood = df_train["BMXBMI"].notna() & df_train["LBXTC"].isna()
    full_exam = df_train["BMXBMI"].notna() & df_train["LBXTC"].notna()

    exam_rows = []
    for _name, _mask in [("No exam", no_exam), ("Exam, no blood test", exam_no_blood), ("Full exam", full_exam)]:
        exam_rows.append({
            "group": _name,
            "people": int(_mask.sum()),
            "share_%": round(100 * _mask.mean(), 1),
            "hypertension_rate": round(df_train.loc[_mask, "label"].mean(), 3),
            "mean_age": round(df_train.loc[_mask, "RIDAGEYR"].mean(), 1),
        })
    exam_table = pd.DataFrame(exam_rows)
    exam_table
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What this means**

    - People who **skipped the exam** (4.5%) have a hypertension rate of only 12.7%, half the
      average, even though they are slightly **older** than everyone else. Age would predict the
      opposite, so something else is going on.
    - A likely explanation: the diagnosis partly relies on **blood pressure measured at the exam**.
      Without the exam, hypertension can only come from what people report, so some cases are missed.
    - People examined **without a blood test** (5.6%) have a *higher* rate (33.7%).
    - This justifies the two missingness flags: they capture how the label was recorded, which no
      lab value can. In the ablation, removing `no_mec_exam` cost the logistic regression 0.002 AUC.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Step 4: Duplicate rows

    The training set contains rows with identical feature values. Who are they, and do identical people
    always have the same label?
    """)
    return


@app.cell
def _(df_train, feature_cols):
    is_duplicate = df_train.duplicated(subset=feature_cols, keep=False)
    duplicates = df_train[is_duplicate]

    groups = duplicates.groupby(feature_cols, dropna=False)["label"]
    group_sizes = groups.size()
    group_rates = groups.mean()

    conflicting = 0
    rows_in_conflicting = 0
    # loop by position: the group keys contain missing values, which break lookups by key
    for _i in range(len(group_rates)):
        _rate = group_rates.iloc[_i]
        if 0 < _rate < 1:
            conflicting = conflicting + 1
            rows_in_conflicting = rows_in_conflicting + int(group_sizes.iloc[_i])

    no_measurements = duplicates["LBXTC"].isna() & duplicates["BMXBMI"].isna()

    print("Duplicate rows:", len(duplicates), "in", len(group_sizes), "groups")
    print("Share of duplicate rows with no exam measurements:", round(no_measurements.mean(), 3))
    print("Groups whose people have DIFFERENT labels:", conflicting, "(", rows_in_conflicting, "rows )")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What this means**

    - 647 rows fall into 192 groups of identical people. **97.5% of them skipped the exam**, so all
      we know about them is age plus the three yes/no answers. Many people share such a short profile.
      They are not copy errors, so we keep them.
    - In 44 groups, people with **exactly the same features have different diagnoses**. No model can
      get all of them right. This is irreducible noise (the σ² term of the bias-variance
      decomposition), a small, concrete reason why no model reaches a perfect score.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Step 5: Train vs test

    If the hidden test set looks like the training set, our cross-validation score should carry over.
    For continuous features we compare medians and use a **Kolmogorov–Smirnov (KS) test**: the KS
    statistic is the largest gap between the two distributions (0 = identical, 1 = completely different).
    """)
    return


@app.cell
def _(binary_cols, continuous_cols, df_test, df_train, pd, stats):
    shift_rows = []
    for _col in continuous_cols:
        _train_values = df_train[_col].dropna()
        _test_values = df_test[_col].dropna()
        _ks = stats.ks_2samp(_train_values, _test_values)
        shift_rows.append({
            "feature": _col,
            "train": "median " + str(round(_train_values.median(), 2)),
            "test": "median " + str(round(_test_values.median(), 2)),
            "KS_statistic": round(_ks.statistic, 3),
            "p_value": round(_ks.pvalue, 3),
        })
    for _col in binary_cols:
        shift_rows.append({
            "feature": _col,
            "train": "share " + str(round(df_train[_col].mean(), 3)),
            "test": "share " + str(round(df_test[_col].mean(), 3)),
            "KS_statistic": None,
            "p_value": None,
        })
    shift_table = pd.DataFrame(shift_rows)
    shift_table
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What this means**

    - Every KS statistic is at most 0.033: the largest gap between the train and test distributions is
      about 3 percentage points. Medians and yes/no shares are practically identical.
    - A few p-values fall just under 0.05 (age, HDL, triglycerides). With 8 tests, one or two small
      p-values are expected by chance, and the gaps themselves are tiny.
    - So the test set was drawn from the same population, and our cross-validation AUC (about 0.783)
      is a fair estimate of the hidden-test score, up to the ±0.008 chance variation.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Step 6: A statistical test for every feature

    We add the 7 candidate engineered features (the 3 kept in `train_and_predict.py` plus 4 clinical
    ratios evaluated and later dropped for multicollinearity) and test each one:

    - **Continuous:** Mann–Whitney U test, which compares the two groups without assuming a bell curve
      (good for skewed lab values).
    - **Yes/no:** chi-square test on the 2×2 table.
    - **Single-feature AUC:** if we ranked people by this feature alone, how often would someone with
      hypertension come above someone without it? 0.5 = no signal. Below 0.5 means *higher values go
      with lower risk*, so the strength is the distance from 0.5.

    With about 17,000 people almost every p-value is tiny, so the **AUC is the better guide to how
    much a feature matters**; the p-value only says the link is not chance.
    """)
    return


@app.cell
def _(df_train, np):
    features = df_train.drop(columns=["id", "label"]).copy()
    features["no_mec_exam"] = (features["BMXBMI"].isna() & features["LBXTC"].isna()).astype(int)
    features["blood_missing_bmi_present"] = (features["BMXBMI"].notna() & features["LBXTC"].isna()).astype(int)
    features["non_hdl_chol"] = features["LBXTC"] - features["LBDHDD"]
    features["tc_hdl_ratio"] = features["LBXTC"] / features["LBDHDD"]
    features["tyg_bmi"] = np.log(features["LBXTR"] * features["LBXGLU"] / 2.0) * features["BMXBMI"]
    features["bun_scr_ratio"] = features["LBXSBU"] / features["LBXSCR"]
    features["bmi_x_age"] = (features["BMXBMI"] - 28.0) * (features["RIDAGEYR"] - 50.0)
    features = features.replace([np.inf, -np.inf], np.nan)
    labels = df_train["label"]
    return features, labels


@app.cell
def _(features, labels, pd, roc_auc_score, stats):
    test_rows = []
    for _col in features.columns:
        _present = features[_col].notna()
        _values = features.loc[_present, _col]
        _y = labels[_present]
        _auc = roc_auc_score(_y, _values)

        if _values.nunique() <= 2:
            _table = pd.crosstab(_values, _y)
            _p = stats.chi2_contingency(_table).pvalue
            _compare = "rate " + str(round(_y[_values == 1].mean(), 3)) + " if 1 vs " + str(round(_y[_values == 0].mean(), 3)) + " if 0"
            _test = "chi-square"
        else:
            _p = stats.mannwhitneyu(_values[_y == 1], _values[_y == 0]).pvalue
            _compare = "median " + str(round(_values[_y == 1].median(), 2)) + " (yes) vs " + str(round(_values[_y == 0].median(), 2)) + " (no)"
            _test = "Mann-Whitney"

        test_rows.append({
            "feature": _col,
            "test": _test,
            "hypertension yes vs no": _compare,
            "p_value": float("%.1e" % _p),
            "single_feature_AUC": round(_auc, 3),
            "strength": round(abs(_auc - 0.5), 3),
        })
    feature_tests = pd.DataFrame(test_rows).sort_values("strength", ascending=False)
    feature_tests
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What this means**

    - **Age alone has an AUC of 0.764.** Our full ensemble reaches 0.783, so all the other
      measurements together add only about **0.02**. This is the clearest evidence for the ceiling.
    - Next come glucose (0.621), urea (0.611) and creatinine (0.584), then vigorous activity (0.427:
      people who exercise have *lower* risk).
    - HDL cholesterol is the only feature that is not significant on its own (p ≈ 0.08).
    - Every engineered feature is weak alone (AUC 0.47–0.57). That fits the ablation: they help the
      logistic regression by adding combinations and missingness signals, not big new information.
    - Careful: these are one-feature-at-a-time links. Many could simply reflect age, which Step 7 checks.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Step 7: Age-adjusted check

    Older people have higher glucose, more kidney problems *and* more hypertension. So a feature can
    look predictive only because it tracks age. To check, we compute the single-feature AUC **within
    each age decade** (20s, 30s, …, 80) and average it, weighted by group size. If a link is real, it
    stays away from 0.5 within age groups; if it was only age, it falls back towards 0.5.
    """)
    return


@app.cell
def _(features, labels, np, pd, roc_auc_score):
    age_decade = (features["RIDAGEYR"] // 10).clip(upper=8)
    columns_to_check = ["BMXBMI", "LBXTC", "LBDHDD", "LBXTR", "LBXGLU", "LBXSCR", "LBXSBU",
                        "non_hdl_chol", "tc_hdl_ratio", "tyg_bmi", "bun_scr_ratio",
                        "smoker", "vigorous_pa", "moderate_pa"]

    age_rows = []
    for _col in columns_to_check:
        _present = features[_col].notna()
        _overall = roc_auc_score(labels[_present], features.loc[_present, _col])

        _aucs = []
        _sizes = []
        for _decade in sorted(age_decade.unique()):
            _mask = _present & (age_decade == _decade)
            if labels[_mask].nunique() < 2:
                continue
            _aucs.append(roc_auc_score(labels[_mask], features.loc[_mask, _col]))
            _sizes.append(_mask.sum())
        _within = np.average(_aucs, weights=_sizes)

        age_rows.append({
            "feature": _col,
            "AUC_overall": round(_overall, 3),
            "AUC_within_age_groups": round(_within, 3),
            "strength_overall": round(abs(_overall - 0.5), 3),
            "strength_within_age": round(abs(_within - 0.5), 3),
        })
    age_adjusted = pd.DataFrame(age_rows).sort_values("strength_within_age", ascending=False)
    age_adjusted
    return (age_adjusted,)


@app.cell
def _(age_adjusted, plt):
    fig_age, ax_age = plt.subplots(figsize=(10, 6))
    _positions = list(range(len(age_adjusted)))
    ax_age.barh([p + 0.2 for p in _positions], age_adjusted["strength_overall"], height=0.4,
                color="#9AA6BA", label="All ages together")
    ax_age.barh([p - 0.2 for p in _positions], age_adjusted["strength_within_age"], height=0.4,
                color="#E0704F", label="Within age groups")
    ax_age.set_yticks(_positions)
    ax_age.set_yticklabels(age_adjusted["feature"])
    ax_age.invert_yaxis()
    ax_age.set_xlabel("Strength of link = |single-feature AUC − 0.5|")
    ax_age.set_title("Which links survive once age is held constant?")
    ax_age.legend()
    plt.tight_layout()
    fig_age
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What this means**

    - **Mostly age in disguise:** urea (0.611 → 0.498, no link left), glucose (0.621 → 0.559),
      creatinine (0.584 → 0.535) and, notably, **physical activity** (vigorous 0.427 → 0.491,
      moderate 0.463 → 0.502). Exercise looked protective mainly because younger people exercise more.
    - **Stronger once age is held constant:** BMI (0.548 → 0.584) and the TyG-BMI index
      (0.568 → 0.591). Among people of the same age, heavier people clearly have more hypertension.
      That fits BMI being the second most important feature in the permutation importance.
    - **HDL cholesterol** goes from no link to a protective one (0.509 → 0.464): within an age group,
      higher "good" cholesterol goes with lower risk.
    - **Total cholesterol** barely changes (0.543 → 0.539): a weak but genuine link.
    - This is why the models gain little beyond age: much of the other features' signal *was* age.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Step 8: Strongly correlated features (multicollinearity)

    Pairs of continuous features that move together (Spearman rank correlation, robust to skew).
    Strongly correlated features carry overlapping information.
    """)
    return


@app.cell
def _(features, pd):
    continuous_all = ["RIDAGEYR", "BMXBMI", "LBXTC", "LBDHDD", "LBXTR", "LBXGLU", "LBXSCR", "LBXSBU",
                      "non_hdl_chol", "tc_hdl_ratio", "tyg_bmi", "bun_scr_ratio", "bmi_x_age"]
    correlations = features[continuous_all].corr(method="spearman")

    pair_rows = []
    for _i in range(len(continuous_all)):
        for _j in range(_i + 1, len(continuous_all)):
            _a = continuous_all[_i]
            _b = continuous_all[_j]
            pair_rows.append({"feature_1": _a, "feature_2": _b,
                              "spearman": round(correlations.loc[_a, _b], 2),
                              "abs": abs(correlations.loc[_a, _b])})
    top_pairs = pd.DataFrame(pair_rows).sort_values("abs", ascending=False).head(8).drop(columns="abs")
    top_pairs
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What this means**

    - BMI and TyG-BMI correlate at +0.95, total and non-HDL cholesterol at +0.91. Each pair is
      almost the same information twice.
    - That explains the ablation result: removing the four clinical ratios changes nothing, because
      their raw partners are already present — so we drop them in the final 14-feature pipeline
      (`train_and_predict.py`).
    - For logistic regression, strongly correlated inputs can make individual coefficients unstable;
      our **L2 (ridge) penalty** handles any remaining collinearity by shrinking them together.
      Tree models are not affected: they simply split on whichever copy is more useful.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Summary for the report

    1. **Missingness is informative.** Skipping the exam halves the hypertension rate (12.7% vs about
       26%), probably because blood pressure is measured at the exam. This justifies the missingness flags.
    2. **Duplicates are real people** with very short profiles (no exam data), and 44 groups of
       identical people have different diagnoses: irreducible noise.
    3. **Train and test match** (every KS statistic ≤ 0.033), so the CV score should carry over.
    4. **Age alone reaches AUC 0.764,** and the ensemble 0.783: the other measurements add about 0.02.
    5. **Holding age constant,** BMI's link gets stronger, while urea's, glucose's and exercise's
       links mostly disappear: they were partly age in disguise.
    6. **Several candidate clinical ratios duplicate raw features** (BMI ~ TyG-BMI +0.95, total ~
       non-HDL cholesterol +0.91), which explains why dropping them in the final 14-feature model
       changes no AUC.
    """)
    return


if __name__ == "__main__":
    app.run()
