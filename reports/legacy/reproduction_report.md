# Legacy notebook reproduction report

Re-run of `2_Notebook/credit-fraud-analytics.ipynb` (unchanged original) in the pinned legacy environment, compared number by number with the original outputs. Reproducing these numbers shows that the legacy results are reproducible; it does **not** make them valid estimates of performance on unseen data (see `docs/audit/phase0_repository_audit.md`).

## Run

- Started (UTC): 2026-12-21T07:57:40+00:00; runtime: 12.4 min
- Python 3.11.9 on Windows-10-10.0.26300-SP0
- Packages: catboost 1.2.10, category-encoders 2.6.4, highspy 1.16.1, imbalanced-learn 0.11.0, lightgbm 4.6.0, matplotlib 3.8.4, numpy 1.26.4, pandas 2.2.3, pyomo 6.11.0, scikit-learn 1.3.2, scipy 1.11.4, seaborn 0.13.2, xgboost 2.1.4
- Only change to the copy: cell 5, data path `/kaggle/input/bank-account-fraud-dataset-neurips-2022/Base.csv` replaced by `1_Data/raw/Base.csv`
- Original notebook unchanged after the run: yes

## Result

- Cells with identical output: 19
- Cells within tolerance: 1
- Cells with differences beyond tolerance: 1 (1 of them only at floating-point precision)
- Cells without output: 6

Tolerance: data-preparation cells must match exactly; modelling cells may differ by 0.005 absolute or 0.5% relative per number. Logs, timings and warnings are ignored. A failed cell whose values differ by less than 1e-12 relative is labelled 'floating-point precision'; the label is informational and does not change the pass/fail rules.

## Headline numbers

| Item | Original | Reproduced | Difference | Match |
|---|---|---|---|---|
| Rows in Base.csv | 1000000 | 1000000 | 0 | yes |
| Fraud cases in Base.csv | 11029 | 11029 | 0 | yes |
| Notebook test set rows (months 5-7) | 324334 | 324334 | 0 | yes |
| Notebook test set fraud cases | 4289 | 4289 | 0 | yes |
| Training rows after undersampling | 25647 | 25647 | 0 | yes |
| Validation rows after undersampling | 7440 | 7440 | 0 | yes |
| Tuned CatBoost: best parameters | {'learning_rate': 0.1, 'l2_leaf_reg': 1, 'iterations': 500, 'depth': 10, 'class_weights': [1, 10], 'border_count': 128} | {'learning_rate': 0.1, 'l2_leaf_reg': 1, 'iterations': 500, 'depth': 10, 'class_weights': [1, 10], 'border_count': 128} | 0 | yes |
| Tuned CatBoost: CV precision | 0.8112877473213272 | 0.8112877473213272 | 0 | yes |
| Validation ROC-AUC (tuned CatBoost) | 0.8809 | 0.8809 | 0 | yes |
| Threshold for validation precision >= 0.55 | 0.073 | 0.073 | 0 | yes |
| Validation recall at that threshold | 0.952 | 0.952 | 0 | yes |
| Validation cost reduction (%) | 70.25 | 70.25 | 0 | yes |
| Test ROC-AUC (notebook test set) | 0.9146 | 0.9146 | 0 | yes |
| Test fraud recall at threshold 0.5 | 0.8757 | 0.8757 | 0 | yes |
| Test fraud precision at threshold 0.073 | 0.0252 | 0.0252 | 0 | yes |
| Test fraud recall at threshold 0.073 | 0.9676 | 0.9676 | 0 | yes |
| Test cost at threshold 0.5 (Rp) | 5,949,350,000 | 5,949,350,000 | 0 | yes |
| Test cost at threshold 0.073 (Rp) | 8,720,300,000 | 8,720,300,000 | 0 | yes |
| Two-layer review cost, best on validation (Rp) | 953,200,000 | 953,200,000 | 0 | yes |
| Two-layer review cost, best on test (Rp) | 5,949,350,000 | 5,949,350,000 | 0 | yes |
| Pyomo thresholds (review_t, auto_t) | 0.600, auto_t=0.650 | 0.600, auto_t=0.650 | 0 | yes |
| Final review-layer cost (Rp) | 5,967,200,000 | 5,967,200,000 | 0 | yes |

## Benchmark (original validation set, threshold 0.5)

| Model | ROC-AUC original | ROC-AUC reproduced | Cost original (Rp) | Cost reproduced (Rp) |
|---|---:|---:|---:|---:|
| CatBoost | 0.884935 | 0.884935 | 1,105,700,000 | 1,105,700,000 |
| XGBoost | 0.879427 | 0.879427 | 1,504,650,000 | 1,504,650,000 |
| LogisticRegression | 0.877274 | 0.877192 | 3,582,250,000 | 3,587,100,000 |
| AdaBoost | 0.885184 | 0.885184 | 3,682,250,000 | 3,682,250,000 |
| ExtraTrees | 0.873218 | 0.873218 | 3,705,850,000 | 3,705,850,000 |
| KNN | 0.778275 | 0.778275 | 3,827,800,000 | 3,827,800,000 |
| RandomForest | 0.87808 | 0.87808 | 4,239,500,000 | 4,239,500,000 |
| GradientBoosting | 0.888598 | 0.88859 | 4,290,700,000 | 4,290,700,000 |
| BalancedBagging | 0.850495 | 0.850495 | 4,523,450,000 | 4,523,450,000 |
| LightGBM | 0.884144 | 0.884144 | 4,694,550,000 | 4,694,550,000 |

## Cell by cell

| Cell | Section | Status | Numbers | Max abs diff | Max rel diff |
|---:|---|---|---:|---:|---:|
| 1 | (no title) | no output | 0 | 0 | 0.00e+00 |
| 3 | Sections: | no output | 0 | 0 | 0.00e+00 |
| 5 | Fraud Analytics Dataset | identical | 108 | 0 | 0.00e+00 |
| 6 | df.head() | identical | 119 | 0 | 0.00e+00 |
| 7 | Test Data Preparation | identical | 3 | 0 | 0.00e+00 |
| 8 | `fraud_bool = 0` : Normal transactions (988,971) | identical | 2 | 0 | 0.00e+00 |
| 9 | df.describe() | identical | 186 | 0 | 0.00e+00 |
| 10 | df = df.drop_duplicates().reset_index(drop=True) | no output | 0 | 0 | 0.00e+00 |
| 11 | This section calculates the correlation between each numerical feature | identical | 57 | 0 | 0.00e+00 |
| 12 | for col in cat_cols: | identical | 53 | 0 | 0.00e+00 |
| 13 | Skewness Analysis (from dataset): | different (floating-point precision) | 33 | 1.24e-14 | 2.54e-14 |
| 14 | for i in cat_cols: | identical | 32 | 0 | 0.00e+00 |
| 15 | Original dataset is highly imbalanced (normal >> fraud). To help the m | no output | 0 | 0 | 0.00e+00 |
| 16 | Approach: | identical | 8 | 0 | 0.00e+00 |
| 17 | Observations: | identical | 32 | 0 | 0.00e+00 |
| 19 | 1. The 'month' column is dropped from all datasets (train, test, valid | identical | 7 | 0 | 0.00e+00 |
| 20 | X_train_scaled.info() | identical | 107 | 0 | 0.00e+00 |
| 21 | 1. Purpose: Generate synthetic samples for the minority class (fraud)  | no output | 0 | 0 | 0.00e+00 |
| 23 | 1. Models Included: | no output | 0 | 0 | 0.00e+00 |
| 24 | 1. Purpose: | close | 151 | 4.85e+06 | 4.03e-03 |
| 26 | 1. The CatBoost model was previously identified as the best-performing | identical | 9 | 0 | 0.00e+00 |
| 28 | 1. Key Observations: | identical | 60 | 0 | 0.00e+00 |
| 29 | 1. Purpose | identical | 35 | 0 | 0.00e+00 |
| 31 | 1. Compare model performance on the test set using default threshold ( | identical | 56 | 0 | 0.00e+00 |
| 32 | 1. Purpose | identical | 35 | 0 | 0.00e+00 |
| 34 | 1. Purpose | identical | 2 | 0 | 0.00e+00 |
| 35 | 1. Purpose | identical | 12 | 0 | 0.00e+00 |

## Example differences

**Cell 13** (different (floating-point precision); largest relative difference 2.54e-14)

- original: `fraud_bool skewness: 9.363824201536797`
- reproduced: `fraud_bool skewness: 9.363824201536785`
- original: `income skewness: -0.38633683223567405`
- reproduced: `income skewness: -0.38633683223567356`
- original: `name_email_similarity skewness: 0.04283943464611015`
- reproduced: `name_email_similarity skewness: 0.04283943464610906`

**Cell 24** (close; largest relative difference 4.03e-03)

- original: `[[3817  745]`
- reproduced: `[[3820  742]`
- original: `[ 709 2169]]`
- reproduced: `[ 710 2168]]`
- original: `Precision: 0.7443`
- reproduced: `Precision: 0.7450`
