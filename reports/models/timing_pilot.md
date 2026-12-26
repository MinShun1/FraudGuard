# Timing and peak-memory pilot (Phase 2, milestone M1)

**Status:** complete
**Run:** 2026-12-21T12:35:54+00:00 UTC, 54.1 min, 41 of 41 jobs
**Data:** development fold 2 only (fit months 0-3, evaluation month 4); loaded months [0, 1, 2, 3, 4]. Month 5 and the test months 6-7 were not loaded. Evaluation row counts come from the `month` column alone.
**No model performance:** models were fitted and scored only to time those steps. No score or metric left the job processes, and none is reported.

## Conditions

| Item | Value |
|---|---|
| Processor | AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD (8 cores, 16 threads) |
| RAM | 15.8 GB total; 7.41 GB available at the start, 7.90 GB at the end |
| Memory budget B at the start | 6.41 GB (available minus 1.00 GB, capped at 8.00 GB) |
| Watchdog limit | B + 0.50 GB |
| Threads per job | 8 |
| Python and libraries | Python 3.11.9; numpy 2.4.6, pandas 2.3.3, scikit-learn 1.9.1, catboost 1.2.10, lightgbm 4.6.0, xgboost 2.1.4, imbalanced-learn 0.14.2, category-encoders 2.13.0, psutil 7.2.2 |
| Code | commit `49b0205`; `configs/training.yaml` SHA-256 `04f1a5f5a861...` |

## What was measured

- `stage_a/<type>`: the notebook's settings at the Stage A class mix (all fraud plus 25% of legitimate rows), mapped missing codes, preprocessing suited to the type.
- `worst_case/<type>`: the most expensive point of the type's search space at the natural class mix, with balanced weights; CatBoost, LightGBM and XGBoost also score the full evaluation month every round, with no early stopping.
- `legacy_reference`: the original recipe (2x legitimate undersampling, target and one-hot encoding, RobustScaler, SMOTE, tuned CatBoost with depth 10) at its own size on fold 2.
- Each job ran alone in a child process with the data loaded as in a real job (lean data types). The job peak is the larger of the sampled process-tree memory (every 0.5 s) and the peak the operating system reports. Inside the job, memory is also recorded per phase: the loading phase (reading and preparing the data) and the model phase (sampling, fitting and scoring). At small sizes the loading phase dominates, so only the model phase shows how memory grows with training rows.

## Measurements

| Configuration | Training rows | Fraud | Features | Load (s) | Fit (s) | Score (s) | Loading peak (MB) | Model peak (MB) | Job peak (MB) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| stage_a/random_forest | 35,000 | 1,313 | 56 | 1.0 | 3.7 | 3.9 | 1,126 | 857 | 1,126 | ok |
| stage_a/random_forest | 140,000 | 5,252 | 56 | 1.0 | 15.8 | 4.2 | 1,127 | 901 | 1,127 | ok |
| stage_a/extra_trees | 35,000 | 1,313 | 56 | 1.1 | 3.6 | 4.0 | 1,126 | 863 | 1,126 | ok |
| stage_a/extra_trees | 140,000 | 5,252 | 56 | 0.9 | 19.5 | 4.2 | 1,128 | 902 | 1,128 | ok |
| stage_a/gradient_boosting | 35,000 | 1,313 | 56 | 0.9 | 64.7 | 1.0 | 1,126 | 837 | 1,126 | ok |
| stage_a/gradient_boosting | 140,000 | 5,252 | 56 | 1.0 | 300.4 | 0.9 | 1,125 | 887 | 1,125 | ok |
| stage_a/adaboost | 35,000 | 1,313 | 56 | 1.0 | 44.1 | 7.8 | 1,129 | 837 | 1,129 | ok |
| stage_a/adaboost | 140,000 | 5,252 | 56 | 0.9 | 213.5 | 7.8 | 1,127 | 885 | 1,127 | ok |
| stage_a/logistic_regression | 35,000 | 1,313 | 56 | 0.9 | 3.4 | 0.2 | 1,128 | 845 | 1,128 | ok |
| stage_a/logistic_regression | 140,000 | 5,252 | 56 | 0.9 | 4.9 | 0.2 | 1,127 | 882 | 1,127 | ok |
| stage_a/knn | 35,000 | 1,313 | 56 | 0.9 | 1.0 | 6.9 | 1,130 | 845 | 1,130 | ok |
| stage_a/knn | 140,000 | 5,252 | 56 | 0.9 | 1.3 | 25.4 | 1,128 | 878 | 1,128 | ok |
| stage_a/balanced_bagging | 35,000 | 1,313 | 56 | 0.9 | 3.4 | 1.5 | 1,128 | 1,068 | 1,128 | ok |
| stage_a/balanced_bagging | 140,000 | 5,252 | 56 | 0.9 | 6.9 | 1.6 | 1,132 | 1,292 | 1,292 | ok |
| stage_a/catboost | 35,000 | 1,313 | 29 | 0.9 | 34.4 | 0.0 | 1,123 | 827 | 1,123 | ok |
| stage_a/catboost | 140,000 | 5,252 | 29 | 0.9 | 59.4 | 0.0 | 1,134 | 953 | 1,134 | ok |
| stage_a/lightgbm | 35,000 | 1,313 | 29 | 0.9 | 2.4 | 0.9 | 1,128 | 815 | 1,128 | ok |
| stage_a/lightgbm | 140,000 | 5,252 | 29 | 0.9 | 3.9 | 0.8 | 1,124 | 862 | 1,124 | ok |
| stage_a/xgboost | 35,000 | 1,313 | 29 | 0.9 | 2.4 | 0.6 | 1,124 | 892 | 1,124 | ok |
| stage_a/xgboost | 140,000 | 5,252 | 29 | 0.9 | 5.7 | 0.6 | 1,129 | 925 | 1,129 | ok |
| worst_case/random_forest | 30,000 | 290 | 56 | 0.9 | 5.9 | 3.4 | 1,128 | 843 | 1,128 | ok |
| worst_case/random_forest | 100,000 | 965 | 56 | 0.9 | 25.8 | 4.4 | 1,128 | 901 | 1,128 | ok |
| worst_case/extra_trees | 30,000 | 290 | 56 | 0.9 | 6.0 | 4.0 | 1,126 | 868 | 1,126 | ok |
| worst_case/extra_trees | 100,000 | 965 | 56 | 0.9 | 36.1 | 5.3 | 1,130 | 947 | 1,130 | ok |
| worst_case/gradient_boosting | 30,000 | 290 | 56 | 0.9 | 138.9 | 2.0 | 1,128 | 853 | 1,128 | ok |
| worst_case/gradient_boosting | 100,000 | 965 | 56 | 0.9 | 543.5 | 2.0 | 1,128 | 856 | 1,128 | ok |
| worst_case/adaboost | 30,000 | 290 | 56 | 1.0 | 37.2 | 8.0 | 1,131 | 836 | 1,131 | ok |
| worst_case/adaboost | 100,000 | 965 | 56 | 1.0 | 142.1 | 8.0 | 1,125 | 871 | 1,125 | ok |
| worst_case/logistic_regression | 30,000 | 290 | 56 | 1.0 | 2.9 | 0.2 | 1,123 | 829 | 1,123 | ok |
| worst_case/logistic_regression | 100,000 | 965 | 56 | 0.9 | 6.9 | 0.2 | 1,129 | 859 | 1,129 | ok |
| worst_case/knn | 30,000 | 290 | 56 | 0.9 | 0.9 | 7.9 | 1,127 | 1,216 | 1,216 | ok |
| worst_case/knn | 100,000 | 965 | 56 | 0.9 | 1.2 | 20.4 | 1,124 | 1,234 | 1,234 | ok |
| worst_case/balanced_bagging | 30,000 | 290 | 56 | 0.9 | 4.2 | 3.1 | 1,127 | 1,090 | 1,127 | ok |
| worst_case/balanced_bagging | 100,000 | 965 | 56 | 0.9 | 7.5 | 3.3 | 1,127 | 1,131 | 1,131 | ok |
| worst_case/catboost | 30,000 | 290 | 29 | 1.0 | 248.3 | 0.1 | 1,132 | 971 | 1,132 | ok |
| worst_case/catboost | 100,000 | 965 | 29 | 0.9 | 329.7 | 0.1 | 1,129 | 1,038 | 1,129 | ok |
| worst_case/lightgbm | 30,000 | 290 | 29 | 0.9 | 39.4 | 7.5 | 1,129 | 941 | 1,129 | ok |
| worst_case/lightgbm | 100,000 | 965 | 29 | 0.9 | 68.8 | 16.9 | 1,124 | 1,051 | 1,124 | ok |
| worst_case/xgboost | 30,000 | 290 | 29 | 0.9 | 132.6 | 3.7 | 1,129 | 987 | 1,129 | ok |
| worst_case/xgboost | 100,000 | 965 | 29 | 0.9 | 151.5 | 4.7 | 1,130 | 1,058 | 1,130 | ok |
| legacy_reference | 21,152 | 10,576 | 30 | 0.9 | 22.3 | 0.4 | 1,125 | 960 | 1,125 | ok |

## Planned job sizes

Training rows of the planned jobs, from the training months' counts. Tuned strategies use their largest setting (S3 at 1:20).

| Job | Rows |
|---|---:|
| stage_a_fold1 | 102,182 |
| s1_fold1 | 11,688 |
| s2_fold1 | 397,039 |
| s3_fold1 | 81,816 |
| eval_fold1 | 150,936 |
| loaded_fold1 | 547,975 |
| stage_a_fold2 | 140,960 |
| s1_fold2 | 15,864 |
| s2_fold2 | 547,975 |
| s3_fold2 | 111,048 |
| eval_fold2 | 127,691 |
| loaded_fold2 | 675,666 |
| stability | 547,975 |
| stage_c_s1 | 20,220 |
| stage_c_s2 | 675,666 |
| stage_c_s3 | 141,540 |
| legacy_months_0_4 | 26,960 |
| eval_validation | 119,323 |
| loaded_stage_c | 794,989 |

## Projected peak memory per planned job (MB)

A straight line in training rows through the measurements, times 1.3. Stage B and Stage C use the worst-case configuration. The last column compares the largest projection with the budget at the start (6.41 GB).

| Type | Stage A | Stability | S1 | S2 | S3 | Stage C S1 | Stage C S2 | Stage C S3 | Fits B now |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| random_forest | 1,465 | 1,465 | 1,466 | 1,654 | 1,466 | 1,725 | 1,792 | 1,725 | yes |
| extra_trees | 1,466 | 1,466 | 1,469 | 1,887 | 1,469 | 1,728 | 2,074 | 1,728 | yes |
| gradient_boosting | 1,464 | 1,464 | 1,467 | 1,467 | 1,467 | 1,726 | 1,726 | 1,726 | yes |
| adaboost | 1,468 | 1,468 | 1,470 | 1,470 | 1,470 | 1,730 | 1,730 | 1,730 | yes |
| logistic_regression | 1,466 | 1,466 | 1,467 | 1,467 | 1,467 | 1,726 | 1,726 | 1,726 | yes |
| knn | 1,469 | 1,469 | 1,581 | 1,752 | 1,608 | 1,724 | 1,795 | 1,724 | yes |
| balanced_bagging | 1,683 | 2,815 | 1,466 | 1,804 | 1,478 | 1,724 | 1,899 | 1,724 | yes |
| catboost | 1,474 | 1,878 | 1,472 | 1,907 | 1,472 | 1,732 | 2,065 | 1,732 | yes |
| lightgbm | 1,466 | 1,466 | 1,468 | 2,281 | 1,468 | 1,727 | 2,541 | 1,727 | yes |
| xgboost | 1,468 | 1,468 | 1,469 | 1,970 | 1,469 | 1,728 | 2,139 | 1,728 | yes |

## Projected time per planned job

Stage B: worst-case seconds per trial (both folds) and the resulting search, under the approved rules (25 trials or 45 minutes, at least 10 trials; * = the time limit is extended to reach the minimum). These are upper bounds: early stopping and the sampled settings make most trials cheaper.

| Type | Stage A, both folds (min) | Stability (min) | S1 trial (min) / search (h) | S2 trial / search | S3 trial / search | Stage C, 3 strategies (min) |
|---|---:|---:|---:|---:|---:|---:|
| random_forest | 0.6 | 1.2 | 0.3 / 0.1 (25) | 4.8 / 0.8 (10) | 1.0 / 0.4 (25) | 4.3 |
| extra_trees | 0.7 | 1.5 | 0.4 / 0.2 (25) | 7.0 / 1.2* (10) | 1.4 / 0.6 (25) | 6.2 |
| gradient_boosting | 8.7 | 20.3 | 4.7 / 0.8 (10) | 90.0 / 15.0* (10) | 17.5 / 2.9* (10) | 80.0 |
| adaboost | 6.4 | 14.7 | 1.6 / 0.7 (25) | 23.7 / 3.9* (10) | 4.9 / 0.8 (10) | 21.2 |
| logistic_regression | 0.2 | 0.2 | 0.1 / 0.1 (25) | 1.0 / 0.4 (25) | 0.3 / 0.1 (25) | 0.9 |
| knn | 0.9 | 1.7 | 0.3 / 0.1 (25) | 3.3 / 0.8 (14) | 0.8 / 0.3 (25) | 2.6 |
| balanced_bagging | 0.3 | 0.4 | 0.3 / 0.1 (25) | 1.0 / 0.4 (25) | 0.4 / 0.2 (25) | 1.0 |
| catboost | 1.9 | 2.6 | 8.3 / 1.4* (10) | 25.5 / 4.2* (10) | 10.9 / 1.8* (10) | 27.2 |
| lightgbm | 0.2 | 0.2 | 1.6 / 0.7 (25) | 9.9 / 1.7* (10) | 2.9 / 0.8 (16) | 9.3 |
| xgboost | 0.2 | 0.3 | 4.6 / 0.8 (10) | 8.8 / 1.5* (10) | 5.2 / 0.9* (10) | 10.4 |

Legacy reference on months 0-4: about 0.5 min and 1,721 MB projected peak per fit.

## Compute budget

Which types reach Stage B is unknown until Stage A, so ranges run from the fastest to the slowest possible choice. Times are machine time with one job at a time.

| Stage | Low (h) | High (h) |
|---|---:|---:|
| Stage A (10 types, 2 folds) | 0.3 | 0.3 |
| Shortlist stability check (4 types, full fold 2) | 0.0 | 0.7 |
| Stage B (2 types x 3 strategies, worst-case trials) | 1.3 | 26.2 |
| Stage C (6 finalists on months 0-4) | 0.0 | 1.8 |
| Legacy reference and leakage diagnostic | 0.0 | 0.0 |
| **Total measured stages** | **1.7** | **29.0** |

Not included (small, not measured): data diagnostics, bootstrap intervals, calibration, policy fitting and explanations.

## Method and limitations

- Memory: projected job peak = the larger of two phases, each scaled linearly, x 1.3. The loading phase scales with the rows a job loads (months 0-3 for fold 1, 0-4 for fold 2, 0-5 for Stage C). The model phase is a straight line in training rows through the measurements, never below a value measured at a smaller size and, below the smallest measured size, the value measured there; with one measurement (legacy reference) the line runs through the memory held after loading.
- Time: load time plus straight lines for fitting and scoring; scoring is scaled by the evaluation month's rows. No safety factor; treat times as estimates.
- The budget check runs again before each real job, with that job's own projection.
- Projections far beyond the measured sizes (S2 and Stage C at 0.4-0.7 million rows) are extrapolations. Phase 2 jobs measure themselves, and the watchdog stops any job that exceeds its limit.
- Background load from other applications affects both time and available memory.
