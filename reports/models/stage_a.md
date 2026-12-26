# Stage A: benchmark of the notebook's ten model types

Rule: mean recall at 5% FPR over the development folds, compared as exact fractions of the detected and total fraud counts; on an exact tie, mean PR-AUC; on an exact tie in both, the configured type order (fraudguard.evaluation.ties).

Shortlist: gradient_boosting, catboost; stability check: gradient_boosting, catboost, lightgbm, xgboost.

| Rank | Type | Recall fold 1 | Recall fold 2 | Mean recall at 5% FPR (exact) | Mean PR-AUC |
|---:|---|---:|---:|---:|---:|
| 1 | `gradient_boosting` | 0.5783 | 0.5730 | 0.5757 (64639/112288) | 0.1680 |
| 2 | `catboost` | 0.5603 | 0.5551 | 0.5577 (46969/84216) | 0.1651 |
| 3 | `lightgbm` | 0.5489 | 0.5585 | 0.5537 (23315/42108) | 0.1574 |
| 4 | `xgboost` | 0.5259 | 0.5468 | 0.5363 (45169/84216) | 0.1503 |
| 5 | `logistic_regression` | 0.5388 | 0.5275 | 0.5332 (89803/168432) | 0.1410 |
| 6 | `adaboost` | 0.5302 | 0.5207 | 0.5254 (29499/56144) | 0.1386 |
| 7 | `random_forest` | 0.5093 | 0.4910 | 0.5002 (168497/336864) | 0.1310 |
| 8 | `extra_trees` | 0.4871 | 0.4621 | 0.4746 (7267/15312) | 0.1225 |
| 9 | `balanced_bagging` | 0.4555 | 0.4318 | 0.4436 (6793/15312) | 0.1143 |
| 10 | `knn` | 0.3261 | 0.3017 | 0.3139 (52871/168432) | 0.0530 |

Exact ties in mean recall: none.

Stage A is a screen: each type trains on its fold's sample (all fraud and 25% of the legitimate applications) with the notebook's settings, which can lower a type's performance and change the ranking; evaluation months are scored in full.
