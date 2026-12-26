# Shortlist stability check

Rule: full-data recall at 5% FPR compared as exact counts; on an exact tie, PR-AUC; on an exact tie in both, the Stage A ranking; the top two are compared as a set.

| Type | Full fold-2 recall at 5% FPR | Detected / fraud | PR-AUC |
|---|---:|---:|---:|
| `gradient_boosting` | 0.5702 | 828 / 1,452 | 0.1758 |
| `xgboost` | 0.5620 | 816 / 1,452 | 0.1710 |
| `lightgbm` | 0.5579 | 810 / 1,452 | 0.1719 |
| `catboost` | 0.5489 | 797 / 1,452 | 0.1785 |

Stage A shortlist: gradient_boosting, catboost. Full-data top two: gradient_boosting, xgboost. Action: stop and ask the owner.

Stage B estimate for the Stage A shortlist: 26.16 h (gradient_boosting 18.71 h, catboost 7.45 h); limit 8.5 h; **exceeds the limit: stop and ask**. Basis: timing pilot worst-case upper bounds (reports/models/timing_pilot.json).
