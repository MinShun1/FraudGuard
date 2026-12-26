# Calibration and decision policy on month 5

**Development estimates on month 5, not independent performance.** Champion `xgboost/s2`, 119,323 applications, 1,411 fraud. Month 5 also selected the champion, and the policy figures use the same out-of-fold probabilities that fitted the capacity price, so they can be slightly optimistic (protocol A2.1).

All costs: simulated under stated assumptions; not observed costs, losses or savings.

## Calibration (Platt, five-fold out-of-fold)

| | Before | Out-of-fold |
|---|---:|---:|
| Mean predicted probability | 0.0565 | 0.0118 |
| Observed fraud rate | 0.0118 | 0.0118 |
| Brier score | 0.01786 | 0.01046 |
| Log loss | 0.07991 | 0.04688 |
| Calibration error (10 bins) | 0.04466 | 0.00079 |
| Calibration slope | 1.028 | 1.000 |

| Out-of-fold bin | Applications | Mean predicted | Observed fraud rate |
|---:|---:|---:|---:|
| 1 | 11,933 | 0.0003 | 0.0001 |
| 2 | 11,933 | 0.0006 | 0.0001 |
| 3 | 11,933 | 0.0010 | 0.0008 |
| 4 | 11,932 | 0.0015 | 0.0014 |
| 5 | 11,932 | 0.0023 | 0.0014 |
| 6 | 11,932 | 0.0033 | 0.0030 |
| 7 | 11,932 | 0.0050 | 0.0053 |
| 8 | 11,932 | 0.0081 | 0.0079 |
| 9 | 11,932 | 0.0157 | 0.0194 |
| 10 | 11,932 | 0.0804 | 0.0789 |

## Headline policy

Review from a fraud probability of 0.0483, decline from 0.5219 (capacity price IDR 167,135 per review).

| Outcome | Value | 95% bootstrap interval |
|---|---:|---|
| Applications reviewed | 5.00% | [4.88%, 5.12%] |
| Applications declined | 0.06% | [0.05%, 0.08%] |
| Fraud reviewed or declined | 52.30% | [49.68%, 54.86%] |
| Fraud caught (expected, reviews catch the share r) | 47.40% | [45.05%, 49.72%] |
| Legitimate applications reviewed or declined | 4.50% | [4.38%, 4.62%] |
| Legitimate applications declined | 0.02% | [0.02%, 0.03%] |
| Fraud among declined applications | 63.01% | [51.47%, 73.24%] |
| Simulated cost per 1,000 applications (IDR) | 33,826,672 | [32,448,941, 35,230,163] |

The intervals hold the calibrator and thresholds fixed; they do not cover refitting them.

| Simple baseline | Fraud caught | Simulated cost per 1,000 (IDR) |
|---|---:|---:|
| Approve everything | 0.00% | 59,125,232 |
| Review the highest scores up to the capacity | 46.69% | 34,019,426 |

## Sensitivity scenarios

Each changes one simulated assumption. Review effectiveness is assumed, not measured. Costs can be compared with approving everything within a row, not between rows.

| Scenario | Review from | Decline from | Reviewed | Declined | Fraud caught | Cost per 1,000 (IDR) | Approve everything |
|---|---:|---:|---:|---:|---:|---:|---:|
| `headline` | 0.0483 | 0.5219 | 5.00% | 0.06% | 47.40% | 33,826,672 | 59,125,232 |
| `r_0_5` | 0.0443 | 0.2541 | 5.00% | 0.50% | 34.12% | 44,725,661 | 59,125,232 |
| `r_0_7` | 0.0462 | 0.3353 | 5.00% | 0.28% | 39.96% | 39,651,199 | 59,125,232 |
| `r_0_8` | 0.0473 | 0.4055 | 5.00% | 0.17% | 43.29% | 36,902,357 | 59,125,232 |
| `r_1_0_notebook` | 0.0487 | 0.7564 | 5.00% | 0.01% | 51.95% | 30,918,599 | 59,125,232 |
| `missed_fraud_half` | 0.0487 | 0.7123 | 5.00% | 0.01% | 46.84% | 18,240,825 | 29,562,616 |
| `missed_fraud_double` | 0.0455 | 0.2954 | 5.00% | 0.35% | 48.94% | 65,052,840 | 118,250,463 |
| `declined_legitimate_half` | 0.0455 | 0.2954 | 5.00% | 0.35% | 48.94% | 33,776,388 | 59,125,232 |
| `declined_legitimate_double` | 0.0487 | 0.7123 | 5.00% | 0.01% | 46.84% | 33,981,714 | 59,125,232 |
| `review_cost_half` | 0.0483 | 0.5219 | 5.00% | 0.06% | 47.40% | 32,576,704 | 59,125,232 |
| `review_cost_double` | 0.0483 | 0.5219 | 5.00% | 0.06% | 47.40% | 36,326,609 | 59,125,232 |
| `capacity_1pct` | 0.1333 | 0.2666 | 1.00% | 0.45% | 28.20% | 45,818,074 | 59,125,232 |
| `capacity_2pct` | 0.0965 | 0.3771 | 2.00% | 0.21% | 34.60% | 40,807,724 | 59,125,232 |
| `capacity_10pct` | 0.0235 | 0.5962 | 10.00% | 0.04% | 60.26% | 28,612,254 | 59,125,232 |

## Reviewing the highest scores

| Share reviewed | Recall | Precision |
|---:|---:|---:|
| 1% | 24.95% | 29.51% |
| 2% | 36.07% | 21.33% |
| 5% | 51.88% | 12.27% |
| 10% | 66.69% | 7.89% |

## What the model uses

TreeSHAP built into XGBoost, on the calibrated log-odds scale. Contributions describe how the model used a feature, not causes of fraud.

| Feature | Share of total contribution | Higher values push towards |
|---|---:|---|
| `device_os` | 9.8% | - |
| `housing_status` | 8.0% | - |
| `phone_home_valid` | 7.9% | legitimate |
| `has_other_cards` | 6.4% | legitimate |
| `keep_alive_session` | 5.9% | legitimate |
| `name_email_similarity` | 5.6% | legitimate |
| `prev_address_months_count` | 5.2% | fraud |
| `current_address_months_count` | 5.1% | fraud |
| `email_is_free` | 5.0% | fraud |
| `income` | 4.6% | fraud |
| `employment_status` | 3.9% | - |
| `customer_age` | 3.3% | fraud |
| `velocity_4w` | 3.3% | legitimate |
| `credit_risk_score` | 3.0% | fraud |
| `bank_branch_count_8w` | 2.9% | legitimate |

## Fairness by age group

| Age | Applications | Fraud | FPR at the 5% FPR threshold | Recall |
|---|---:|---:|---:|---:|
| <50 | 98,598 | 941 | 3.68% | 45.06% |
| >=50 | 20,725 | 470 | 11.35% | 71.28% |

FPR ratio (lower / higher; 1 means equal): 0.325, 95% interval [0.308, 0.342].

| Age | Legitimate reviewed | Legitimate declined | Fraud reviewed or declined |
|---|---:|---:|---:|
| <50 | 3.27% | 0.01% | 43.57% |
| >=50 | 10.28% | 0.08% | 69.79% |

The policy has no group-specific thresholds. Ratio: lower group rate / higher.
