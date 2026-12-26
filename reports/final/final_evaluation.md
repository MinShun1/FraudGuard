# Final evaluation on months 6-7

Run once on the package frozen on 2026-12-24: 205,011 applications, 2,878 fraud (1.40%). These are the only independent performance estimates of the project. Nothing was tuned or changed because of them. Brackets show 95% bootstrap intervals.

## Detection

| Metric | Champion | Notebook baseline* | Champion minus baseline |
|---|---|---|---|
| Recall at 5% FPR | 0.5455 [0.5261, 0.5653] | 0.5271 [0.5087, 0.5445] | +0.0184 [+0.0069, +0.0313] |
| PR-AUC | 0.1977 [0.1839, 0.2115] | 0.1804 [0.1679, 0.1940] | +0.0173 [+0.0112, +0.0239] |
| ROC-AUC | 0.8949 [0.8889, 0.9007] | 0.8846 [0.8782, 0.8907] | +0.0103 [+0.0079, +0.0127] |

\* Historical baseline with known selection leakage: its CatBoost parameters were chosen with month 5 and its 0.073 threshold with months 6-7, so this is not an equal comparison.

The champion found 1,570 of 2,878 fraud cases at a 5% false-positive rate. On month 5 its recall was 0.5379 (a development estimate).

| Threshold fixed on month 5 | Recall | False-positive rate |
|---|---|---|
| Champion | 58.44% [56.53%, 60.35%] | 5.88% [5.78%, 5.98%] |
| Notebook baseline* | 53.96% [52.19%, 55.70%] | 5.45% [5.35%, 5.55%] |

| Notebook's own threshold (baseline, secondary) | Recall | False-positive rate | Precision | Applications flagged |
|---:|---:|---:|---:|---:|
| 0.5 | 79.46% | 18.81% | 5.67% | 19.66% |
| 0.073 | 94.20% | 45.21% | 2.88% | 45.90% |

| Champion by month | Applications | Fraud | Recall at 5% FPR | PR-AUC | ROC-AUC |
|---:|---:|---:|---:|---:|---:|
| 6 | 108,168 | 1,450 | 0.5221 | 0.1813 | 0.8936 |
| 7 | 96,843 | 1,428 | 0.5777 | 0.2192 | 0.8972 |

## Calibration

Mean predicted probability 0.0138, observed fraud rate 0.0140. Calibration error 0.0008 (month 5: 0.0008), slope 0.949, intercept -0.129, Brier score 0.01238, log loss 0.05401.

| Bin | Applications | Mean predicted | Observed fraud rate |
|---:|---:|---:|---:|
| 1 | 20,502 | 0.0003 | 0.0003 |
| 2 | 20,501 | 0.0006 | 0.0006 |
| 3 | 20,501 | 0.0010 | 0.0011 |
| 4 | 20,501 | 0.0015 | 0.0014 |
| 5 | 20,501 | 0.0023 | 0.0027 |
| 6 | 20,501 | 0.0035 | 0.0027 |
| 7 | 20,501 | 0.0054 | 0.0063 |
| 8 | 20,501 | 0.0090 | 0.0094 |
| 9 | 20,501 | 0.0182 | 0.0216 |
| 10 | 20,501 | 0.0959 | 0.0943 |

## Decision policy

All costs: simulated under stated assumptions; not observed costs, losses or savings. Thresholds were frozen on month 5.

| Headline policy | Months 6-7 | Month 5 (development estimate) |
|---|---|---:|
| Applications reviewed | 5.90% [5.80%, 6.00%] | 5.00% |
| Applications declined | 0.11% [0.10%, 0.13%] | 0.06% |
| Fraud reviewed or declined | 55.84% [54.00%, 57.75%] | 52.30% |
| Fraud caught (expected, reviews catch the share r) | 50.70% [49.04%, 52.39%] | 47.40% |
| Legitimate applications reviewed or declined | 5.30% [5.21%, 5.40%] | 4.50% |
| Legitimate applications declined | 0.05% [0.04%, 0.06%] | 0.02% |
| Fraud among declined applications | 54.47% [47.68%, 60.25%] | 63.01% |
| Simulated cost per 1,000 applications (IDR) | 38,076,737 [36,945,755, 39,250,845] | 33,826,672 |

Review capacity is 5%; the frozen policy sent 5.90% to review, **above** the capacity.

| Simple baseline | Fraud caught | Simulated cost per 1,000 (IDR) |
|---|---:|---:|
| Approve everything | 0.00% | 70,191,356 |
| Review the highest scores up to the capacity | 46.94% | 39,744,209 |

| Scenario | Reviewed | Capacity | Declined | Fraud caught | Cost per 1,000 (IDR) | Approve everything |
|---|---:|---:|---:|---:|---:|---:|
| `capacity_10pct` | 11.56% | 10% | 0.07% | 64.01% | 31,326,124 | 70,191,356 |
| `capacity_1pct` | 1.25% | 1% | 0.64% | 29.49% | 54,295,379 | 70,191,356 |
| `capacity_2pct` | 2.53% | 2% | 0.30% | 37.16% | 47,138,202 | 70,191,356 |
| `declined_legitimate_double` | 5.94% | 5% | 0.03% | 50.22% | 38,083,078 | 70,191,356 |
| `declined_legitimate_half` | 5.85% | 5% | 0.53% | 53.19% | 37,452,381 | 70,191,356 |
| `headline` | 5.90% | 5% | 0.11% | 50.70% | 38,076,737 | 70,191,356 |
| `missed_fraud_double` | 5.85% | 5% | 0.53% | 53.19% | 71,982,235 | 140,382,711 |
| `missed_fraud_half` | 5.94% | 5% | 0.03% | 50.22% | 20,525,484 | 35,095,678 |
| `r_0_5` | 5.82% | 5% | 0.71% | 37.58% | 51,412,119 | 70,191,356 |
| `r_0_7` | 5.87% | 5% | 0.40% | 43.36% | 45,151,967 | 70,191,356 |
| `r_0_8` | 5.89% | 5% | 0.25% | 46.74% | 41,724,103 | 70,191,356 |
| `r_1_0_notebook` | 5.95% | 5% | 0.02% | 55.66% | 34,126,949 | 70,191,356 |
| `review_cost_double` | 5.90% | 5% | 0.11% | 50.70% | 41,026,091 | 70,191,356 |
| `review_cost_half` | 5.90% | 5% | 0.11% | 50.70% | 36,602,060 | 70,191,356 |

Costs can be compared with approving everything within a row, not between rows.

## Fairness by age group

| Age | Applications | Fraud | FPR at the 5% FPR threshold | Recall | Legitimate reviewed | Legitimate declined |
|---|---:|---:|---:|---:|---:|---:|
| <50 | 171,232 | 1,889 | 3.65% | 46.80% | 3.86% | 0.03% |
| >=50 | 33,779 | 989 | 11.98% | 69.36% | 12.42% | 0.17% |

FPR ratio (lower / higher; 1 means equal): 0.3045 [0.2930, 0.3163]; month 5: 0.3247. The policy has no group-specific thresholds.

## Drift

Score PSI against month 5: 0.0047 (stable). Feature PSI against the training months:

| Feature | PSI | Reading |
|---|---:|---|
| `velocity_4w` | 3.7388 | large |
| `velocity_24h` | 1.8918 | large |
| `velocity_6h` | 1.0886 | large |
| `zip_count_4w` | 0.4909 | large |
| `date_of_birth_distinct_emails_4w` | 0.3989 | large |
| `credit_risk_score` | 0.2612 | large |
| `income` | 0.0818 | stable |
| `proposed_credit_limit` | 0.0705 | stable |
| `session_length_in_minutes` | 0.0626 | stable |
| `name_email_similarity` | 0.0438 | stable |
