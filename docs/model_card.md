# Model card: FraudGuard

| | |
|---|---|
| **Model** | XGBoost classifier (595 trees, depth 3) with Platt calibration |
| **Output** | Probability that a bank account application is fraudulent, and an action: approve, review or decline |
| **Trained on** | BAF Base, months 0-4: 675,666 applications, 6,740 of them fraud |
| **Selected and calibrated on** | Month 5: 119,323 applications, 1,411 fraud |
| **Evaluated on** | Months 6-7: 205,011 applications, 2,878 fraud; opened once, after everything was frozen |
| **Frozen** | 2026-12-24, 28 files hashed in the [manifest](../reports/decision/frozen_manifest.json) |

## Intended use

Demonstrating fraud-modelling methods on a public benchmark. **Not for real credit or fraud
decisions.** The dataset's authors advise against such use, and the data is synthetic. The trained
model is not distributed ([why](data_licence.md)).

## Performance on months 6-7

Brackets show 95% bootstrap intervals.

| Metric | Result |
|---|---|
| Recall at a 5% false-positive rate (primary) | 0.5455 [0.5261, 0.5653] |
| PR-AUC | 0.1977 [0.1839, 0.2115] |
| ROC-AUC | 0.8949 [0.8889, 0.9007] |
| Calibration error (10 bins) | 0.0008 |
| Mean predicted probability / observed fraud rate | 1.38% / 1.40% |

The original notebook's recipe, retrained on months 0-4, reached a recall of 0.5271. It is a
historical baseline with known selection leakage, not an equal comparison.

## Fairness by age

| Age | Applications | Legitimate applicants flagged | Fraud found |
|---|---:|---:|---:|
| Under 50 | 171,232 | 3.65% | 46.80% |
| 50 or over | 33,779 | 11.98% | 69.36% |

At the threshold that gives a 5% false-positive rate overall, legitimate applicants aged 50 or over
were flagged **3.3 times as often** as younger ones (ratio of the two rates 0.3045
[0.2930, 0.3163]; 1 would be equal). Fraud is also more common in this group in the data: 2.93%
against 1.10%.

- **Customer age is one of the model's features.** A model without it was not tested.
- **The gap was known before the final evaluation.** On month 5 the ratio was 0.3247.
- **It is reported, not corrected.** The policy has no group-specific thresholds. Whether a gap like
  this is acceptable is a legal and ethical question that this project does not answer.
- Only age was examined. Other groups, and combinations of groups, were not.

## Decision policy

Thresholds were set on month 5: review from a probability of 4.83%, decline from 52.19%. All costs
are simulated under stated assumptions; they are not observed costs, losses or savings.

| Outcome on months 6-7 | Policy | Review the top 5% of scores | Approve everything |
|---|---:|---:|---:|
| Applications reviewed | 5.90% | 5.00% | 0% |
| Fraud caught (assuming reviews catch 90%) | 50.70% | 46.94% | 0% |
| Simulated cost per 1,000 applications | Rp38.1 million | Rp39.7 million | Rp70.2 million |

The policy went over its 5% review capacity, and so did all 13 alternative scenarios. Part of its
advantage over the simple rule comes from reviewing more applications.

## Limits

- **Two months of one synthetic benchmark.** The intervals cover sampling noise only, not other
  banks, periods or countries.
- **The world moved.** The fraud rate rose from 1.18% in month 5 to 1.40%, and the velocity features
  shifted strongly. The scores stayed stable (PSI 0.005), but nothing guarantees that this lasts.
- **The test months were not completely unknown.** The original notebook had already used months
  5-7, and an integrity check read the whole file. Neither was used to train, tune or select this
  model, but the [test lock](methodology/evaluation_protocol.md) is a procedure, not a security
  barrier.
- **Fraud labels** come from the benchmark. Fraud that was never detected would be labelled
  legitimate.
- **Explanations** show how the model used a feature, not what causes fraud.

## More

[Final evaluation](../reports/final/final_evaluation.md) ·
[Month-5 calibration and policy](../reports/decision/decision.md) ·
[Model selection](../reports/models/selection.md) ·
[Evaluation protocol](methodology/evaluation_protocol.md) ·
[Decision log](decision_log.md)
