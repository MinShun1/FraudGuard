# Notebook baseline on month 5

**Historical baseline with known selection leakage.** Never a candidate, and not an equal comparison with the champion. The figures are month-5 development estimates, not independent performance.

The original notebook's recipe, retrained on months 0-4 and scored once on month 5 (119,323 applications, 1,411 fraud).

| Metric | Value | 95% bootstrap interval |
|---|---:|---|
| Recall at 5% FPR | 0.5237 | [0.4975, 0.5507] |
| PR-AUC | 0.1812 | [0.1626, 0.2029] |
| ROC-AUC | 0.8890 | [0.8803, 0.8966] |

The notebook's two thresholds, applied unchanged (secondary: 0.073 was chosen on months 6-7):

| Threshold | Recall | False-positive rate | Precision | Applications flagged |
|---:|---:|---:|---:|---:|
| 0.5 | 0.7902 | 0.1863 | 0.0483 | 0.1935 |
| 0.073 | 0.9532 | 0.4725 | 0.0236 | 0.4781 |

## Known selection leakage

- The CatBoost parameters come from the notebook's search, whose training sample included month 5 (all 1,411 fraud cases), the month scored here.
- The 0.073 threshold was chosen in the notebook on a sample of months 6-7, the final test months.
- The notebook's design choices followed an exploration of all eight months.
- The recipe keeps the notebook's SMOTE step on encoded data, which creates rows no real application can have.
- Retraining on months 0-4 removes the overlap between fitting and evaluation rows. It does not remove the influence of months 5-7 on these choices, which most likely favours the baseline.
