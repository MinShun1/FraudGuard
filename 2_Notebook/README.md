# 2_Notebook: original research (legacy)

These files are the original study, preserved exactly as published (commit `74e6c91`, tag
`legacy-baseline` of the original repository). Their SHA-256 hashes are pinned in `configs/legacy.yaml`; the test suite and
CI fail if either file changes.

| File | What it is |
|---|---|
| `credit-fraud-analytics.ipynb` | The notebook, with the outputs of its single run on Kaggle (2025-11-01) |
| `credit-fraud-analytics.pdf` | A browser print of the same notebook opened in Colab (2025-11-04) |

## Known issues

The Phase 0 audit (`docs/audit/phase0_repository_audit.md`) found that the notebook's test period
overlaps its training and validation data, and that thresholds were chosen on the test set. The
metrics it reports, and the ROC-AUC 0.97 / recall 0.96 quoted in the original project's README,
are therefore **not valid estimates of performance on unseen data**. They remain here as the
historical record.

## Reproduction

`scripts/legacy/` re-runs a copy of the notebook in a pinned legacy environment (`envs/legacy/`)
and compares every printed number with the original. Only the data path is changed, and only in
the copy. The comparison is written to `reports/legacy/reproduction_report.md`.

**Result (2026-12-21):** the notebook reproduces. All 22 headline numbers match exactly, including:

- the tuned CatBoost parameters;
- the 0.073 threshold;
- the "test" ROC-AUC of 0.9146 and the recall of 0.9676;
- the Pyomo thresholds.

Eight of the ten benchmark models are identical. LogisticRegression (three applications classified
differently) and GradientBoosting (ROC-AUC 0.888598 vs 0.88859) differ within the stated
tolerance. The only cell beyond the exact-match rule shows skewness values that differ at
floating-point precision (relative difference 2.5e-14).

Reproducing the numbers confirms they come from this code and data. It does not make them valid:
the issues listed above still apply.
