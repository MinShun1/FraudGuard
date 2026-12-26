# Phase 0: repository audit

**Date:** 2026-12-21. **Scope:** the repository as published at commit `74e6c91` (tagged
`legacy-baseline`), read-only. **Method:** every notebook cell and stored output was read; the
PDF export was compared with the notebook; the dataset's official datasheet and paper were
consulted. No code was re-run during the audit (the dataset was not available yet).

Each finding is marked **[V]** verified from the repository or official documentation, or
**[O]** an observation that follows from verified facts.

## 1. Summary

The original project is a single, well-documented Kaggle notebook: a 10-model benchmark,
undersampling plus SMOTE, CatBoost tuning, cost-based thresholds, a two-layer review/auto-block
idea, and a Pyomo step. The ideas are worth keeping. The evaluation behind the headline numbers
is not valid: **every fraud case in the test set was also used for training or validation,**
and the final thresholds were chosen on the test set. The published claims (ROC-AUC 0.97,
fraud recall 0.96) are therefore not generalisation estimates. All metrics are being
re-evaluated under the protocol in `docs/methodology/evaluation_protocol.md`.

**Update, 2026-12-24:** the re-evaluation is complete. Corrected results:
[final evaluation](../../reports/final/final_evaluation.md). The rest of this audit is unchanged.

## 2. Repository inventory [V]

| File | Size | Notes |
|---|---|---|
| `README.md` | 1.2 KB | Names files that do not exist (`dataset_link.txt`, `FraudDetection.ipynb`, `FraudDetection.pdf`) |
| `1_Data/Link to Kaggle Dataset.txt` | 80 B | Kaggle URL only; no data in the repository |
| `2_Notebook/credit-fraud-analytics.ipynb` | 106 KB | 38 cells; run once on Kaggle (2025-11-01, Python 3.11.13, CPU), execution counts 1-27 in order |
| `2_Notebook/credit-fraud-analytics.pdf` | 713 KB | Browser print of the same notebook opened in Colab (2025-11-04); the printed outputs that were checked match the notebook |

History: 7 commits (2025-10-30 to 2025-11-04), all made in the GitHub web interface. There
were no code modules, environment file, tests, saved models or licence.

## 3. What the notebook does [V]

| Step | Behaviour | Size |
|---|---|---|
| Load | `Base.csv` | 1,000,000 rows x 32 columns; 11,029 fraud (1.10%) |
| "Test" set | every row from months 5-7 | 324,334 rows; 4,289 fraud |
| Undersampling | legitimate rows from *all* months reduced to twice the fraud count | 33,087 rows |
| Train / validation | months 0-5 / 6-7 of the undersampled set | 25,647 rows (31.8% fraud) / 7,440 rows (38.7% fraud) |
| Encoding and scaling | target encoding (4 columns), one-hot (`source`), RobustScaler; fitted on train | 31 features |
| SMOTE | training set to 1:1 | 34,992 rows |
| Benchmark | 10 models at threshold 0.5, ranked by cost (missed fraud Rp5,000,000; false alarm Rp50,000; labelled assumptions) | CatBoost cheapest |
| Tuning | randomised search, 15 candidates x 3 folds on the SMOTE data, scored by precision | best CV precision 0.8113 |
| Threshold | lowest threshold with validation precision >= 0.55 | 0.073 |
| Two layers | 0.1-step grid; separate "auto-block" and "review" costs | validation best (0.1, 0.2); test best (0.5, 0.6) |
| Pyomo | linear regression of the *test* grid's costs, then a linear program | (0.60, 0.65) |

## 4. Findings

### Critical

1. **The test set overlaps training and validation [V].** The test set is months 5-7. Training
   includes month 5 and validation is months 6-7, taken from the same rows. From the printed
   counts, 1,411 test fraud cases were training rows (and SMOTE seeds) and the other 2,878 were
   validation rows used for model and threshold selection: all 4,289. [O] The test ROC-AUC
   (0.9146) exceeding the validation ROC-AUC (0.8809) is consistent with this.
2. **The test set made decisions [V].** Cells 32, 34 and 35 search thresholds on the test set,
   fit the Pyomo surrogate on test-set costs and report the "optimal" result on the same set.
3. **The headline claims are not backed by the outputs [V].** No cell prints a ROC-AUC of 0.97;
   the printed test ROC-AUC is 0.9146. The value 0.9746 appears only in the conclusion's bullet
   points (in the notebook and the PDF), next to a sentence stating 0.9146. The test recall of
   0.9676 comes from threshold 0.073 at precision 0.0252, a threshold that flags 50.8% of all
   applications.

### High

4. **Validation was not at real prevalence [V].** It was 38.7% fraud, against about 1.0-1.3% in
   real months. Choices made there did not transfer: threshold 0.073 gave precision 0.55 on
   validation and 0.025 on test, and its test cost (Rp8.72B) was worse than at threshold 0.5
   (Rp5.95B).
5. **Stacked rebalancing distorts scores [V/O].** Undersampling, SMOTE and 10-15x class weights
   together mean threshold 0.5 flags 21.4% of test applications. The scores cannot be read as
   probabilities without calibration.
6. **Tuning leaked and optimised a different goal [O].** SMOTE before cross-validation places
   synthetic neighbours of a fold's rows in other folds. The goal changed at each stage: cost for
   model choice, precision for tuning, a precision floor for the threshold.
7. **"CatBoost is best" was not established [V/O].** Models were compared at threshold 0.5 with
   different class weighting, so the cost ranking mostly reflected operating points. The four
   best ROC-AUC values lie within 0.0045 of each other on 7,440 rows (CatBoost third), with no
   confidence intervals.
8. **The two layers were evaluated separately [V].** The review cost depended only on the
   review threshold and the auto-block cost only on the auto-block threshold; neither included a
   per-review cost or a capacity. The conclusion that two layers beat any single threshold is
   contradicted by the notebook's own validation output (single threshold 0.073: Rp807.05M;
   best review layer: Rp953.2M).
9. **The Pyomo step could not refine anything [V].** A linear fit of a step-shaped cost always
   puts the linear program's optimum on a corner of the search box. Its answer cost Rp17.85M more
   than the grid point it was meant to refine. Three of four grid optima sat on the grid's edge.

### Medium

10. **Missing values are coded [V].** The datasheet uses -1 (five columns) and negative values
    (`intended_balcon_amount`) for missing data; the notebook treated them as numbers and stated
    "No missing values".
11. **SMOTE on encoded and binary columns [O]** creates values that cannot occur, such as
    `email_is_free = 0.37`.
12. **CatBoost's native categorical handling was bypassed [V/O]** by manual encoding and
    scaling, which also makes explanations refer to scaled codes.
13. **`device_fraud_count` is constant (0) [V].**
14. **No fairness evaluation [V],** although the dataset was designed for it.
15. **Not reproducible as published [V/O].** No environment file; the version pins in the first
    cell are commented out; the `base_estimator` argument used for `BalancedBaggingClassifier`
    was due for removal in imbalanced-learn 0.12.

### Low

16. **Terminology [V].** Rows are account-opening applications, but the text says
    "transactions" and the repository name suggests card fraud.
17. **Docstrings disagree with outputs [V],** for example "~86%" where the output prints 70.25%.

## 5. Dataset facts [V]

- Synthetic bank account opening applications generated with a CTGAN from anonymised real data;
  1,000,000 rows per file; months 0-7; the authors train on the first six months and test on the
  last two.
- Fraud prevalence varies by month (about 0.85% to 1.5%, higher later).
- Licence: CC BY-NC-ND 4.0 per the datasheet; CC BY-NC-SA 4.0 per the Kaggle listing. The
  project follows the stricter terms (`docs/data_licence.md`).
- The authors advise against using models trained on this data for real-world fraud decisions.

## 6. What was preserved

The notebook and PDF are unchanged (SHA-256 pinned in `configs/legacy.yaml` and checked by tests
and CI). The original research will be reproduced in a pinned legacy environment and compared
number by number (`reports/legacy/`). The decisions taken in response to this audit are in
`docs/decision_log.md`.
