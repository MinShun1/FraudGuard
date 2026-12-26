# Phase 2 plan: model engineering and corrected evaluation

**Status:** approved by the project owner on 2026-12-21 as the final version (revision 5).
Implementation is approved milestone by milestone; approval of one milestone is not approval of
the next. M1 was approved on 2026-12-21.

**Standing constraints for all of Phase 2:**

- Months 6-7 are not opened or used before the planned independent evaluation (M7), which
  itself needs the owner's explicit approval.
- No change to the dataset, the month splits, the primary metric or the experimental
  methodology without the owner's approval (a dated protocol amendment).
- Memory: if a job does not fit the memory budget, stop and ask. Never reduce a sample or skip
  an experiment automatically.
- No change to the original notebook or dataset; no push to GitHub without approval.

This document consolidates the plan as approved: revision 2 (the full plan) with the changes of
revisions 3 to 5. The protocol changes are recorded as amendment A1 in
`docs/methodology/evaluation_protocol.md`, and the pre-registered values in
`configs/training.yaml` and `configs/policy.yaml`. Items marked **[M1]** are details the plan
left to M1, resolved there and listed in `docs/decision_log.md` for review.

## Revision history

| Revision | Main changes |
|---|---|
| 1 | First plan: three-stage selection, three training strategies, calibration on month 5, decision policy, explanations, tracking, milestones M1-M7 |
| 2 | Rung 1b removed and replaced by a controlled leakage diagnostic; exact definition of recall at 5% FPR; review effectiveness `r` as a configurable assumption (headline 0.9) with frozen sensitivity scenarios; per-feature missing-value mapping; range counts reconciled; Stage A sampling documented with a stability check; SHAP scale clarified |
| 3 | Notebook month usage reconciled with the Phase 0 audit (6.1); leakage diagnostic comparisons corrected; SMOTE removed from S1; no pruning on one fold; S3 correction specified; RAM measurement and safety |
| 4 | D1 in-sample group defined as the rows actually fitted, two-sample bootstrap; S3 assumptions and limitations; no automatic change to any experiment when memory is short; S1b (SMOTENC) dropped |
| 5 | Calibrator trained on month 5 only; the capacity price fitted on out-of-fold probabilities, with nested cross-fitting estimates; S3 claim limited to rank-based metrics; early stopping on ROC-AUC |

## 1. Model engineering architecture

```
validated Parquet, months 0-5 only (development loader)
 -> feature pipeline, fitted inside each fold
 -> Stage A: 10 model types trained on sampled fit data (folds 0-2 -> 3, 0-3 -> 4)
 -> shortlist stability check (top 4 refit on full fold-2 data)
 -> Stage B: top 2 types x 3 training strategies, same folds
 -> Stage C: 6 finalists refit on months 0-4, scored once on month 5, bootstrap tie rule
 -> calibration (cross-fitted) -> policy fitting on out-of-fold probabilities -> explanations
 -> freeze (manifest of hashes, incl. scenario thresholds) -> [owner approval] -> months 6-7, once
```

| Fold | Fit months | Fit rows (fraud) | Evaluation month | Evaluation rows (fraud) |
|---|---|---:|---|---:|
| 1 | 0-2 | 397,039 (3,896) | 3 | 150,936 (1,392) |
| 2 | 0-3 | 547,975 (5,288) | 4 | 127,691 (1,452) |

### 1.1 Stage A (keeps the original study)

- **Setup:** the notebook's 10 model types with their original hyperparameters and class
  weights, and preprocessing suited to each type (section 3).
- **Score:** recall at 5% FPR, averaged over both folds.
- **Training sample:** deterministic, with a fixed seed: all fraud cases plus 25% of legitimate
  applications from each fold's fit months, about 102K and 141K rows. **Evaluation months are
  used in full and never sampled.**
- **Sampling manifest:** each sample's row identifiers are saved locally (`artifacts/samples/`,
  tracked by DVC). A committed JSON records the seed, the counts per month and per class, and
  each index file's SHA-256.
- **Known effect (documented in the report):** training on a sample can lower a model's
  performance and change the ranking; boosting and KNN usually gain more from extra legitimate
  rows than linear models. Stage A is a screen; Stage C refits on full data.
- **Stability check:** the top four types are refit on fold 2's full fit data. If the top two
  change, the owner is asked before Stage B.
- **Stage B time checkpoint (owner decision after M1):** after the stability check, the
  shortlist and its Stage B time estimate from the timing pilot are reported; if the estimate
  exceeds 8.5 hours, work stops until the owner approves Stage B.

### 1.2 Stage B (training strategies)

Each of the two shortlisted types is trained with all three strategies, under the same tuning
budget.

| Strategy | Training data | Missing codes | Categories | Class imbalance |
|---|---|---|---|---|
| S1 Original recipe, corrected | Legitimate undersampled to 2x fraud; **no SMOTE** | Raw codes, as in the notebook | Target + one-hot encoding, RobustScaler | Class weights tuned over the original grid ([1,10], [1,15], [1,20]) |
| S2 Full data | All fit-month rows | Per-feature mapping (3.1) | Built-in handling (CatBoost/LightGBM/XGBoost), otherwise one-hot | Weighting tuned: none, balanced or square-root balanced |
| S3 Undersampled with correction | All fraud + legitimate at a tuned ratio (1:5, 1:10 or 1:20) | Per-feature mapping | As S2 | Undersampling only, **no class weights**; prior correction (1.2b) |

#### 1.2a SMOTE

The notebook runs ordinary SMOTE after target encoding, one-hot encoding and scaling. Each
synthetic row interpolates between neighbours in that encoded space, producing fractional
one-hot values, target-encoding values that match no category, fractional yes/no values,
non-integer counts, and values between a -1 missing code and a real value.

- **S1 corrected candidate:** undersampling to 2x fraud, target and one-hot encoding,
  RobustScaler, class weights. **No SMOTE, and no SMOTENC variant in Phase 2.**
- **Ordinary SMOTE** remains only in the legacy reference (rung 2) and the leakage diagnostic,
  labelled "contains the original's invalid SMOTE step"; it is never a candidate, never
  selected and never frozen.
- **Tests:** the S1 pipeline adds no rows; a demonstration test shows that ordinary SMOTE on
  encoded data produces rows that fail the hard schema checks.

#### 1.2b S3 prior correction

**What it is:** an analytical adjustment for undersampling, logit(p) = logit(p_s) + ln(beta),
where beta is the share of legitimate rows kept. All fraud rows are kept and S3 uses no class
weights; configuration validation rejects class weights for S3, so two corrections cannot stack.
General form (tests only): logit(p) = logit(p_s) + ln(beta/alpha) - ln(w) for fraud kept at rate
alpha and fraud weight w. Applied exactly once, inside the S3 model wrapper.

**Assumptions (documented alongside the model):**
1. Legitimate rows are sampled at random within their class, independently of the features;
   all fraud rows are kept.
2. beta is known exactly, computed from the counts.
3. The model's probabilities p_s are calibrated on the sampled training data.
4. No other reweighting is applied.
5. The relationship between features and label is the same in the sample as in the population.

**Limitations:** it only shifts the log-odds intercept and cannot fix slope or shape errors,
which are common for tree models, so **corrected probabilities are not guaranteed to be
calibrated**; it corrects for the sampling rate, not for prevalence changing over time (about
1.00% in months 0-4 vs 1.18% in month 5).

**Effect on metrics and selection:**
- The correction adds the same constant to every application's log-odds, so **rank-based
  metrics are identical** with or without it: ROC-AUC, PR-AUC and recall at a fixed FPR.
- **Model selection is unaffected only because every selection step uses rank-based
  metrics:** the Optuna objective (recall at 5% FPR), early stopping of boosting models
  (ROC-AUC on the fold's evaluation month), the Stage C ranking (recall at 5% FPR) and the tie
  break (PR-AUC).
- **Probability-based metrics do change:** Brier score, log loss, calibration error and
  predicted vs actual fraud rate. They are diagnostics only and never drive selection.
  Uncalibrated probability metrics are compared across S1-S3 descriptively only (class
  weighting in S1 and S2 also distorts probabilities); like-for-like comparisons happen only
  after Platt calibration.

**Prior correction vs calibration:** prior correction is a fixed formula inside the S3 model; its
output is labelled "prior-corrected, uncalibrated". Calibration is Platt scaling fitted on month
5 (2.3); its output is the only probability the decision policy may use.

**Validation on natural-rate data:** for every S3 run, the prior-corrected probabilities are
checked on each development fold's evaluation month (average predicted vs actual fraud rate,
calibration slope and intercept, Brier score, reliability table). **Policy gate:** the policy
accepts only probabilities from a frozen Platt calibrator whose diagnostics exist.

**Tests:** recovery of a known intercept from a logistic model sampled with beta = 0.1; the
wrapper equals sigma(margin + ln beta) exactly and a doubly corrected output fails; identical
rankings; S3 with class weights is rejected; the policy gate rejects uncalibrated
probabilities; every S3 run produces its natural-rate diagnostics.

### 1.3 Tuning

- Optuna (TPE sampler, fixed seed), maximising mean recall at 5% FPR over the two folds; each
  fold's value is also logged.
- **No pruning.** Every trial is trained and scored on both folds before it counts.
- **Budget per search:** no new trial starts after 25 completed trials or 45 minutes. A running
  trial always finishes both folds; an interrupted trial is discarded, never scored on one
  fold. **At least 10 completed trials per search:** if fewer would fit in 45 minutes, the time
  limit is extended to reach 10, and the change is reported.
- One trial at a time (Optuna `n_jobs = 1`).
- **Early stopping** of boosting iterations on **ROC-AUC** of the fold's evaluation month,
  applied the same way to every candidate. Month 5 is never used for early stopping. The final
  refit on months 0-4 uses the mean best iteration count of the two folds.
  **[M1]** Early stopping applies to CatBoost, LightGBM and XGBoost; scikit-learn's
  GradientBoosting and AdaBoost tune their number of estimators inside the search space.
- **[M1]** Search spaces and the worst-case point of each are recorded in
  `configs/training.yaml`.

### 1.4 Stage C

The six finalists are refit on months 0-4 (always the full training data) and scored once on
month 5. They are ranked by recall at 5% FPR, using the pre-set paired-bootstrap tie rule, then
PR-AUC, then the simpler pipeline, then inference latency. CatBoost has no special status.

## 2. Evaluation methodology

### 2.1 Recall at 5% FPR: exact definition

- An application is flagged when its score is at or above a threshold t. In the evaluated set,
  FPR(t) = flagged legitimate / all legitimate and recall(t) = flagged fraud / all fraud.
- **Recall at 5% FPR is the highest recall(t) over every threshold with FPR(t) <= 0.05.**
- **Ties:** candidate thresholds are the distinct score values plus "flag nothing".
  Applications with equal scores are always on the same side of the threshold; if a tied block
  would push FPR above 5%, the whole block stays unflagged. No interpolation and no random tie
  breaking. The threshold and the FPR actually achieved are reported alongside.
- **Reference implementation:** scikit-learn's `roc_curve(..., drop_intermediate=False)`, then
  the maximum recall where FPR <= 0.05; tests compare against it and against hand-built ties.
- **Where the threshold comes from:** for comparing models, within the evaluated set. On the test
  months it is reported two ways: (a) found within months 6-7, comparable with the BAF paper;
  (b) the month-5 threshold applied unchanged, with the FPR and recall it achieves.
- **Bootstrap:** 1,000 resamples, fixed seed, fraud and legitimate rows resampled separately.
  Within-set metrics recompute their threshold in every resample; fixed-threshold metrics keep
  the month-5 threshold; paired comparisons resample the same rows for both models. The 95%
  interval of the difference drives the tie rule.
- **Edge case:** a set with no fraud or no legitimate rows raises an error.

### 2.2 Other metrics

| Metric | Where measured | Role |
|---|---|---|
| PR-AUC (average precision, step-wise, no interpolation) | Development folds, month 5, test | Secondary; breaks ties |
| ROC-AUC (tied scores count as half) | Same | Secondary |
| Precision and recall when reviewing the top k% (a tied block at the cut stays out if it would exceed k) | Month 5, test | Operational view |
| Brier score, log loss, calibration error (10 equal-size bins), reliability table, calibration slope and intercept | Month 5 (out-of-fold), test | Calibration |
| FPR ratio between age groups (under 50 vs 50+), recall per group | Month 5, test | Fairness |
| Policy outcomes: review and decline shares, policy FPR, fraud captured, decline precision | Month 5 (cross-validated development estimates), test | Policy |
| Simulated cost | Month 5, test | Business view, labelled as simulated |

### 2.3 Calibration

- **Training data:** month 5 only, all 119,323 applications (1,411 fraud) at their natural
  fraud rate. The champion was trained on months 0-4 and never sees month 5; months 6-7 are
  never used.
- **Input:** the champion's raw log-odds z (for S3, the prior-corrected output; Platt's
  intercept absorbs the constant shift, so calibrated probabilities are identical either way).
- **Method (fixed in advance):** Platt scaling, an unpenalised logistic fit p = sigma(a z + b).
- **Cross-fitting:** 5 folds, stratified by label, fixed seed (about 23,865 rows and 282 fraud
  each). A calibrator fitted on the other four folds scores each fold, so every month-5 row
  gets an **out-of-fold (OOF) probability** from a calibrator that never saw it. These OOF
  probabilities serve (1) the calibration diagnostics and (2) policy fitting (2.4).
- **Final calibrator:** refitted on all of month 5 and frozen; applied to months 6-7 and in
  serving. On month 5 it is used only for the labelled consistency check in 2.4.

### 2.4 Policy fitting and its evaluation

- **Not fitted:** the thresholds t_R and t_D follow from the labelled assumptions alone.
- **Fitted on OOF probabilities:** the capacity price lambda, the smallest lambda >= 0 that keeps
  the review share <= k, is fitted on the month-5 OOF probabilities.
- **Nested cross-fitting (evaluates the whole calibrate-then-fit-lambda procedure):** the outer
  loop uses the same 5 folds. For outer fold i, a 4-fold inner cross-fit on the other four folds
  produces OOF probabilities and lambda_i is fitted on them; a calibrator fitted on the whole
  outer training set scores fold i, and lambda_i with the assumption-based thresholds assigns
  approve, review or decline. Fold i's outcomes are thus decided by a calibrator and a lambda that
  never saw fold i. Results are pooled over the outer folds with bootstrap intervals: review
  share vs k (including how often a fold exceeds it), fraud captured, decline precision, policy
  FPR and simulated cost.
- **Frozen package:** the final calibrator (all of month 5) plus lambda fitted on the full set of
  OOF probabilities. Its own month-5 review share is reported as a consistency check, labelled
  in-sample.
- **Leakage prevention:** lambda is fitted only on OOF probabilities; in the nested estimates
  neither the calibrator nor lambda has seen the evaluated row; the champion is chosen first
  with rank metrics that a monotone calibration cannot change; months 6-7 stay untouched.
- **Labels:** nested month-5 results are "cross-validated development estimates", not
  independent generalisation estimates, because month 5 also chose the champion. Months 6-7,
  evaluated once, remain the only independent evaluation.
- **Scenarios:** each scenario's lambda is fitted the same way, receives the same nested
  estimates and is frozen before the unlock.

### 2.5 Simulated assumptions and sensitivity scenarios

Every input below is a simulated assumption, not data or fact (values in `configs/policy.yaml`,
each with status `simulated`):

| Input | Headline value | Source |
|---|---|---|
| C_FN, loss when fraud is approved | Rp5,000,000 | Original notebook (illustrative) |
| C_R, cost of one review | Rp50,000 | Original notebook (illustrative) |
| C_D, cost of declining a legitimate applicant | Rp1,000,000 | Original notebook (illustrative) |
| r, share of fraud a review catches | 0.9 | Assumption; the notebook implicitly used 1.0 |
| k, review capacity | 5% of applications | Assumption |

How r moves the thresholds (from the assumptions alone): r = 0.5: t_R 0.020, t_D 0.271;
r = 0.7: 0.014, 0.380; r = 0.8: 0.0125, 0.475; r = 0.9: 0.011, 0.633; r = 1.0: 0.010, 0.950.

- **Scenarios,** each changing one input from the headline: r = 0.5, 0.7, 1.0; C_FN, C_D and
  C_R each halved and doubled; k = 1%, 2%, 10%. The approved plan counts 13 scenarios plus the
  headline. **[M1]** The list above has 12; r = 0.8 (from the r table) was added as the 13th and
  approved by the owner after M1. Every r value is a simulated assumption, not an empirically
  measured review effectiveness.
- **Frozen before the unlock:** each scenario's lambda is fitted on month 5 and its thresholds go
  into the manifest. Months 6-7 only evaluate them.
- **Expected values, not random draws:** for example, each reviewed fraud adds (1 - r) C_FN to
  the simulated cost.
- **Labels:** every table and chart says "simulated under stated assumptions; not observed
  costs, losses or savings".

### 2.6 FPR vs review capacity

The 5% FPR threshold is used only to compare models. Review volume comes only from k and the
assumptions. Reports show both, with flagged share = FPR x (1 - p) + recall x p, where p is the
fraud rate.

### 2.7 Protection of months 6-7

1. The development loader never reads them (and `months=` subsets cannot reach them);
2. unlocking needs the environment variable, the manifest and a reason, and is logged;
3. every frozen file is checked against its hash, including the scenario table and the Stage A
   sampling manifest;
4. a test guards against any other code reading them;
5. the final-evaluation DVC stage stays frozen.

No access before the owner's explicit approval. These are procedural safeguards, not a security
boundary.

## 3. Data and feature engineering

### 3.1 Per-feature missing-value mapping

| Column | Missing code | Rule | Other negative values (months 0-5) |
|---|---|---|---|
| `prev_address_months_count` | -1 | equals -1 | None |
| `current_address_months_count` | -1 | equals -1 | None |
| `bank_months_count` | -1 | equals -1 | None |
| `session_length_in_minutes` | -1 | equals -1 | None |
| `device_distinct_emails_8w` | -1 | equals -1 | None |
| `intended_balcon_amount` | any negative | below 0 | 585,908 rows (73.7%) negative, all treated as missing; 0 stays valid |
| `velocity_6h` | none | - | 20 negative values, valid per the datasheet, kept |
| `credit_risk_score` | none | - | 13,435 negative values, valid per the datasheet, kept |

S2, S3 and the Stage A benchmark use the mapping, adding "was missing" flags where a model needs
them; S1 keeps the raw codes. A raw-vs-mapped comparison runs on the development folds only.
Tests: valid negatives kept; 0 kept in every coded column; -1 converted only in the five -1
columns; -0.5 in `intended_balcon_amount` becomes missing while 0.0 does not; -2 in a -1 column
stays and is reported invalid; the mapped columns match the datasheet's list.

### 3.2 Out-of-range counts reconciled

| Report | Population | Documented range | Below | Above | Total |
|---|---|---|---:|---:|---:|
| Phase 1 validation summary | Whole file, months 0-7 (1,000,000 rows) | 200-2,000 | 163 | 41 | 204 |
| Development profile | Months 0-5 (794,989 rows) | 200-2,000 | 85 | 38 | 123 |

The 123 are part of the 204; the other 81 fall in months 6-7, a label-free count exposed by the
whole-file integrity check, which the protocol allows; no decision uses it. Every count names
its population. Out-of-range values are kept, not clipped.

### 3.3-3.6 Categories, validity checks, shift, features

- **Categories:** built-in handling in CatBoost/LightGBM/XGBoost for S2 and S3, one-hot
  elsewhere, target encoding only in S1. A category never seen in training is treated as
  missing at prediction time.
- **Leakage and validity checks (training months only):** `month` is excluded as a feature;
  `device_fraud_count` is dropped; any single feature with ROC-AUC above 0.8 is investigated;
  duplicates within months 0-5 are checked; every fitted step stays inside the fold pipeline.
- **Month-5 shift:** PSI per feature, a classifier that tells month 5 apart from months 0-4,
  and fraud rates by missingness. Descriptive only; anything serious goes to the owner as an
  amendment before the unlock.
- **[M2 addendum]** The shift report showed that the velocity features follow the calendar. An
  owner-approved descriptive check on the development folds (`reports/data/velocity_check.md`)
  found no consistent effect of removing them; the feature set is unchanged.
- **No new features** beyond the missing flags.
- **Lean data types** in every job: float32 numbers and pandas categories (standard setup, not a
  memory fallback).

## 4. Explainability

- **Calculation scale:** SHAP values on the model's raw output z (log-odds for the binary
  log-loss objectives used here). CatBoost, LightGBM and XGBoost use their built-in TreeSHAP
  (path-dependent); logistic regression uses exact linear contributions. For models trained on
  resampled data (S1, S3), z is the log-odds of the resampled training data.
- **Platt scaling, exact on the log-odds scale:** z = phi_0 + sum_j phi_j, so a z + b = (a phi_0 +
  b) + sum_j (a phi_j): each feature's contribution on the calibrated log-odds scale is exactly
  a phi_j. With a > 0 (checked) signs and rankings don't change.
- **Probability scale:** p = sigma(a z + b) is non-linear; per-feature contributions don't add
  up in probability terms. Explanations are shown in calibrated log-odds; probabilities appear
  only for the base value and the final prediction.
- **Global:** mean |a phi_j| per original feature on a fixed 20K stratified sample of month 5
  (one-hot and flag columns summed back, which keeps additivity), plus permutation importance
  (drop in recall at 5% FPR).
- **Individual:** top contributions in calibrated log-odds, plus base and final probability.
- **Limitations stated:** associations, not causes; correlated features share credit;
  path-dependent TreeSHAP; synthetic data; sensitive attributes shown openly; explanations are
  never used to choose features.

## 5. Experiment tracking and reproducibility

- **MLflow, local:** SQLite under `artifacts/mlflow/`, no server. Every run logs parameters,
  fold metrics, a config snapshot, git commit, data SHA-256 and `uv.lock` hash. Only finalists
  and the champion store model files; the frozen champion is registered locally. Server,
  PostgreSQL, aliases and promotion come in Phase 3. Telemetry is switched off.
- **Model files:** CatBoost's own format where possible, otherwise joblib, each with a
  `metadata.json`. All local, git-ignored, in DVC's cache without a remote.
- **Configuration:** `configs/training.yaml` (model types, strategies, search spaces, budgets,
  seeds, bootstrap, resources) and `configs/policy.yaml` (labelled assumptions and scenarios).
  Seeds and thread counts are fixed; LightGBM runs in deterministic mode.
- **DVC stages:** benchmark -> tune -> select -> calibrate -> freeze, plus a final-evaluation
  stage kept frozen.
- **Manifest, hash-checked at the unlock:** champion model, preprocessing, calibrator (a, b);
  headline thresholds and lambda, the scenario table; configs, the Stage A sampling manifest,
  data SHA-256, git commit, `uv.lock` hash. The access log records the manifest and model
  hashes.

## 6. Comparison with the original approach

| Rung | What | Evaluated on |
|---|---|---|
| 1 | Original notebook as published (reproduced in Phase 1) | Its overlapping "test" months 5-7: ROC-AUC 0.9146, recall 0.9676 at threshold 0.073 |
| 2 | Legacy reference: original recipe with its published settings (including its invalid SMOTE step), retrained on months 0-4 | Month 5, then months 6-7 after the freeze; thresholds 0.5 and 0.073 applied unchanged, with flag rates |
| 3 | Original recipe, corrected and tuned (Stage B, S1) | Same |
| 4 | FraudGuard champion | Same |

### 6.1 How the original notebook used each month

| Step | Cells | Data used | Overlap with the notebook's "test" set (months 5-7: 324,334 rows, 4,289 fraud) |
|---|---|---|---|
| Exploration that shaped design choices | 9-14 | Whole file, all months, labels included | All test rows (design choices, not fitted parameters) |
| Undersampling | 15 | All fraud + 22,058 legitimate rows from all months | - |
| Preprocessing fit | 19 | Months 0-5 of the sample (25,647 rows, 8,151 fraud) | Month 5: all 1,411 fraud + its sampled legitimate rows |
| Model fitting | 21, 24, 28 | SMOTE-expanded training set (34,992 rows) | The same 1,411 fraud cases, also SMOTE seeds |
| Hyperparameter tuning | 26 | 3-fold CV inside the SMOTE training set | Same |
| Model selection | 24 | Months 6-7 of the sample (7,440 rows, 2,878 fraud) | 2,878 fraud + 4,562 legitimate |
| Threshold selection (0.073) | 28, 29 | Same validation set | Same |
| Final evaluation | 31 | All rows of months 5-7 | - |
| Threshold and Pyomo re-selection | 32, 34, 35 | The test set itself | All test rows |

The Phase 0 audit stands unchanged: every one of the 4,289 test fraud cases was used before the
final evaluation (1,411 from month 5 to fit the model; 2,878 from months 6-7 to select it and its
thresholds). Rung 1b (scoring the notebook's model on months 6-7) stays removed: it would avoid
the fitting overlap but not the selection and threshold overlap.

### 6.2 Controlled leakage diagnostic

Labelled everywhere: "controlled diagnostic on development months with a comparable model; it
measures each mechanism separately and does not decompose the original notebook's gap". Months
0-4 only, with the legacy reference recipe.

- **D1, fitting overlap:** month 3 (150,936 rows, 1,392 fraud) split into halves A and B
  (stratified, fixed seed). Train on months 0-2 plus A with the recipe's undersampling and
  SMOTE.
  - **In-sample group (A_fit):** only A's original rows actually fitted (all of A's fraud plus
    the legitimate rows drawn by undersampling); SMOTE rows and undrawn rows excluded.
    Expected about 2,165 rows, 696 fraud, about 32% fraud.
  - **Holdout:** all of B (about 75,470 rows, 696 fraud, about 0.9%).
  - **Main comparison:** ROC-AUC and recall at 5% FPR, which depend only on within-class score
    distributions. A_fit's 5% FPR threshold rests on about 73 legitimate rows, so its interval
    is wide. Precision and PR-AUC are reported per group but not compared directly; as a
    labelled aid, A_fit's precision and PR-AUC are recomputed at B's fraud rate.
  - **Descriptive only:** A as a whole and A + B combined.
- **D2, threshold-selection overlap:** month 4 split into halves C and D. Thresholds fitted on C
  by the notebook's rule (lowest threshold with precision >= 0.55; "not attainable" is reported
  where the notebook silently fell back to 0.5) and by the 5% FPR rule. Main comparison: C
  (threshold-fitting results) vs D (holdout) on precision, recall, FPR and flagged share.
- **D3, distorted fraud rate:** the notebook's rule fitted on C undersampled to 38.7% fraud and
  on C at its natural rate; both thresholds evaluated on the same clean D.
- **Statistics:** 5 split seeds (each value, mean and range); two-sample stratified bootstrap
  (A_fit and B are disjoint; for D2, C is resampled with the threshold refitted, and D
  independently).

## 7. Resources

- **Packages:** scikit-learn 1.9.1, scipy 1.17.1, imbalanced-learn 0.14.2, category-encoders
  2.13.0, Optuna 5.1.0, MLflow 3.19.0, matplotlib 3.11.2; CatBoost 1.2.10, XGBoost 2.1.4,
  LightGBM 4.6.0 shared with the legacy environment; no `shap` library unless needed.
- **Disk:** about 0.5-1 GB.
- **RAM safety:**
  - **Measuring (M1 pilot):** each pilot job runs in its own child process; peak memory is read
    with `psutil`; a watcher samples the process tree every 0.5 s; for each model type and
    strategy the pilot reports rows, run time, peak RAM and a projected full-size peak (linear
    in rows, x1.3).
  - **Budget:** B = RAM available when a job starts minus 1 GB, capped at a configured maximum;
    a job starts only if its projected peak fits B; if less than 2 GB is free, nothing starts.
  - **One heavy job at a time:** no parallel trials or folds, no extra worker processes; threads
    inside a model are fine.
  - **Lean data types** in every job (float32, pandas categories), not a fallback.
  - **Watchdog:** above B + 0.5 GB the job is stopped and recorded "aborted: memory".
  - **No automatic change to any experiment:** if a projected peak exceeds B, or the watchdog
    stops a job, the pipeline stops, reports the job, its projected or measured peak, the
    budget and the free RAM, and waits. Allowed without approval: waiting, and re-running the
    identical job after applications are closed. Any change to sample size, method or scope
    needs the owner's approval. Stage A's approved sampling is unchanged; Stage C finalists
    always use the full training data.
- **Runtime:** about 5.5-8.5 hours of machine time in total, to be calibrated by the M1 pilot.

## 8. Engineering autonomy: recommendations (as approved)

| # | Recommendation | Class |
|---|---|---|
| 1 | Decision-policy core in Phase 2; the simulator screen stays in Phase 6 | Essential |
| 2 | Test-lock hardening (hash checks, guard test, frozen stage) | Essential |
| 3 | Scenario thresholds frozen before the unlock | Essential |
| 4 | Stage A on a fixed sample, saved with its manifest | Recommended |
| 5 | Shortlist stability check on full data | Recommended |
| 6 | Controlled leakage diagnostic (months 0-4) | Recommended |
| 7 | Optuna with time caps (no pruning) | Recommended |
| 8 | Local MLflow now, server in Phase 3 | Recommended |
| 9 | Built-in SHAP, no `shap` library unless needed | Recommended |
| 10 | Shared CatBoost/XGBoost/LightGBM versions | Recommended |
| 11 | Owner approval before the single test unlock | Recommended |
| 12 | Pyomo moved to Phase 6; no new features beyond missing flags | Recommended |
| 13 | A variant without `customer_age`, as a fairness check | Optional |
| 14 | Draft the model card now rather than in Phase 8 | Optional |

## Milestones

**M1: environment, configuration, protocol amendment A1, timing pilot.**
Deliverables: the new packages; `configs/training.yaml` (S1 without SMOTE, S3 without class
weights, no pruning, budgets, lean data types, stop-and-ask memory policy) and
`configs/policy.yaml`; protocol amendment A1; this plan; the timing and peak-RAM pilot.
Accepted when `uv sync --locked` works, smoke tests of all new libraries pass on NumPy 2.4.6,
the configs validate with every assumption labelled simulated, and the pilot reports timings
and peak RAM for every job type with a final budget, each planned job either fitting B or being
flagged for the owner's decision.

**M2: features, sampling, data diagnostics.** Fold-safe pipelines; the per-feature mapping
tests; the Stage A sampler with its manifest; validity checks; the month-5 shift report; the
raw-vs-mapped comparison; the "S1 adds no rows" test and the ordinary-SMOTE demonstration test.
Accepted when every mapping test passes, the sampler is deterministic and touches only fit
months, pipelines fit only on fit rows, and diagnostics use months 0-5 only.

**M3: evaluation, statistics, test-lock hardening.** The metrics of section 2 (including exact
recall at 5% FPR), the bootstrap and tie rule, the manifest builder and checker, the guard test.
Accepted when recall at FPR matches the `roc_curve` reference, tied blocks are never split, an FPR
of exactly 5% is allowed, a one-class set raises an error, bootstrap thresholds are recomputed
or held fixed reproducibly, and a tampered file blocks the unlock.

**M4: training orchestration and tracking.** Model types and strategies, the S3 correction
wrapper with its tests, the tuning objective (no trial ever scored on one fold), saved models
with metadata, MLflow logging, commands, DVC stages, the scenario-table schema, the memory guard
(a simulated overrun stops the run, records "aborted: memory" and leaves sample sizes and the job
list unchanged), S3 natural-rate diagnostics, early stopping on ROC-AUC, and a test that adding
any constant to a candidate's log-odds leaves Stage A/B/C rankings and the tie rule unchanged
while Brier score and log loss change.

**M5: benchmark, stability check, leakage diagnostic, strategies, selection.** Stage A with its
committed sampling manifest; the stability check (stop and ask if the shortlist changes); the
legacy reference; the controlled leakage diagnostic (D1 as A_fit vs B with counts, fraud rates,
the precision caveat and the two-sample bootstrap); Stage B and Stage C. Accepted when every run
is logged with seeds and hashes, the diagnostic uses months 0-4 only, month 5 is read only in
Stage C, the champion is chosen by the rule with intervals, and the access log is still empty.

**M6: calibration, policy, explanations, fairness (month 5).** The calibrator with OOF
diagnostics; lambda fitted on OOF probabilities with nested cross-fitting estimates; scenario
thresholds frozen into the table; SHAP; fairness diagnostics. Tests: every OOF probability came
from a calibrator that excluded its row (tracked by row ID); in the nested procedure neither the
calibrator nor the lambda deciding a row's action used that row; lambda fitting rejects input not
marked out-of-fold; the policy gate rejects uncalibrated probabilities; the consistency check is
labelled in-sample; the closed form equals a brute-force search; log-odds conversion and
additivity are exact.

**M7: freeze, owner approval, final evaluation, comparison.** The manifest, the owner's approval,
one logged unlock; the final evaluation (champion, other finalists and rungs 2-3 labelled "not
used for selection"); all scenarios; the comparison report (rungs 1-4 plus the diagnostic);
README and docs; the Phase 2 report. Accepted when there is exactly one unlock (or a documented
second), every hash is verified, every headline number has a 95% interval, FPR and capacity
results are shown separately, and every cost or effectiveness figure is labelled simulated.

## Owner decisions (final wording)

1. **Stage A, stability check and compute budget:** fixed sample (all fraud + 25% legitimate of
   the fit months, manifest saved, evaluation months never sampled); top 4 refit on full fold-2
   data, owner asked if the top 2 change; Optuna as in 1.3.
2. **Data handling:** per-feature missing mapping (3.1), valid negatives kept; S1 raw codes;
   raw-vs-mapped comparison on development folds only; out-of-range values kept; sensitive
   attributes stay features, with a fairness report.
3. **Scope:** decision-policy core in Phase 2, Pyomo in Phase 6, built-in SHAP, matplotlib for
   report figures.
4. **Review effectiveness:** headline r = 0.9 as an assumption; 1.0 kept as a named scenario;
   sensitivity scenarios frozen before the unlock.
5. **MLflow:** local SQLite in Phase 2; server, PostgreSQL and aliases in Phase 3; telemetry off.
6. **Shared library versions:** CatBoost 1.2.10, XGBoost 2.1.4, LightGBM 4.6.0, subject to the M1
   smoke tests.
7. **Leakage diagnostic and test gate:** D1-D3 on months 0-4, labelled as a diagnostic; the frozen
   package is presented for approval before months 6-7 are opened once; the final report shows
   the champion, other finalists and rungs 2-3, each labelled "not used for selection".

A. **SMOTE:** S1 without SMOTE and no SMOTENC in Phase 2; ordinary SMOTE only in the legacy
   reference and the diagnostic, labelled invalid.
B. **Tuning without pruning:** every trial completes both folds; 25 trials or 45 minutes per
   search, at least 10 trials.
C. **RAM safety:** the M1 pilot measures peak RAM; heavy jobs run one at a time with a budget and
   a watchdog; if a job does not fit, stop, report and ask; no automatic sample reduction or
   skipped experiments; Stage A's sample as approved; Stage C always on full training data.

Revision 5 clarifications: the calibrator is trained on month 5 only; lambda is fitted on
out-of-fold probabilities with nested cross-fitting estimates; the S3 claim is limited to
rank-based metrics, with early stopping on ROC-AUC.
