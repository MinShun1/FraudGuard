# Evaluation protocol (pre-registered)

**Status:** frozen on 2026-12-21, before any model was trained for FraudGuard.
**Applies to:** Phase 2 onwards (model development, selection, calibration and decision policy).
**Changes:** only through a dated amendment in section 10, recorded before the test months are
unlocked. Changes made after an unlock are labelled post hoc wherever results are reported.

This document fixes, in advance, how models are developed, compared, calibrated and turned into
decisions, so that no choice can be tuned on the final test months. It answers three
requirements: keep review capacity separate from the model metric (section 5.3); keep the test
months untouched and be honest about the limits of the test lock (section 3); and explain how
selection, calibration, cross-fitting and policy optimisation interact (sections 6 to 9).

## 1. Data and roles

The dataset is the BAF **Base** file (1,000,000 synthetic bank account opening applications,
months 0 to 7). Each month has exactly one role:

| Months | Role | Used for | Never used for |
|---|---|---|---|
| 0-4 | Training | Fitting models; tuning and early stopping with forward-in-time folds (fit 0-2 / evaluate 3; fit 0-3 / evaluate 4); any feature or preprocessing decision | - |
| 5 | Validation | Selecting the champion (rank-based metric only); fitting the calibrator; estimating decision-policy volumes | Tuning, early stopping, feature or preprocessing decisions |
| 6-7 | Final test | One evaluation of the frozen package (model, calibrator, decision policy) | Any decision of any kind |

The month boundaries follow the BAF authors' practice of training on the first six months and
testing on the last two; month 5 is held back from training to give an untouched validation
month.

## 2. What the final test months may and may not touch

"Touching" months 6-7 means using any of their labels or feature values to inform a decision.
Two exceptions are allowed because they inform no modelling decision:

1. **Whole-file integrity checks at ingest:** structure, data types, allowed values, and total
   row, column and fraud counts. The totals (1,000,000 rows, 11,029 fraud cases) were already
   published by the original notebook. Range checks report counts only, not values.
2. **Row counts per month**, read from the `month` column alone.

Everything else about months 6-7 (fraud rates, distributions, model scores) stays unread until
the package is frozen.

## 3. The test lock: a procedural safeguard, not a security boundary

### 3.1 What it does

- Development code loads data with `load_development_frame()`, which filters on `month` while
  reading the Parquet file, so rows from months 6-7 are never returned to development code. The
  filter does not keep them out of memory: the reader can decode rows and then discard them
  (decision 100 in `docs/decision_log.md`).
- `select_split()` refuses the test split.
- Months 6-7 are only returned by `load_test_frame()`, which requires all of:
  1. the environment variable `FRAUDGUARD_UNLOCK_TEST=1`;
  2. a frozen manifest at `artifacts/frozen/manifest.json`, written once the model, calibrator
     and decision policy are frozen;
  3. a written reason.
- Every successful unlock appends a line to `reports/test_access_log.jsonl` with the time, the
  reason, the manifest's SHA-256 and the git commit. The log is committed, so accesses are
  visible in the project history.

### 3.2 Limitations

The lock reduces the risk of *accidental* use. It cannot prevent *deliberate* or careless
bypassing, and it should not be described as more than that:

- **Not a security boundary.** Anyone, or any script, can read `Base.csv` or the Parquet file
  directly with pandas. Nothing outside the project's own loaders is restricted.
- **Self-asserted conditions.** The environment variable and the manifest can be created by
  hand; the lock checks that they exist, not that the freeze was genuine.
- **The access log is not tamper-proof.** It is a plain text file. Committing it gives a
  history, but entries could be edited or never written by code that bypasses the loader.
- **Some test-period information is already public.** The original notebook's outputs include
  statistics computed over months 5-7 (for example 4,289 fraud cases and a ROC-AUC of 0.9146).
  They cannot be unseen; this protocol only guarantees that no decision uses them.
- **The legacy reproduction runs the original notebook,** which evaluates on months 5-7 by
  design. It reproduces numbers that are already published, and none of its outputs feed a
  decision in the new pipeline.
- **The real control is review.** Code review of every data access and the committed access
  log are what make the guarantee credible; the lock makes violations unlikely and visible.

### 3.3 Final evaluation procedure

1. Freeze: write the manifest (model hash, calibrator parameters, policy parameters, cost
   assumptions, data SHA-256, git commit). Commit it.
2. Unlock once, evaluate the frozen package on months 6-7, write the results.
3. If a defect is found afterwards, fix it, record an amendment (section 10), re-run, and
   report the result as a second, logged access. Both results stay in the record.

## 4. Candidate models

Selection is a three-stage tournament. Stages A and B use only the training months (0-4);
month 5 is first used in stage C.

- **Stage A: benchmark (preserves the original study).** The ten model families of the original
  notebook are re-run under this protocol on the development folds, each with consistent,
  family-appropriate preprocessing. Families too slow for the full training data (for example
  k-nearest neighbours) use a documented, fixed subsample. The two best families by the primary
  metric (averaged over the development folds) go forward. *(Amended by A1.1: every family uses
  the same fixed sample, and a stability check follows.)*
- **Stage B: training approaches.** Each of the two families is trained with three approaches,
  each with the same tuning budget on the development folds:
  1. *Original recipe:* undersample legitimate applications to twice the fraud count, target and
     one-hot encoding, RobustScaler, SMOTE and class weights, all inside the training months.
  2. *Full data, native categories:* all training rows, native categorical handling where the
     family supports it, class weighting as a tuned option.
  3. *Undersampling with prior correction:* legitimate applications undersampled for speed,
     with the scores corrected for the sampling rate.

  *(Amended by A1.1: approach 1 has no SMOTE; approach 3 uses no class weights.)*
- **Stage C: selection.** The six finalists are refit on months 0-4 with their chosen settings,
  scored on month 5 and ranked by the primary metric with the tie rule (section 6). CatBoost has
  no special status: the protocol decides.

## 5. Metrics

### 5.1 Primary metric: recall at 5% false-positive rate

Within the evaluated set, take the score threshold at which 5% of *legitimate* applications
score above it; recall is the share of *fraudulent* applications above that threshold. This is
the metric used by the BAF authors. It depends only on the ranking of scores, so a monotone
calibration cannot change it. *(Exact definition with ties: A1.2.)*

### 5.2 Secondary metrics

PR-AUC (average precision) and ROC-AUC on month 5 and on the test months. On the test months
only: calibration quality (Brier score, reliability curve), decision-policy outcomes (section 8)
and fairness measures (section 8.5).

### 5.3 Why 5% FPR is not the same as reviewing 5% of applications

The 5% false-positive rate is a **model-comparison point**. Review capacity is an **operational
constraint** of the decision policy. They are kept separate:

- At any threshold, the share of *all* applications that score above it is
  `flagged share = FPR x (1 - p) + recall x p`, where `p` is the fraud prevalence.
  *Illustration only (not a result):* with `p = 1.3%` and recall 50%, a 5% FPR flags about
  `0.05 x 0.987 + 0.50 x 0.013 = 5.6%` of applications. The flagged share moves with prevalence
  and recall, so it is never assumed to equal the FPR.
- The decision policy (section 8) does not use the 5% FPR threshold at all. Its review volume is
  set by the configured capacity `k` and the cost assumptions. The policy's own false-positive
  rate, review share and decline share are measured and reported separately.
- Using 5% FPR for model selection and, say, 5% review capacity in the policy is a coincidence
  of defaults, not a link. Changing one does not change the other.

## 6. Tie rule and uncertainty

- **Procedure:** 1,000 paired bootstrap resamples of month 5, stratified by label, with a fixed
  seed. For each finalist, compute the difference in the primary metric from the leader.
- **Ties:** a finalist whose 95% percentile interval for that difference includes zero is tied
  with the leader.
- **Tie-breaks, in order:** higher PR-AUC (same procedure), then the simpler pipeline (fewer
  preprocessing steps, no synthetic oversampling), then lower inference latency. *(Carried out
  as fixed in A1.10, section 10.1; exact ties as defined in A1.11.)*
- **Reading:** these intervals are an operational device of the selection rule, not independent
  statistical inference: the leader is chosen on the same month-5 data and no multiple-comparison
  correction is applied (A1.11).
- **Why it matters:** month 5 contains 1,411 fraud cases (derived from the original notebook's
  printed counts), so recall around 50% is only precise to about +/-2.6 percentage points.

## 7. Calibration

- **Method:** Platt scaling (a logistic fit of the label on the model's raw score). It is fixed
  in advance; no calibration method is chosen by comparing results.
- **Data:** month 5, after the champion has been selected.
- **Why month 5 rather than out-of-fold within training:** fraud prevalence rises over time
  (about 0.85% to 1.5% by month according to the BAF paper; about 1.0% in months 0-4 in the
  original notebook's counts). The most recent labelled month tracks that shift. Out-of-fold
  calibration on months 2-4 would use older data and weaker fold models.
- **Cross-fitting inside month 5:** month 5 is split into five folds, stratified by label. For
  each fold, a calibrator is fitted on the other four folds and applied to the held-out fold. The
  resulting out-of-fold probabilities, never in-sample ones, are used for the calibration
  diagnostics on month 5 and for estimating decision-policy volumes (section 8.3).
  *(Detailed by A1.3: the capacity price is fitted on these probabilities. The nested
  cross-fitting of A1.3 is dropped by A2.1.)*
- **Calibrator used afterwards:** refit on all of month 5, then frozen. It is the one applied to
  the test months and in serving.

## 8. Decision policy

### 8.1 Assumptions (configurable, labelled, not financial data)

All values are simulation assumptions. Defaults reuse the original notebook's illustrative
numbers. They are not validated financial data, and results that use them are always labelled
as simulated.

| Symbol | Meaning | Default |
|---|---|---|
| `C_FN` | Loss when a fraudulent application is approved | Rp5,000,000 |
| `C_R` | Cost of one manual review | Rp50,000 |
| `C_D` | Cost of declining a legitimate applicant | Rp1,000,000 |
| `r` | Share of fraud that a reviewer catches | 1.0 *(amended by A1.4: headline 0.9; 1.0 kept as a named scenario)* |
| `k` | Review capacity, as a share of applications | 5% |

The original notebook charged the review cost only to legitimate applications that were
reviewed. Here every review costs `C_R`, because analyst time is spent either way. With the
defaults this moves the review threshold from about 0.0099 to 0.0100.

### 8.2 Cheapest action for a calibrated probability `p`

    approve : p x C_FN
    review  : C_R + p x (1 - r) x C_FN
    decline : (1 - p) x C_D

Choosing the cheapest action gives two thresholds:

    review  if p >= t_R = C_R / (r x C_FN)
    decline if p >= t_D = (C_D - C_R) / ((1 - r) x C_FN + C_D)

With the defaults, `t_R = 0.01` and `t_D = 0.95`. These numbers follow from the assumptions
alone; data enters only through calibration. If `t_R >= t_D`, reviewing is never worthwhile and
the policy has a single threshold `C_D / (C_FN + C_D)`.

### 8.3 Review capacity

If more than `k` of applications would be reviewed, each review is given an extra cost `lambda`
(a shadow price). `C_R` is replaced by `C_R + lambda`, and `lambda` is raised until the review
share fits `k`. The review band shrinks from both ends: borderline-low cases are approved and
near-certain fraud is declined.

With a single capacity limit this is exactly optimal, because every application uses one review
slot: ranking applications by the benefit of reviewing them and filling the slots is optimal.
`lambda` is estimated on the cross-fitted probabilities of month 5 and then frozen. *(Detailed by
A1.3.)*

### 8.4 Where an optimisation solver is used

With only the capacity limit, the closed form and a one-dimensional search are exact and need no
solver. Pyomo (with the HiGHS solver) is reserved for scenarios with several interacting limits,
for example review capacity plus a cap on the decline rate. Tests check that both methods give
the same answer when only the capacity limit applies. *(Amended by A2.6: Pyomo is not used.)*

### 8.5 Reporting rules

- Costs are reported as "simulated under the stated assumptions", always next to simple
  baselines (approve everything; review the top `k` by score). They are never presented as
  realised or expected savings.
- Changing the assumptions in the simulator only re-derives the thresholds; nothing is refitted
  on the test months.
- Fairness: for legitimate applicants, review and decline rates are reported by age group
  (`customer_age` below 50 and 50 or above, the groups used by the BAF authors). The policy has
  no group-specific thresholds.

## 9. How the steps interact

| Step | Data | Fitted or decided | Why it cannot leak or inflate the reported estimate |
|---|---|---|---|
| 1. Tuning | Months 0-4 (forward folds) | Hyperparameters, iteration counts, preprocessing | Month 5 and months 6-7 are not read |
| 2. Refit | Months 0-4 | Six finalist models | Same data as step 1 |
| 3. Selection | Month 5 | Champion | Uses a rank-based metric before any calibration exists |
| 4. Calibration | Month 5 | Platt calibrator | Monotone, so it cannot change the ranking used in step 3 |
| 5. Cross-fitting | Month 5, five folds | Out-of-fold probabilities | Each row's probability comes from a calibrator that never saw that row |
| 6. Policy | Month 5 out-of-fold probabilities | Capacity shadow price; thresholds from the assumptions | Thresholds need no data; volumes use out-of-fold probabilities only |
| 7. Freeze | - | Manifest | Fixes every artifact before the test months are read |
| 8. Final test | Months 6-7, once | Nothing; evaluation only | The only reported performance estimate |

**Residual optimism, stated openly.** Month 5 serves three purposes (selection, calibration,
volume estimation), and the champion is the best of six on that month. Month-5 numbers are
therefore development diagnostics only and are never reported as performance. The test months
provide the only performance estimate. Prevalence drift between month 5 and months 6-7 may leave
the calibration imperfect on the test months; that is reported, not hidden, and is what
monitoring is meant to catch.

## 10. Amendments

| Date | Change | Reason | Before or after a test unlock |
|---|---|---|---|
| 2026-12-21 | A1: Phase 2 design, sections 10.1 (A1.1-A1.14; A1.9 added after M1, A1.10 after M3, A1.11 before M5, A1.12-A1.14 before Stage B, all on 2026-12-22) | The owner approved the Phase 2 plan (revision 5, `docs/plans/phase2_plan.md`) before any FraudGuard model was trained | Before: months 6-7 have never been unlocked |
| 2026-12-22 | Section 3.1, wording only: rows from months 6-7 are "never returned to development code", instead of "never enter memory". No rule, metric, split or procedure changes | The audit recorded in decision 100 found that the original claim cannot be made | Before: months 6-7 have never been unlocked |
| 2026-12-24 | A2: shorter roadmap, section 10.2 (no nested cross-fitting, no D1-D3 diagnostic, two models on the test months, baseline label, wider manifest) | FraudGuard is a portfolio project; the owner approved roadmap R1-R5. Stage B and Stage C results were known | Before: months 6-7 have never been unlocked |

### 10.1 Amendment A1 (2026-12-21)

Recorded before any FraudGuard model was trained and before any unlock. The values are
pre-registered in `configs/training.yaml` and `configs/policy.yaml`, whose validators enforce
the rules below; the full rationale is in `docs/plans/phase2_plan.md`.

**A1.1 Candidate models and tuning (section 4).**

- *Stage A:* all ten notebook families, with the notebook's own hyperparameters and class
  weights, train on one fixed, seeded sample per development fold: all fraud cases plus 25% of
  the legitimate applications of that fold's fit months. Evaluation months are used in full and
  never sampled. Row identifiers and a manifest (seed, counts per month and class, SHA-256 of
  each index file) are saved. Missing codes are mapped per feature (A1.5).
- *Stability check:* the four best families are refit on fold 2's full fit data; if the best two
  change, the owner decides before Stage B.
- *Approach 1 (S1, original recipe corrected):* legitimate applications undersampled to twice
  the fraud count, target and one-hot encoding, RobustScaler, class weights tuned over the
  notebook's grid (1:10, 1:15, 1:20), raw missing codes. **No SMOTE and no SMOTENC:** ordinary
  SMOTE on encoded data creates rows no real application can have.
- *Legacy reference:* the original recipe with its SMOTE step and tuned CatBoost, kept only as
  comparison rung 2 and for the leakage diagnostic (A1.7), labelled "contains the original's
  invalid SMOTE step"; never a candidate, never selected, never frozen.
- *Approach 2 (S2, full data):* class weighting tuned among none, balanced and square-root
  balanced.
- *Approach 3 (S3):* all fraud plus legitimate rows at a tuned ratio (1:5, 1:10 or 1:20) and
  **no class weights**. Scores are prior-corrected once, logit(p) = logit(p_s) + ln(beta), and
  labelled "prior-corrected, uncalibrated". The correction is not calibration; S3 probabilities
  are checked on natural-rate development data and enter the decision policy only through the
  Platt calibrator.
- *Tuning:* Optuna TPE with a fixed seed, maximising mean recall at 5% FPR over the two folds.
  **No pruning:** every trial completes both folds. No new trial starts after 25 completed trials
  or 45 minutes; at least 10 trials complete (the time limit is extended and reported if
  needed); one trial at a time. CatBoost, LightGBM and XGBoost stop early on **ROC-AUC** of the
  fold's evaluation month; month 5 is never used for early stopping. Every selection step is
  rank-based, so the S3 correction cannot affect selection; probability metrics are diagnostics
  only.
- *Stage C:* finalists are always refit on the full months 0-4, with the mean best iteration
  count of the two folds.

**A1.2 Metrics (section 5).**

- *Recall at 5% FPR* is the highest recall over all thresholds whose empirical FPR is 5% or
  less. Candidate thresholds are the distinct scores plus "flag nothing"; tied scores are never
  split (a tied block that would exceed 5% stays unflagged); no interpolation, no random tie
  breaking. Reference: `roc_curve(..., drop_intermediate=False)`. A set without fraud or without
  legitimate rows raises an error. The threshold and the FPR achieved are reported.
- *Bootstrap:* 1,000 resamples, fixed seed, fraud and legitimate rows resampled separately; the
  threshold is recomputed in every resample, except for fixed-threshold views.
- *Test months:* reported both with a threshold found within months 6-7 and with the month-5
  threshold applied unchanged.
- *Added secondary metrics:* precision and recall at a top-k% review share; calibration slope and
  intercept, log loss and calibration error (10 equal-size bins); FPR ratio and recall by age
  group.

**A1.3 Calibration and policy fitting (sections 7 and 8.3).**

- The Platt calibrator (unpenalised, on the champion's raw log-odds) is trained on month 5 only.
  Five-fold stratified cross-fitting gives every month-5 row an out-of-fold probability from a
  calibrator that never saw it.
- The capacity price `lambda` is fitted on those out-of-fold probabilities. Nested
  cross-fitting (4-fold inner cross-fit inside each outer training set) evaluates the whole
  calibrate-then-fit procedure; its results are labelled "cross-validated development
  estimates", not independent estimates, because month 5 also selects the champion.
- The frozen package is the calibrator refitted on all of month 5 plus `lambda` from the full set
  of out-of-fold probabilities; its own month-5 review share is reported as an in-sample
  consistency check.
- The policy accepts only probabilities from a frozen Platt calibrator with completed
  diagnostics.

**A1.4 Decision-policy assumptions (section 8).**

- Headline review effectiveness `r = 0.9`; the notebook's implicit 1.0 is kept as a named
  scenario. Every assumption carries the status "simulated".
- Sensitivity scenarios, each changing one assumption: `r` = 0.5, 0.7, 0.8, 1.0; `C_FN`, `C_D`,
  `C_R` each halved and doubled; `k` = 1%, 2%, 10%. Each scenario's `lambda` is fitted like the
  headline's and frozen, with its thresholds, before the unlock; the test months only evaluate
  them. (The approved plan counts 13 scenarios but lists 12; `r` = 0.8, from the plan's own
  table of `r` values, was added as the 13th and approved by the owner after M1.)
- Every value of `r`, headline or scenario, is a simulated assumption, not an empirically
  measured review effectiveness, and is labelled that way wherever it is reported.
- Pyomo is deferred to Phase 6; Phase 2 uses the closed form and the one-dimensional search.

**A1.5 Data handling.**

- Missing codes are mapped per feature as listed in `configs/features.yaml` (the five -1 columns
  and negative `intended_balcon_amount`); negative `velocity_6h` and `credit_risk_score` values
  are valid and kept. S1 and the legacy reference keep raw codes.
- `month` is never a feature; `device_fraud_count` (constant) is dropped; no new features beyond
  missing-value flags; a category unseen in training is treated as missing.
- Every job holds its data as float32 numbers and pandas categories.
- Work before Stage C reads months 0-4 only (`load_development_frame(months=...)`).
- A month-5 shift report (PSI, a month classifier, fraud rate by missingness) is descriptive
  only; a serious finding would require a further amendment before the unlock.

**A1.6 Explanations.** Native TreeSHAP (or exact linear contributions) on the model's raw
log-odds; contributions on the calibrated log-odds scale are exactly `a x phi`; no per-feature
probability effects are reported.

**A1.7 Comparison with the original and leakage diagnostic.** Rungs: (1) the notebook as
published, (2) the legacy reference retrained on months 0-4, (3) S1 tuned, (4) the champion. The
earlier idea of scoring the notebook's own model on months 6-7 is dropped: those months chose its
model and thresholds. A controlled leakage diagnostic on months 0-4 measures fitting overlap
(D1: in-sample rows actually fitted vs a same-month holdout, ROC-AUC and recall at 5% FPR),
threshold-selection overlap (D2) and a distorted fraud rate (D3), with five split seeds and a
two-sample bootstrap, labelled as a diagnostic that does not decompose the notebook's gap.

**A1.8 Test-lock hardening and resources (section 3).** Frozen-file hash checks extend to the
scenario table and the Stage A sampling manifest; a guard test and a frozen final-evaluation
stage are added. Heavy jobs run one at a time under a memory budget and watchdog; if a job does
not fit, work stops and the owner decides. No sample is reduced and no experiment is skipped
automatically.

**A1.9 Stage B time checkpoint (added after M1, owner decision of 2026-12-21).** After the
shortlist stability check, the shortlist and its Stage B time estimate (from the timing pilot)
are reported. If the estimate exceeds 8.5 hours, work stops until the owner approves Stage B.
This is a procedural gate; it changes no method.

**A1.10 Operational tie rule (clarified at the owner's request after M3, 2026-12-21, before any
Stage C result).** The approved order of section 6 is unchanged; this fixes how each step is
carried out (`fraudguard.evaluation.selection`).

1. *Leader:* every finalist is scored on the same month-5 rows; the leader has the highest
   recall at 5% FPR (A1.2). With exactly equal values the first finalist in the given order
   leads, and the paired comparison then treats them as tied.
2. *Paired bootstrap:* for every other finalist, the difference recall(finalist) - recall(leader)
   over 1,000 resamples. Each resample draws the fraud rows and the legitimate rows separately,
   with replacement, so both class counts stay fixed (stratified by label). In each resample
   both models are scored on exactly the same rows, and each recomputes its own 5%-FPR
   threshold. The interval runs from the 2.5th to the 97.5th percentile of the differences.
   Every comparison uses the same seed, hence the same 1,000 resamples.
3. *Better or tied:* the leader is better than a finalist exactly when that finalist's whole
   interval lies below zero (upper bound < 0); the finalist is then out. Otherwise it is tied
   with the leader: the interval includes zero (bounds inclusive), or, in a case not expected
   but possible with percentile intervals, lies entirely above zero (recorded). No adjustment
   for multiple comparisons.
4. *Tie-breaks among the leader and the finalists tied with it, in the approved order:*
   a. PR-AUC by the same procedure: the highest PR-AUC leads; another finalist is out only if
      its PR-AUC difference interval lies entirely below zero;
   b. the simpler pipeline: no synthetic oversampling first, then the fewest pipeline steps.
      Steps are every data operation between a raw application and the model, at fit or
      prediction time: native recipe 2 (missing codes to NaN, unseen categories), imputation
      with one-hot 3, the same with scaling 4, the notebook's target + one-hot + scaling 3; plus
      undersampling 1 (S1, S3) and the prior correction 1 (S3). Lean data types, the model and
      class weights are not steps;
   c. the lowest inference latency: median of 5 timed runs (after 1 untimed run) scoring the
      same seeded 10,000 evaluation rows end to end, in milliseconds per 1,000 rows, recorded
      automatically in each model's metadata (`latency` in `configs/training.yaml`);
   d. finalists still exactly tied: the owner decides. No further rule is added.

**A1.11 Exact ties, the Stage C refit size, the reading of the month-5 intervals and the
training guard (fixed at the owner's request before M5, 2026-12-22, before any training on
real data).** No approved order or method changes; this makes four rules explicit.

1. *Exact tie, in every stage* (`fraudguard.evaluation.ties`): recall at 5% FPR is the fraction
   of fraud cases detected at the threshold among the fraud cases of the evaluation rows.
   Candidates are compared on these exact fractions, and a mean over folds is the exact mean of
   the folds' fractions (integer arithmetic), so floating-point rounding can neither create nor
   hide a tie: 1/1000 and 10/1200 tie with 6/1000 and 4/1200 (both 7/1500) although their
   floating-point means differ in the last bit. PR-AUC values, and their means over folds
   (computed with `math.fsum`), tie only when identical. There is no tolerance. On a single
   evaluation set (the stability check, Stage C) every candidate has the same fraud count, so
   equal recall means the same number of fraud cases detected.
2. *Order of resolution:* the higher recall; on an exact tie, the higher PR-AUC (its mean over
   folds where the recall is a mean); on an exact tie in both, the incoming order: the
   configured type order in Stage A, the Stage A ranking in the stability check (whose top two
   are compared as a set), the earlier trial in a Stage B search. Stage C follows A1.10.
3. *Stage C refit size* for the types with early stopping (CatBoost, LightGBM, XGBoost): each
   fold's best iteration is recorded as a count, the boosting rounds up to and including the
   best-scoring round (CatBoost's best index + 1, LightGBM's best iteration, which counts from
   1, XGBoost's best index + 1), which is also the number of rounds that fold's model predicts
   with. Stage C refits with the mean of the two counts, rounded to the nearest integer with
   halves rounded up (100.5 becomes 101), computed with integers as (2 x sum + n) div (2 x n).
4. *Reading the month-5 intervals:* the bootstrap intervals of A1.10 are an operational device
   of the pre-registered selection rule, not independent statistical inference. The leader is
   chosen on the same month-5 rows the intervals are computed on, and no correction for
   multiple comparisons is applied; reports must not present an interval as a test of whether
   one model is better than another.
5. *Training guard:* a training stage starts only when the code and configuration (`src`,
   `configs`, `pyproject.toml`, `uv.lock`, `dvc.yaml`) are exactly the last commit, with nothing
   staged, unstaged or untracked there; the commit is recorded with every result. Stage outputs
   (reports, `dvc.lock`, artifacts) do not block the next stage.

**A1.12 Safe resume of Stage B searches (procedural amendment, approved by the owner on
2026-12-22, before any Stage B run).** No method, budget or approval rule changes: models,
search spaces, sampler and seed, trial counts, time limit, folds, strategies and metrics are
those of A1.1, and A1.9 (the 8.5-hour checkpoint) is unchanged. Every Stage B search keeps an
append-only journal of its finished trials (`fraudguard.models.journal`); the procedure, the
journal format and the limits are in `docs/methodology/stage_b_resume.md`.

1. *Reuse only when identical:* a run continues a journal only when asked to (`--resume`) and
   only if the fingerprint recorded in the journal equals the current one exactly: git commit,
   source files, configuration files, lockfile, processed data, development folds, the
   search's settings and budget, sampler and seed, Python and library versions, platform and
   the Stage B shortlist. Any difference refuses the resume; nothing is reused.
2. *Replay with verification:* each journaled trial must have been allowed to start by the
   budget rule, and the seeded sampler, asked again, must propose exactly the recorded
   parameters and reach exactly the recorded random-number state before the recorded outcome
   is told to it. Each line carries its own digest and the previous line's digest; a damaged,
   edited, missing or reordered line refuses the resume.
3. *Unfinished trials:* a trial that had not finished when the run stopped is never reused: its
   trial number receives the same proposal again and runs from scratch on both folds. A last
   line cut off in writing counts as unfinished; its bytes are kept beside the journal.
4. *Search time:* a continued search counts on from the elapsed time recorded when its last
   finished trial ended; the time of an unfinished attempt and of the interruption is not
   counted. The budget (25 completed trials or 45 minutes, at least 10 trials) is unchanged.
5. *Failures and memory stops:* a failed trial stops the search; the search continues past it
   only with the owner's explicit approval (A1.14). A trial stopped by the memory watchdog is
   run again, with the same number and the same settings, only with the owner's explicit
   approval (`--rerun-memory-aborted`), which the journal records.
6. *Refusal:* every journal is checked before anything is written or trained; a failed check
   stops the run (stop and ask) and leaves every file as it was. Journals are never deleted or
   overwritten; starting over means moving them away.

**A1.13 Code check before and after every Stage B trial (procedural, the owner's request
before Stage B, 2026-12-22).** No method changes. Stage B starts only from committed code
(A1.11, item 5). In addition, immediately before each trial starts and immediately after it
ends, the run checks that HEAD is still the commit the run started from and that `src`,
`configs`, `pyproject.toml`, `uv.lock` and `dvc.yaml` have no staged, unstaged or untracked
changes; stage outputs do not count. If either check fails, the search stops at once (stop and
ask): the trials already recorded stay in the journal, and the trial that was running is not
recorded, so a search never holds trials from two versions of the code. A resume is possible
only from the original commit (A1.12, item 1); with other code the search starts over. A change
that is made and undone between two checks cannot be detected.

**A1.14 Failed trials: stop and ask (the owner's decision of 2026-12-22, before Stage B,
replacing the stop after three consecutive failures in decision 69).** A trial that fails for
any reason other than memory (a memory stop follows A1.8 and A1.12) is handled as follows:

1. It is recorded in the journal with its error and is not counted as a completed trial. It
   is discarded: never scored and never a candidate for the best trial.
2. Stage B stops at once with exit code 3 (stop and ask). No further trial starts.
3. The search continues only with the owner's explicit approval (`--resume
   --continue-after-failure`), which the journal records with the failed trial's number. A
   resume without it is refused. One approval covers one failed trial: a later failure stops
   the search again.
4. When it continues, the search goes on with the sampler's next proposal, in the order the
   journal replays (the failed trial told to the sampler as failed, as in the original run).
   The failed trial is never repeated and no parameter is changed.
5. The search time accumulates across the stop: the failed trial's time counts, the time
   between the stop and the approval does not (A1.12, item 4).
6. The budget is unchanged and counts completed trials only: no new trial after 25 completed
   trials or 45 minutes, and at least 10 completed trials (the time limit is extended if
   needed). A failure therefore adds an attempt; it never replaces a completed trial. Because
   Optuna's TPE counts completed trials for its 10 random starting proposals, a failure among
   the first 10 trials lengthens the random phase by one proposal.

### 10.2 Amendment A2 (2026-12-24)

Recorded after Stage C and before any unlock of months 6-7. FraudGuard is a portfolio project,
and the owner approved a shorter roadmap (R1-R5, decision 103). This amendment drops work that
does not affect the validity of the final evaluation.

**What was known when it was written:** the results of Stage B, Stage C and the notebook baseline
on month 5. No item changes the splits, the primary metric, the candidates, the selection rule, the
champion, the calibration method or anything that is fitted.

**A2.1 No nested cross-fitting (replaces that part of A1.3).** Five-fold stratified
cross-fitting of the Platt calibrator on month 5 stays, and the capacity price `lambda` is still
fitted only on the resulting out-of-fold probabilities. The additional nested loop, which would
have estimated the whole calibrate-then-fit procedure on month 5, is dropped.

- *What is lost:* month-5 policy figures (review and decline shares, fraud captured, policy
  false-positive rate, simulated cost) come from the same out-of-fold probabilities that `lambda`
  was fitted on, so they can be slightly optimistic.
- *Label:* every month-5 threshold and policy result is a "development estimate", never an
  estimate of independent performance. Months 6-7 remain the only independent evaluation.

**A2.2 The controlled leakage diagnostic is not run (replaces that part of A1.7).** D1, D2 and
D3 are dropped. The documented audit and the notebook baseline explain the original project's
problem. Its settings stay in `configs/training.yaml` because the timing pilot's budget reads them.

**A2.3 Models evaluated on months 6-7 (replaces rungs 2-4 of A1.7).** The single unlock
evaluates exactly two models: the champion and the notebook baseline (rung 2). The other
finalists, including the tuned S1 pipelines (rung 3), are not evaluated on months 6-7.

**A2.4 Label of the notebook baseline.** Wherever it appears it is called a **"historical
baseline with known selection leakage"**. It is retrained on months 0-4 only, but its CatBoost
parameters were chosen on data that included month 5, and its 0.073 threshold on data from months
6-7. Retraining cannot remove that. It is therefore never presented as a fully equal comparison;
recall at 5% FPR is the main comparison because it does not use the 0.073 threshold.

**A2.5 Frozen package and use of the final results (adds to section 3.3 and A1.8).** The manifest
covers everything needed to reproduce the evaluation and to run the application: the champion's
and the baseline's pipelines, the calibrator, the thresholds and policy, the scenario table, the
configuration, the dependencies (`uv.lock`) and the provenance. A copy of the manifest is
committed under `reports/`, because `artifacts/` is git-ignored. Once the results on months 6-7
are known, no model, calibrator, threshold or policy is tuned or changed because of them.

**A2.6 Pyomo is not used (ends the deferral in A1.4).** With a single capacity limit the closed
form and the one-dimensional search are exact (section 8.4).

## References

- Jesus, S., Pombal, J., Alves, D., Cruz, A. F., Saleiro, P., Ribeiro, R. P., Gama, J., and
  Bizarro, P. (2022). *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML
  Evaluation.* NeurIPS 2022 Datasets and Benchmarks Track. https://arxiv.org/abs/2211.13358
- BAF Dataset Suite Datasheet: https://github.com/feedzai/bank-account-fraud
