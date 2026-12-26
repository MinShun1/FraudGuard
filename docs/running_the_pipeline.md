# Running the pipeline

The app, the walkthrough notebook and the tests do not need any of this. The pipeline rebuilds the
results from the real dataset and takes several hours.

> **Do not run `dvc repro` without a stage name.** It re-runs every stage DVC considers changed.
> Naming a later stage is not enough either: DVC first re-runs the changed stages it depends on.
> In this project that repeats the data stages and starts training on the real dataset, Stage A
> included. `--single-item` limits a run to the stage you name; without a name it still goes
> through every stage.

## Prepare the data

Save `Base.csv` as `1_Data/raw/Base.csv` ([steps](../1_Data/README.md)), then run the `validate`
stage alone:

```shell
uv run dvc repro --single-item validate    # reads the whole dataset, checks it, writes two files
```

It reads the whole dataset into memory, all months and labels included, and checks its integrity
(protocol section 2). If every check passes, it writes `1_Data/processed/base_validated.parquet`
and `reports/data/validation_summary.json`, replacing earlier versions. It trains nothing.

## The stages

All stages have been run. Their results are in [`reports/`](../reports).

| Step (in order) | Stage in `dvc.yaml` | Real data used | Trains models |
|---|---|---|---|
| Data validation | `validate` | All months, for an integrity check | No |
| Data profile | `profile` | Months 0-5; row counts only for months 6-7 | No |
| Stage A sampling | `stage_a_sample` | Months 0-3, month and label columns only | No |
| Feature checks | `feature_checks` | Months 0-5; month 5 without labels | No |
| Diagnostic: month-5 shift | `month5_shift` | Months 0-5 | Yes: LightGBM, to tell months apart |
| Diagnostic: missing-value codes | `missing_codes` | Months 0-4 | Yes: LightGBM fraud models |
| Diagnostic: velocity features | `velocity_check` | Months 0-4 | Yes: LightGBM fraud models |
| Stage A: screening of ten model types | `stage_a` | Months 0-4 | Yes |
| Shortlist stability check | `stability_check` | Months 0-4 | Yes |
| Stage B: hyperparameter tuning | `stage_b` | Months 0-4 | Yes, for hours |
| Stage C: model selection | `stage_c` (frozen) | Months 0-4, scored on month 5 | Yes |
| Calibration, policy, explanations | `decision` (frozen) | Month 5 | Calibrator only |
| Final evaluation | `final_evaluation` (frozen) | Months 6-7, once | No |

Two steps run outside DVC: the notebook baseline (`scripts/notebook_baseline.py`, months 0-4, scored
on month 5) and the freeze of the final package (`python -m fraudguard decision freeze`).

## Rules

- **The final evaluation is finished.** The command refuses to run a second time. Another access to
  months 6-7 needs a documented amendment and the owner's approval (protocol section 3.3).
- **Training stages run one at a time** and stop when memory runs short. Read the
  [evaluation protocol](methodology/evaluation_protocol.md) (sections 1, 9 and 10) and the
  [Stage B procedure](methodology/stage_b_resume.md) before running any of them.
- **Two integration tests read the real dataset,** all months and labels included. They are left out
  of a normal test run; `uv run pytest -m data` opts in.
