# Legacy environment

A separate, pinned Python 3.11 environment for re-running the original notebook
(`2_Notebook/credit-fraud-analytics.ipynb`) exactly as written. It is not used by the
`fraudguard` package.

**Why a separate environment:** the notebook relies on library behaviour that newer versions
changed. For example, `BalancedBaggingClassifier(base_estimator=...)` no longer exists in
imbalanced-learn 0.12 or later, and newer scikit-learn changes `AdaBoostClassifier` defaults.
The notebook's own first cell pins scikit-learn 1.3.2 and imbalanced-learn 0.11.0.

**What cannot be pinned exactly:** the original run used a Kaggle image whose exact library
versions are not recorded. CatBoost, LightGBM, XGBoost and Pyomo use versions compatible with the
pins above, so small numeric differences are possible. The reproduction report lists every
difference.

## Usage (from the repository root)

> **This trains models on the real dataset; run it again only with the project owner's approval.**
> The third command runs the whole original notebook, which by design uses all months, including
> the test months 6-7. The fourth command overwrites the committed report. The reproduction is
> already done; to see its results, read the
> [reproduction report](../../reports/legacy/reproduction_report.md) instead. Its results never
> feed a decision in the new pipeline
> ([evaluation protocol](../../docs/methodology/evaluation_protocol.md), section 3.2).

```shell
uv sync --project envs/legacy
uv run --project envs/legacy python -m ipykernel install --prefix envs/legacy/.venv --name fraudguard-legacy
uv run --project envs/legacy python scripts/legacy/reproduce_notebook.py
uv run python scripts/legacy/compare_outputs.py
```

The first script copies the notebook to `artifacts/legacy/`, changes only the data path in the
copy, executes it and records the environment. The original notebook is never modified; its
SHA-256 is checked before and after the run. The second script writes
`reports/legacy/reproduction_report.md`.

## Notes from the first run (2026-12-21)

- Runtime: 12.4 minutes on an 8-core laptop CPU.
- LightGBM is pinned below 4.7. LightGBM 4.7.0 crashed with a native access violation under
  NumPy 1.26 in this environment.
- On Windows, joblib's resource tracker may print `KeyError` tracebacks about
  `joblib_memmapping_folder_...` when the kernel shuts down. They appear after the notebook has
  finished and do not affect the results.
- CatBoost writes training logs to `artifacts/legacy/catboost_info/` (git-ignored).
