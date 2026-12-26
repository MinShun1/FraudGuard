"""Month-5 shift diagnostics (Phase 2 plan, section 3.3; milestone M2). Descriptive only.

The protocol forbids feature or preprocessing decisions based on month 5. These diagnostics only
describe how month 5 differs from the training months; a serious finding goes to the owner as a
protocol amendment before the test unlock, never directly into the pipeline. For context, every
measure is also computed for month 4 against months 0-3 (training months only), which shows how
large an ordinary month-to-month change is.

Measures:

- PSI per feature: numeric features in 10 quantile bins of the reference period, with missing
  values in their own bin; categorical features by category.
- Separability: a classifier trained to tell the later period from the reference period;
  5-fold cross-validated ROC-AUC on a balanced sample (0.5 means indistinguishable).
- Missing-value codes by month: share of rows with the code, and the fraud rate with and
  without it. This is the only part that reads month-5 labels.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudguard.config import Project, load_project
from fraudguard.data.lean import to_lean_dtypes
from fraudguard.data.missing import missing_mask
from fraudguard.data.splits import load_development_frame
from fraudguard.features.pipeline import categorical_columns, feature_columns
from fraudguard.training_config import TrainingConfig, load_training_config

REPORT_JSON = Path("reports/data/month5_shift.json")
REPORT_MD = Path("reports/data/month5_shift.md")
PSI_BINS = 10
PSI_FLOOR = 1e-4  # share given to an empty bin, so the logarithm stays finite
PSI_BANDS: tuple[tuple[float, str], ...] = (
    (0.1, "stable"),
    (0.25, "moderate"),
    (math.inf, "large"),
)
SEPARABILITY_FOLDS = 5
SEPARABILITY_PARAMS = {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 31}


def psi_band(value: float) -> str:
    """Conventional reading of a PSI value: below 0.1 stable, below 0.25 moderate, else large."""
    return next(label for limit, label in PSI_BANDS if value < limit)


def _psi_from_counts(reference: np.ndarray, target: np.ndarray) -> float:
    expected = np.maximum(reference / reference.sum(), PSI_FLOOR)
    actual = np.maximum(target / target.sum(), PSI_FLOOR)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_numeric(reference: np.ndarray, target: np.ndarray, bins: int = PSI_BINS) -> float:
    """PSI of a numeric feature: quantile bins of ``reference``, plus one bin for NaN."""
    reference = np.asarray(reference, dtype="float64")
    target = np.asarray(target, dtype="float64")
    observed = reference[~np.isnan(reference)]
    if observed.size == 0:
        edges = np.array([])
    else:
        edges = np.unique(np.quantile(observed, np.linspace(0, 1, bins + 1)[1:-1]))
    missing_bin = len(edges) + 1

    def counts(values: np.ndarray) -> np.ndarray:
        index = np.where(np.isnan(values), missing_bin, np.searchsorted(edges, values, "right"))
        return np.bincount(index.astype(np.int64), minlength=missing_bin + 1).astype("float64")

    return _psi_from_counts(counts(reference), counts(target))


def psi_categorical(reference: pd.Series, target: pd.Series) -> float:
    """PSI of a categorical feature: one bin per category, plus one for missing."""
    levels = pd.Index(reference.dropna().unique()).union(pd.Index(target.dropna().unique()))
    ref = reference.value_counts(dropna=True).reindex(levels, fill_value=0).to_numpy("float64")
    tgt = target.value_counts(dropna=True).reindex(levels, fill_value=0).to_numpy("float64")
    ref = np.append(ref, reference.isna().sum())
    tgt = np.append(tgt, target.isna().sum())
    return _psi_from_counts(ref, tgt)


def psi_table(
    reference: pd.DataFrame, target: pd.DataFrame, categorical: list[str]
) -> list[dict[str, Any]]:
    """PSI of every column of ``reference`` against ``target``, largest first."""
    rows = []
    for name in reference.columns:
        if name in categorical:
            value = psi_categorical(reference[name], target[name])
        else:
            value = psi_numeric(reference[name].to_numpy(), target[name].to_numpy())
        rows.append({"feature": name, "psi": value, "band": psi_band(value)})
    return sorted(rows, key=lambda row: row["psi"], reverse=True)


def separability(
    reference: pd.DataFrame,
    target: pd.DataFrame,
    *,
    seed: int,
    threads: int,
    folds: int = SEPARABILITY_FOLDS,
) -> dict[str, Any]:
    """Cross-validated ROC-AUC of a classifier telling ``target`` rows from ``reference`` rows.

    Both periods are sampled to the same size (the smaller one's), so 0.5 means the periods are
    indistinguishable. Feature importance is the mean share of split gain over the folds.
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    from fraudguard.models.families import build_estimator, predict_scores, threads_only

    rng = np.random.default_rng(seed)
    size = min(len(reference), len(target))
    ref = reference.iloc[np.sort(rng.choice(len(reference), size, replace=False))]
    tgt = target.iloc[np.sort(rng.choice(len(target), size, replace=False))]
    features = pd.concat([ref, tgt], ignore_index=True)
    labels = np.r_[np.zeros(size, np.int8), np.ones(size, np.int8)]
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    aucs, gains = [], np.zeros(features.shape[1])
    with threads_only(threads):
        for fit_rows, eval_rows in splitter.split(features, labels):
            model = build_estimator("lightgbm", SEPARABILITY_PARAMS, seed=seed, threads=threads)
            model.set_params(importance_type="gain")
            model.fit(features.iloc[fit_rows], labels[fit_rows])
            scores = predict_scores("lightgbm", model, features.iloc[eval_rows])
            aucs.append(float(roc_auc_score(labels[eval_rows], scores)))
            gain = model.feature_importances_.astype("float64")
            gains += gain / gain.sum() if gain.sum() > 0 else gain
    gains /= folds
    order = np.argsort(-gains)
    return {
        "rows_per_period": size,
        "fold_auc": aucs,
        "mean_auc": float(np.mean(aucs)),
        "top_features": [
            {"feature": features.columns[i], "gain_share": float(gains[i])} for i in order[:10]
        ],
    }


def medians_by_month(
    frame: pd.DataFrame, columns: list[str], time_column: str
) -> dict[str, dict[str, float]]:
    """Median of each column per month (keys are month numbers as strings, for JSON)."""
    grouped = frame.groupby(time_column, sort=True)
    return {
        name: {str(int(month)): float(value) for month, value in grouped[name].median().items()}
        for name in columns
    }


def missingness_by_month(frame: pd.DataFrame, project: Project) -> list[dict[str, Any]]:
    """Per coded column and month: share with the code, fraud rate with and without it."""
    time_column, target = project.features.time.name, project.features.target.name
    mask = missing_mask(frame, project.features)
    rows = []
    for name in mask.columns:
        for month, group in frame.groupby(time_column, sort=True):
            coded = mask.loc[group.index, name]
            labels = group[target]
            rows.append(
                {
                    "column": name,
                    "month": int(month),
                    "rows": len(group),
                    "coded_share": float(coded.mean()),
                    "fraud_rate_coded": float(labels[coded].mean()) if coded.any() else None,
                    "fraud_rate_not_coded": float(labels[~coded].mean())
                    if (~coded).any()
                    else None,
                }
            )
    return rows


def compute_shift_report(root: str) -> dict[str, Any]:
    """Child-process entry point: every shift measure, as a JSON-ready report."""
    project = load_project(Path(root))
    config: TrainingConfig = load_training_config(project)
    columns = feature_columns(project, config)
    categorical = categorical_columns(project, columns)
    time_column = project.features.time.name
    splits = project.data.splits
    raw = load_development_frame(project)  # months 0-5 only
    lean = to_lean_dtypes(raw, project.features, map_missing=True)
    month = lean[time_column].to_numpy()
    train_months = list(splits.train_months)
    later = list(splits.validation_months)
    comparisons = {
        "month_5_vs_months_0_4": (np.isin(month, train_months), np.isin(month, later)),
        "month_4_vs_months_0_3": (np.isin(month, train_months[:-1]), month == train_months[-1]),
    }
    results: dict[str, Any] = {}
    for name, (reference_rows, target_rows) in comparisons.items():
        reference = lean.loc[reference_rows, columns]
        target = lean.loc[target_rows, columns]
        results[name] = {
            "reference_rows": int(reference_rows.sum()),
            "target_rows": int(target_rows.sum()),
            "psi": psi_table(reference, target, categorical),
            "separability": separability(
                reference, target, seed=config.seed, threads=config.threads
            ),
        }
    most_shifted = [
        row["feature"]
        for row in results["month_5_vs_months_0_4"]["psi"]
        if row["feature"] not in categorical
    ][:3]
    return {
        "scope": {
            "months_loaded": sorted({int(m) for m in np.unique(month)}),
            "month_5_labels_used_for": "the missing-value table only (descriptive)",
            "decisions_based_on_this_report": "none (protocol: an amendment is the only route)",
        },
        "psi_bins": PSI_BINS,
        "separability_model": {"type": "lightgbm", **SEPARABILITY_PARAMS},
        "comparisons": results,
        "medians_by_month": medians_by_month(lean, most_shifted, time_column),
        "missingness_by_month": missingness_by_month(raw, project),
    }


def render_shift_report(report: dict[str, Any]) -> str:
    """The Markdown report."""
    main = report["comparisons"]["month_5_vs_months_0_4"]
    context = report["comparisons"]["month_4_vs_months_0_3"]
    context_psi = {row["feature"]: row for row in context["psi"]}
    lines = [
        "# Month-5 shift diagnostics (Phase 2, milestone M2)",
        "",
        "Generated by `python -m fraudguard data shift`. **Descriptive only:** the protocol "
        "forbids feature or preprocessing decisions based on month 5, and nothing in the "
        "pipeline reads this report. A serious finding would go to the owner as a protocol "
        "amendment before the test unlock. Months loaded: "
        f"{report['scope']['months_loaded']}; months 6-7 are not read. Month-5 labels are used "
        "only in the missing-value table. For context, each measure is repeated for month 4 "
        "against months 0-3, an ordinary step within the training months.",
        "",
        "## How separable is month 5?",
        "",
        "A LightGBM classifier (200 trees) tries to tell the later period from the reference "
        "period on a balanced sample; 5-fold cross-validated ROC-AUC (0.5 = indistinguishable).",
        "",
        "| Comparison | Rows per period | Mean ROC-AUC | Fold range |",
        "|---|---:|---:|---|",
    ]
    for label, result in (
        ("Month 5 vs months 0-4", main),
        ("Month 4 vs months 0-3 (context)", context),
    ):
        sep = result["separability"]
        lines.append(
            f"| {label} | {sep['rows_per_period']:,} | {sep['mean_auc']:.3f} | "
            f"{min(sep['fold_auc']):.3f}-{max(sep['fold_auc']):.3f} |"
        )
    lines += [
        "",
        "Features the month-5 classifier relies on most (share of split gain):",
        "",
        "| Feature | Gain share |",
        "|---|---:|",
        *[
            f"| `{row['feature']}` | {row['gain_share']:.1%} |"
            for row in main["separability"]["top_features"]
        ],
        "",
        "## PSI per feature",
        "",
        "Bands: below 0.1 stable, 0.1-0.25 moderate, 0.25 or more large. Missing values (codes "
        "mapped to NaN) form their own bin.",
        "",
        "| Feature | Month 5 vs 0-4 | Band | Month 4 vs 0-3 (context) | Band |",
        "|---|---:|---|---:|---|",
    ]
    for row in main["psi"]:
        ctx = context_psi[row["feature"]]
        lines.append(
            f"| `{row['feature']}` | {row['psi']:.4f} | {row['band']} | {ctx['psi']:.4f} | "
            f"{ctx['band']} |"
        )
    medians = report["medians_by_month"]
    months = sorted({month for values in medians.values() for month in values}, key=int)
    lines += [
        "",
        "## Median by month of the most-shifted numeric features",
        "",
        "Shows whether a shift is a steady trend through the training months (a time-dependent "
        "feature) or specific to month 5.",
        "",
        "| Feature | " + " | ".join(f"Month {m}" for m in months) + " |",
        "|---|" + "---:|" * len(months),
        *[
            f"| `{name}` | " + " | ".join(f"{values[m]:,.4g}" for m in months) + " |"
            for name, values in medians.items()
        ],
    ]
    lines += [
        "",
        "## Missing-value codes by month",
        "",
        "Share of rows with the code, and the fraud rate with and without it.",
        "",
        "| Column | Month | Coded share | Fraud rate, coded | Fraud rate, not coded |",
        "|---|---:|---:|---:|---:|",
    ]

    def rate(value: float | None) -> str:
        return "-" if value is None else f"{value:.2%}"

    for row in report["missingness_by_month"]:
        lines.append(
            f"| `{row['column']}` | {row['month']} | {row['coded_share']:.2%} | "
            f"{rate(row['fraud_rate_coded'])} | {rate(row['fraud_rate_not_coded'])} |"
        )
    lines.append("")
    return "\n".join(lines)
