"""Leakage and validity checks on the features (Phase 2 plan, section 3.3; milestone M2).

Label-based checks use the training months 0-4 only. Two checks also cover month 5, as the plan
specifies, and read its feature columns only (never its labels): exact duplicates within months
0-5, and invalid missing-value codes. The results are descriptive; a check that fails is
reported to the owner, and nothing about the features is changed automatically.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from fraudguard.config import load_project
from fraudguard.data.lean import to_lean_dtypes
from fraudguard.data.missing import invalid_codes
from fraudguard.data.splits import load_development_frame
from fraudguard.features.pipeline import categorical_columns, feature_columns
from fraudguard.training_config import load_training_config

REPORT_JSON = Path("reports/data/feature_checks.json")
REPORT_MD = Path("reports/data/feature_checks.md")
AUC_LIMIT = 0.8
FOLD_SAFETY_TESTS = (
    "tests/unit/test_pipeline.py: every preprocessor's fitted state depends on fit rows only",
    "tests/unit/test_pipeline.py: unseen categories are treated as missing",
    "tests/unit/test_sampling.py: the Stage A sampler never draws evaluation-month rows",
)


def single_feature_auc(
    features: pd.DataFrame, labels: np.ndarray, categorical: list[str]
) -> pd.DataFrame:
    """ROC-AUC of each feature on its own; strength = max(AUC, 1 - AUC).

    Numeric features are scored by their value. A categorical feature is scored by its
    category's fraud rate in the same rows, an in-sample (slightly optimistic) screen.
    """
    rows = []
    for name in features.columns:
        values = features[name]
        if name in categorical:
            rates = pd.Series(labels, index=values.index).groupby(values, observed=True).mean()
            score = values.map(rates).astype("float64").to_numpy()
        else:
            score = values.to_numpy(dtype="float64")
        if np.isnan(score).any() or np.unique(score).size < 2:
            auc = 0.5
        else:
            auc = float(roc_auc_score(labels, score))
        rows.append(
            {
                "feature": name,
                "kind": "categorical" if name in categorical else "numeric",
                "auc": auc,
                "strength": max(auc, 1 - auc),
                "higher_means_more_fraud": auc >= 0.5,
            }
        )
    table = pd.DataFrame(rows).sort_values("strength", ascending=False, ignore_index=True)
    table["above_limit"] = table["strength"] > AUC_LIMIT
    return table


def duplicate_summary(
    training: pd.DataFrame, validation: pd.DataFrame, training_labels: np.ndarray
) -> dict[str, int]:
    """Exact duplicate feature vectors within training, within month 5, and across the two.

    Candidates come from 64-bit row hashes and are then confirmed by comparing the values, so a
    hash collision cannot be counted.
    """
    summary = {
        "training_rows_duplicated": 0,
        "training_label_conflicts": 0,
        "validation_rows_duplicated": 0,
        "validation_rows_also_in_training": 0,
    }
    combined = pd.concat([training, validation], ignore_index=True)
    is_training = np.r_[np.ones(len(training), bool), np.zeros(len(validation), bool)]
    labels = np.r_[np.asarray(training_labels, dtype=np.int64), np.zeros(len(validation), np.int64)]
    hashes = pd.util.hash_pandas_object(combined, index=False).to_numpy()
    _, inverse, counts = np.unique(hashes, return_inverse=True, return_counts=True)
    candidates = np.flatnonzero(counts[inverse] > 1)
    if candidates.size == 0:
        return summary
    # Exact grouping of the candidate rows by their values.
    subset = combined.iloc[candidates]
    group = (
        subset.groupby(list(subset.columns), observed=True, dropna=False, sort=False)
        .ngroup()
        .to_numpy()
    )
    in_training = is_training[candidates]
    n_groups = int(group.max()) + 1
    training_count = np.bincount(group, weights=in_training, minlength=n_groups)
    validation_count = np.bincount(group, weights=~in_training, minlength=n_groups)
    fraud_count = np.bincount(group, weights=labels[candidates] * in_training, minlength=n_groups)
    conflicting = (training_count > 1) & (fraud_count > 0) & (fraud_count < training_count)
    summary["training_rows_duplicated"] = int((in_training & (training_count[group] > 1)).sum())
    summary["training_label_conflicts"] = int(training_count[conflicting].sum())
    summary["validation_rows_duplicated"] = int(
        (~in_training & (validation_count[group] > 1)).sum()
    )
    summary["validation_rows_also_in_training"] = int(
        (~in_training & (training_count[group] > 0)).sum()
    )
    return summary


def compute_feature_checks(root: str) -> dict[str, Any]:
    """Child-process entry point: every check, as a JSON-ready report."""
    project = load_project(Path(root))
    config = load_training_config(project)
    columns = feature_columns(project, config)
    categorical = categorical_columns(project, columns)
    target = project.features.target.name
    splits = project.data.splits

    training = load_development_frame(project, months=splits.train_months)
    training_lean = to_lean_dtypes(training, project.features)
    labels = training_lean[target].to_numpy(dtype=np.int8)
    # Month 5: feature columns only. Its labels are not read.
    validation = load_development_frame(
        project,
        months=splits.validation_months,
        columns=[name for name in project.features.names if name != target],
    )
    if target in validation.columns:
        raise RuntimeError("month-5 labels were read by the feature checks")
    validation_lean = to_lean_dtypes(validation, project.features)

    dropped = {}
    for name in config.data.dropped_features:
        values = training[name].unique()
        dropped[name] = {"distinct_values_in_training": sorted(map(float, values))[:5]}
    constant = [name for name in columns if training_lean[name].nunique(dropna=False) <= 1]
    auc = single_feature_auc(training_lean[columns], labels, categorical)
    invalid = {
        "training": invalid_codes(training, project.features),
        "validation": invalid_codes(validation, project.features),
    }
    duplicates = duplicate_summary(training_lean[columns], validation_lean[columns], labels)
    return {
        "scope": {
            "label_based_checks": list(splits.train_months),
            "feature_only_checks": list(splits.train_months) + list(splits.validation_months),
            "month_5_labels_read": False,
        },
        "rows": {"training": len(training), "validation": len(validation)},
        "features": columns,
        "excluded_columns": list(config.data.excluded_columns),
        "dropped_features": dropped,
        "constant_features": constant,
        "auc_limit": AUC_LIMIT,
        "single_feature_auc": auc.to_dict(orient="records"),
        "invalid_missing_codes": invalid,
        "duplicates": duplicates,
        "fold_safety_tests": list(FOLD_SAFETY_TESTS),
    }


def screening_statement(report: dict[str, Any]) -> str:
    """What the single-feature screen does and does not show (wording set by the owner)."""
    top = report["single_feature_auc"][0]
    flagged = [row["feature"] for row in report["single_feature_auc"] if row["above_limit"]]
    if flagged:
        return (
            f"The single-feature leakage screening flagged {', '.join(flagged)} for "
            f"investigation (ROC-AUC above {report['auc_limit']:g}). This screen does not rule "
            "out multivariate or pipeline-related leakage either."
        )
    return (
        "The single-feature leakage screening did not identify an obvious leakage signal. The "
        f"highest individual feature AUC was {top['strength']:.3f} ({top['feature']}). This does "
        "not rule out multivariate or pipeline-related leakage."
    )


def render_feature_checks(report: dict[str, Any]) -> str:
    """The Markdown report."""
    flagged = [row for row in report["single_feature_auc"] if row["above_limit"]]
    invalid_total = sum(sum(v.values()) for v in report["invalid_missing_codes"].values())
    dup = report["duplicates"]
    lines = [
        "# Feature validity checks (Phase 2, milestone M2)",
        "",
        "Generated by `python -m fraudguard data checks`. Aggregate results only. Label-based "
        "checks use the training months 0-4; the duplicate and missing-code checks also cover "
        "month 5, using its feature columns only (no month-5 labels are read). Months 6-7 are "
        "not read. Descriptive: nothing here changes the pre-registered features.",
        "",
        "## Summary",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| Features used by the models | {len(report['features'])} |",
        f"| `month` excluded as a feature | {'yes' if 'month' not in report['features'] else 'NO'} |",
    ]
    for name, info in report["dropped_features"].items():
        values = info["distinct_values_in_training"]
        lines.append(
            f"| `{name}` dropped (distinct values in training: {', '.join(f'{v:g}' for v in values)}) "
            f"| {'constant, as expected' if len(values) == 1 else 'NOT constant: review'} |"
        )
    lines += [
        f"| Other constant features in training | {', '.join(report['constant_features']) or 'none'} |",
        f"| Features with single-feature ROC-AUC above {report['auc_limit']:g} | "
        f"{', '.join(r['feature'] for r in flagged) or 'none'} |",
        f"| Invalid missing-value codes (months 0-5) | {invalid_total} |",
        f"| Duplicate feature vectors within training | {dup['training_rows_duplicated']:,} rows "
        f"({dup['training_label_conflicts']:,} with conflicting labels) |",
        f"| Duplicate feature vectors within month 5 | {dup['validation_rows_duplicated']:,} rows |",
        f"| Month-5 rows identical to a training row | {dup['validation_rows_also_in_training']:,} |",
        "",
        screening_statement(report),
        "",
        "## Single-feature ROC-AUC (training months 0-4)",
        "",
        "Each feature on its own, on raw values (missing codes included). Strength = max(AUC, "
        "1 - AUC); categorical features are scored by their category's fraud rate in the same "
        f"rows (in-sample, slightly optimistic). Limit for investigation: {report['auc_limit']:g}.",
        "",
        "| Feature | Kind | AUC | Strength | Direction |",
        "|---|---|---:|---:|---|",
    ]
    for row in report["single_feature_auc"]:
        direction = (
            "higher = more fraud" if row["higher_means_more_fraud"] else "lower = more fraud"
        )
        if row["kind"] == "categorical":
            direction = "by category"
        lines.append(
            f"| `{row['feature']}` | {row['kind']} | {row['auc']:.3f} | {row['strength']:.3f} | "
            f"{direction} |"
        )
    lines += [
        "",
        "## Invalid missing-value codes",
        "",
        "A negative value other than the documented code (for example -2 where the code is -1) "
        "is left unchanged by the mapping and counted here.",
        "",
        "| Column | Months 0-4 | Month 5 |",
        "|---|---:|---:|",
    ]
    for name, count in report["invalid_missing_codes"]["training"].items():
        lines.append(
            f"| `{name}` | {count} | {report['invalid_missing_codes']['validation'][name]} |"
        )
    lines += [
        "",
        "## Fold safety",
        "",
        "Every fitted preprocessing step lives inside the fold pipeline. Tests that prove it:",
        "",
        *[f"- {item}" for item in report["fold_safety_tests"]],
        "",
    ]
    return "\n".join(lines)
