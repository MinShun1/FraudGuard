"""Aggregate profile of the development months (0-5).

Only aggregate statistics are produced, so the report can be shared under the dataset
licence. The test months (6-7) contribute row counts only: their labels and feature values
are never returned to this code.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from fraudguard.config import Project
from fraudguard.data.missing import missing_mask
from fraudguard.data.splits import count_rows_by_month, load_development_frame

PROFILE_MARKDOWN = "data_profile.md"
PROFILE_JSON = "data_profile.json"


def _rate(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def build_profile(
    project: Project, development: pd.DataFrame, month_counts: Mapping[int, int]
) -> dict[str, Any]:
    """Compute the profile from development rows and per-month row counts."""
    specs = project.features
    splits = project.data.splits
    target, time = specs.target.name, specs.time.name

    allowed = set(splits.development_months)
    present = {int(month) for month in development[time].unique()}
    if not present <= allowed:
        raise ValueError(
            f"profile input contains months {sorted(present - allowed)} outside the "
            f"development months {sorted(allowed)}"
        )

    split_of = {month: name for name in ("train", "validation") for month in splits.months(name)}
    grouped = development.groupby(time)[target].agg(["size", "sum"])
    months = [
        {
            "month": int(month),
            "split": split_of[int(month)],
            "rows": int(row["size"]),
            "fraud": int(row["sum"]),
            "fraud_rate": _rate(row["sum"], row["size"]),
        }
        for month, row in grouped.iterrows()
    ]

    split_summary: dict[str, dict[str, Any]] = {}
    for name in ("train", "validation"):
        part = development[development[time].isin(splits.months(name))]
        split_summary[name] = {
            "months": list(splits.months(name)),
            "rows": len(part),
            "fraud": int(part[target].sum()),
            "fraud_rate": _rate(part[target].sum(), len(part)),
        }
    test_months = list(splits.test_months)
    split_summary["test"] = {
        "months": test_months,
        "rows": int(sum(month_counts.get(month, 0) for month in test_months)),
    }

    mask = missing_mask(development, specs)
    missing_by_month = {
        column: {
            int(month): float(rate)
            for month, rate in mask[column].groupby(development[time]).mean().items()
        }
        for column in mask.columns
    }

    numeric: dict[str, dict[str, Any]] = {}
    for spec in specs.of_kind("integer", "float"):
        values = development[spec.name]
        low, high = spec.range or (float("-inf"), float("inf"))
        quantiles = values.quantile([0.01, 0.5, 0.99])
        numeric[spec.name] = {
            "documented_range": [low, high],
            "min": float(values.min()),
            "p01": float(quantiles.loc[0.01]),
            "median": float(quantiles.loc[0.5]),
            "p99": float(quantiles.loc[0.99]),
            "max": float(values.max()),
            "n_outside_documented": int(((values < low) | (values > high)).sum()),
        }

    categorical = {
        spec.name: {
            category: float((development[spec.name] == category).mean())
            for category in spec.categories or ()
        }
        for spec in specs.of_kind("categorical")
    }
    binary = {spec.name: float(development[spec.name].mean()) for spec in specs.of_kind("binary")}
    constant = [
        spec.name for spec in specs.features if development[spec.name].nunique(dropna=False) <= 1
    ]

    fairness = project.data.fairness
    groups: dict[str, dict[str, Any]] = {}
    for name in ("train", "validation"):
        part = development[development[time].isin(splits.months(name))]
        older = part[fairness.attribute] >= fairness.threshold
        groups[name] = {
            label: {
                "share": _rate(selector.sum(), len(part)),
                "fraud_rate": _rate(part.loc[selector, target].sum(), selector.sum()),
            }
            for label, selector in (
                (f"{fairness.attribute} < {fairness.threshold:g}", ~older),
                (f"{fairness.attribute} >= {fairness.threshold:g}", older),
            )
        }

    return {
        "scope": "development months only; test months contribute row counts only",
        "splits": split_summary,
        "months": months,
        "missing_codes_by_month": missing_by_month,
        "numeric": numeric,
        "categorical_shares": categorical,
        "binary_share_of_ones": binary,
        "constant_columns": constant,
        "fairness_groups": groups,
    }


def _pct(value: float) -> str:
    return f"{value:.2%}"


def _num(value: float) -> str:
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.4g}"


def render_markdown(profile: Mapping[str, Any], project: Project) -> str:
    """Render the profile as a Markdown report."""
    specs = project.features
    lines = [
        "# Data profile: development months",
        "",
        "Generated by `python -m fraudguard data profile` from the validated dataset. "
        "Aggregate statistics only. The final test months contribute row counts only; "
        "their labels and feature values are not read.",
        "",
        "## Rows and fraud rate by split",
        "",
        "| Split | Months | Rows | Fraud | Fraud rate |",
        "|---|---|---:|---:|---:|",
    ]
    for name in ("train", "validation"):
        split = profile["splits"][name]
        months = ", ".join(str(month) for month in split["months"])
        lines.append(
            f"| {name} | {months} | {split['rows']:,} | {split['fraud']:,} "
            f"| {_pct(split['fraud_rate'])} |"
        )
    test = profile["splits"]["test"]
    test_months = ", ".join(str(month) for month in test["months"])
    lines += [
        f"| test | {test_months} | {test['rows']:,} | not read | not read |",
        "",
        "## Rows and fraud rate by month",
        "",
        "| Month | Split | Rows | Fraud | Fraud rate |",
        "|---:|---|---:|---:|---:|",
    ]
    for month in profile["months"]:
        lines.append(
            f"| {month['month']} | {month['split']} | {month['rows']:,} | {month['fraud']:,} "
            f"| {_pct(month['fraud_rate'])} |"
        )

    month_ids = [month["month"] for month in profile["months"]]
    lines += [
        "",
        "## Missing-value codes by month (share of rows)",
        "",
        "| Column | Code | " + " | ".join(f"Month {m}" for m in month_ids) + " |",
        "|---|---|" + "---:|" * len(month_ids),
    ]
    for column, rates in profile["missing_codes_by_month"].items():
        rule = specs.get(column).missing
        code = rule.describe() if rule else ""
        cells = " | ".join(_pct(rates.get(m, 0.0)) for m in month_ids)
        lines.append(f"| {column} | {code} | {cells} |")

    lines += [
        "",
        "## Numeric columns",
        "",
        "| Column | Documented range | Min | P01 | Median | P99 | Max | Outside documented range |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for column, stats in profile["numeric"].items():
        low, high = stats["documented_range"]
        lines.append(
            f"| {column} | {_num(low)} to {_num(high)} | {_num(stats['min'])} "
            f"| {_num(stats['p01'])} | {_num(stats['median'])} | {_num(stats['p99'])} "
            f"| {_num(stats['max'])} | {stats['n_outside_documented']:,} |"
        )

    lines += ["", "## Categorical columns (share of rows)", ""]
    for column, shares in profile["categorical_shares"].items():
        parts = ", ".join(f"{category} {_pct(share)}" for category, share in shares.items())
        lines.append(f"- **{column}**: {parts}")

    lines += ["", "## Binary columns (share of ones)", ""]
    for column, share in profile["binary_share_of_ones"].items():
        lines.append(f"- **{column}**: {_pct(share)}")

    constant = profile["constant_columns"]
    lines += [
        "",
        "## Constant columns",
        "",
        ", ".join(f"`{column}`" for column in constant) if constant else "None.",
        "",
        "## Fairness groups",
        "",
        "| Split | Group | Share of rows | Fraud rate |",
        "|---|---|---:|---:|",
    ]
    for split, groups in profile["fairness_groups"].items():
        for label, stats in groups.items():
            lines.append(
                f"| {split} | {label} | {_pct(stats['share'])} | {_pct(stats['fraud_rate'])} |"
            )
    return "\n".join(lines) + "\n"


def write_profile(project: Project, path: Path | None = None) -> tuple[Path, Path]:
    """Build the profile from the validated Parquet file and write Markdown and JSON."""
    development = load_development_frame(project, path)
    month_counts = count_rows_by_month(project, path)
    profile = build_profile(project, development, month_counts)
    out_dir = project.path(project.data.reports.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = out_dir / PROFILE_MARKDOWN
    json_path = out_dir / PROFILE_JSON
    # LF on every OS so DVC hashes of these outputs match across platforms.
    markdown_path.write_text(render_markdown(profile, project), encoding="utf-8", newline="\n")
    json_path.write_text(
        json.dumps(profile, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return markdown_path, json_path
