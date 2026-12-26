"""The single final evaluation on months 6-7 (roadmap R3, gate G3; protocol sections 3 and 5).

Evaluates exactly two frozen models: the champion with its calibrator and decision policies, and
the notebook baseline (a historical baseline with known selection leakage). Nothing is fitted,
chosen or changed here, and nothing may be changed because of the results (amendment A2.5).

The order protects the one access: the frozen package is verified and loaded, and everything else
that could fail is read, before the test months are unlocked. The scores are then saved to
``artifacts/final/`` (local only, git-ignored), so later checks and charts need no second access.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudguard.config import Project, load_project
from fraudguard.data.diagnostics import _psi_from_counts, psi_band, psi_table
from fraudguard.data.splits import load_development_frame, load_test_frame
from fraudguard.decision import stage
from fraudguard.decision.package import BASELINE_DIR, DecisionPackage, load_decision_package
from fraudguard.decision.policy import REVIEW, approve_all, decide, outcomes, review_top_share
from fraudguard.evaluation.bootstrap import _classes, stratified_resample
from fraudguard.evaluation.calibration import reliability_table
from fraudguard.evaluation.metrics import (
    expected_flagged_share,
    pr_auc,
    rates_at_threshold,
    recall_at_fpr,
    roc_auc,
    top_share,
)
from fraudguard.freeze import verify_manifest
from fraudguard.models.artifacts import load_pipeline
from fraudguard.provenance import provenance
from fraudguard.training_config import load_training_config

REPORT_JSON = Path("reports/final/final_evaluation.json")
REPORT_MD = Path("reports/final/final_evaluation.md")
TABLE = Path("artifacts/final/evaluation_table.npz")
CHAMPION, BASELINE = "champion", "notebook_baseline"
BASELINE_LABEL = "historical baseline with known selection leakage"
METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "recall_at_fpr": lambda y, s: recall_at_fpr(y, s, 0.05).recall,
    "pr_auc": pr_auc,
    "roc_auc": roc_auc,
}
CURVE_FPR = (0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0)  # fmt: skip
SHARES = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5)
PROBABILITY_BINS = 200
WORKERS = 4


class FinalEvaluationError(RuntimeError):
    """The final evaluation refused to start; the test months were not opened."""


def _interval(values: np.ndarray) -> dict[str, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return {"low": float(low), "high": float(high)}


def bootstrap_models(
    labels: np.ndarray,
    scores: dict[str, np.ndarray],
    thresholds: dict[str, float],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Stratified 95% intervals for every model and for the champion's lead, from one loop.

    Uses the resamples of ``fraudguard.evaluation.bootstrap`` (same generator and order), so each
    interval equals ``metric_interval`` or ``paired_difference`` with the same seed. A metric
    finds its own threshold in each resample; the fixed thresholds stay fixed.
    """
    fraud, legitimate = _classes(labels)
    rng = np.random.default_rng(seed)

    def one(rows: np.ndarray) -> list[float]:
        y = labels[rows]
        values = []
        for name, s in scores.items():
            drawn = s[rows]
            values += [metric(y, drawn) for metric in METRICS.values()]
            flagged = drawn >= thresholds[name]
            values += [flagged[y == 1].mean(), flagged[y == 0].mean()]
        return values

    results: list[list[float]] = []
    with ThreadPoolExecutor(WORKERS) as pool:
        while len(results) < resamples:
            size = min(2 * WORKERS, resamples - len(results))
            batch = [stratified_resample(fraud, legitimate, rng) for _ in range(size)]
            results += pool.map(one, batch)
    keys = [*METRICS, "fixed_threshold_recall", "fixed_threshold_fpr"]
    table = np.array(results).reshape(resamples, len(scores), len(keys))
    names = list(scores)
    lead = table[:, names.index(CHAMPION)] - table[:, names.index(BASELINE)]
    return {
        "models": {
            name: {key: _interval(table[:, m, k]) for k, key in enumerate(keys)}
            for m, name in enumerate(names)
        },
        "lead": {key: _interval(lead[:, k]) for k, key in enumerate(METRICS)},
    }


def evaluate(
    package: DecisionPackage,
    development: dict[str, Any],
    baseline_report: dict[str, Any],
    *,
    labels: np.ndarray,
    months: np.ndarray,
    groups: np.ndarray,
    raw: dict[str, np.ndarray],
    max_fpr: float,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Every reported number, from labels and raw scores alone. Nothing is fitted."""
    if max_fpr != 0.05:
        raise FinalEvaluationError("the primary metric is recall at a 5% false-positive rate")
    thresholds = {name: float(package.comparison_thresholds[name]) for name in raw}
    intervals = bootstrap_models(labels, raw, thresholds, resamples=resamples, seed=seed)
    models = {}
    for name, scores in raw.items():
        best = recall_at_fpr(labels, scores, max_fpr)
        fixed = rates_at_threshold(labels, scores, thresholds[name])
        models[name] = {
            "recall_at_fpr": best.recall,
            "detected_fraud": round(best.recall * int(labels.sum())),
            "threshold": best.threshold,
            "achieved_fpr": best.fpr,
            "pr_auc": pr_auc(labels, scores),
            "roc_auc": roc_auc(labels, scores),
            "month_5_threshold": asdict(fixed)
            | {
                "flagged_share_identity": expected_flagged_share(
                    fixed.fpr, fixed.recall, float(labels.mean())
                )
            },
            "intervals": intervals["models"][name],
            "by_month": {
                str(month): {
                    "rows": int((months == month).sum()),
                    "fraud": int(labels[months == month].sum()),
                }
                | {
                    key: metric(labels[months == month], scores[months == month])
                    for key, metric in METRICS.items()
                }
                for month in np.unique(months).tolist()
            },
            "roc_curve": [
                {"fpr": limit, "recall": recall_at_fpr(labels, scores, limit).recall}
                for limit in CURVE_FPR
            ],
            "top_share": [
                {"share": share} | asdict(top_share(labels, scores, share)) for share in SHARES
            ],
        }
    models[BASELINE]["label"] = BASELINE_LABEL
    models[BASELINE]["notebook_thresholds"] = [
        asdict(rates_at_threshold(labels, raw[BASELINE], row["threshold"]))
        for row in baseline_report["notebook_thresholds"]
    ]

    probabilities = package.calibrator.probabilities(raw[CHAMPION])
    policies = {}
    for name, policy in package.policies.items():
        result = outcomes(labels, decide(probabilities, policy), policy.assumptions)
        policies[name] = result | {
            "review_from": policy.review_from,
            "decline_from": policy.decline_from,
            "review_capacity": policy.assumptions.review_capacity,
            "within_capacity": bool(result["review_share"] <= policy.assumptions.review_capacity),
            "simulated_cost_approve_all_per_1000": outcomes(
                labels, approve_all(labels), policy.assumptions
            )["simulated_cost_per_1000"],
        }
    headline = package.headline
    actions = decide(probabilities, headline)
    policies[stage.HEADLINE]["intervals"] = stage.policy_intervals(
        policies[stage.HEADLINE], headline.assumptions, resamples=resamples, seed=seed
    )
    policies[stage.HEADLINE]["review_share_by_month"] = {
        str(month): float((actions[months == month] == REVIEW).mean())
        for month in np.unique(months).tolist()
    }
    capacity = headline.assumptions.review_capacity
    simple = {
        "approve_all": approve_all(labels),
        "review_top_share": review_top_share(raw[CHAMPION], capacity),
    }
    month_5 = development["calibration"]["out_of_fold"]["reliability"]
    edges = np.array([row["lowest"] for row in month_5[1:]])
    now = np.bincount(np.searchsorted(edges, probabilities.values, "right"), minlength=len(month_5))
    score_psi = _psi_from_counts(np.array([row["rows"] for row in month_5], float), now * 1.0)
    return {
        "rows": len(labels),
        "fraud": int(labels.sum()),
        "fraud_rate": float(labels.mean()),
        "models": models,
        "champion_minus_baseline": {
            key: {"difference": models[CHAMPION][key] - models[BASELINE][key]}
            | intervals["lead"][key]
            for key in METRICS
        },
        "calibration": stage.calibration_diagnostics(labels, probabilities.values),
        "probability_bins": [
            asdict(row) for row in reliability_table(labels, probabilities.values, PROBABILITY_BINS)
        ],
        "policies": policies,
        "simple_baselines": {
            name: outcomes(labels, chosen, headline.assumptions) for name, chosen in simple.items()
        },
        "fairness": stage.fairness_report(
            labels,
            raw[CHAMPION],
            actions,
            groups,
            models[CHAMPION]["threshold"],
            resamples=resamples,
            seed=seed,
        ),
        "score_drift": {
            "reference": "month-5 out-of-fold probability deciles",
            "psi": score_psi,
            "band": psi_band(score_psi),
        },
        "development": {
            "recall_at_fpr": development["recall_at_fpr"],
            "baseline_recall_at_fpr": baseline_report["metrics"]["recall_at_fpr"],
            "calibration_error": development["calibration"]["out_of_fold"]["calibration_error"],
            "fraud_rate": development["fraud"] / development["rows"],
            "fpr_ratio": development["fairness"]["fpr_ratio"],
            "headline": {
                key: development["scenarios"][stage.HEADLINE][key] for key in stage.INTERVAL_KEYS
            },
        },
    }


def refuse_a_second_access(project: Project) -> None:
    """The evaluation runs once. Another run needs a documented amendment (protocol 3.3)."""
    for path in (project.data.test_lock.access_log_path, REPORT_JSON, TABLE):
        if project.path(path).exists():
            raise FinalEvaluationError(
                f"{Path(path).as_posix()} exists: the final evaluation has already been run. A second "
                "access needs a documented protocol amendment and the owner's approval."
            )


def compute_final(root: str, reason: str) -> dict[str, Any]:
    """Open months 6-7 once and evaluate the frozen package."""
    project = load_project(Path(root))
    refuse_a_second_access(project)
    manifest = verify_manifest(project)
    config = load_training_config(project)
    package = load_decision_package(project)
    baseline, _ = load_pipeline(project.path(BASELINE_DIR))
    development = json.loads(project.path(stage.REPORT_JSON).read_text("utf-8"))
    baseline_report = json.loads(project.path(stage.BASELINE).read_text("utf-8"))
    columns = package.pipeline.columns
    reference = package.pipeline.features(
        load_development_frame(
            project, months=list(project.data.splits.train_months), columns=columns
        )
    )
    project.path(TABLE).parent.mkdir(parents=True, exist_ok=True)

    frame = load_test_frame(project, reason=reason)  # the one logged access

    labels = frame[project.features.target.name].to_numpy(dtype=np.int64)
    months = frame[project.features.time.name].to_numpy(dtype=np.int64)
    ages = frame[project.data.fairness.attribute].to_numpy(dtype=np.int64)
    features = package.pipeline.features(frame)
    raw = {
        CHAMPION: np.asarray(package.pipeline.raw_scores(features), dtype=np.float64),
        BASELINE: np.asarray(baseline.raw_scores(baseline.features(frame)), dtype=np.float64),
    }
    np.savez_compressed(project.path(TABLE), labels=labels, months=months, ages=ages, **raw)
    categorical = [c for c in columns if isinstance(features[c].dtype, pd.CategoricalDtype)]
    feature_psi = psi_table(reference, features, categorical)
    del reference, features, frame

    bootstrap = config.metrics.bootstrap
    result = evaluate(
        package,
        development,
        baseline_report,
        labels=labels,
        months=months,
        groups=stage.age_groups(ages, project),
        raw=raw,
        max_fpr=config.metrics.max_fpr,
        resamples=bootstrap.resamples,
        seed=bootstrap.seed,
    )
    return {
        "label": "final evaluation on months 6-7, run once on the frozen package",
        "reason": reason,
        "champion": development["champion"],
        "policy_label": development["policy_label"],
        "currency": development["currency"],
        "months": sorted(set(months.tolist())),
        "manifest": {"git_commit": manifest["git_commit"], "created_utc": manifest["created_utc"]},
        "bootstrap": {"resamples": bootstrap.resamples, "seed": bootstrap.seed},
        "feature_drift": {"reference": "training months 0-4", "psi": feature_psi},
        "provenance": provenance(project),
    } | result


def _with_interval(value: float, interval: dict[str, float], kind: str = "number") -> str:
    if kind == "percent":
        return f"{value:.2%} [{interval['low']:.2%}, {interval['high']:.2%}]"
    if kind == "signed":
        return f"{value:+.4f} [{interval['low']:+.4f}, {interval['high']:+.4f}]"
    return f"{value:.4f} [{interval['low']:.4f}, {interval['high']:.4f}]"


def render_final(report: dict[str, Any]) -> str:
    champion, baseline = report["models"][CHAMPION], report["models"][BASELINE]
    before, lead = report["development"], report["champion_minus_baseline"]
    headline = report["policies"][stage.HEADLINE]
    calibration, fairness = report["calibration"], report["fairness"]
    money = report["currency"]
    metrics = (
        ("Recall at 5% FPR", "recall_at_fpr"),
        ("PR-AUC", "pr_auc"),
        ("ROC-AUC", "roc_auc"),
    )
    lines = [
        "# Final evaluation on months 6-7",
        "",
        f"Run once on the package frozen on {report['manifest']['created_utc'][:10]}: "
        f"{report['rows']:,} applications, {report['fraud']:,} fraud ({report['fraud_rate']:.2%}). "
        "These are the only independent performance estimates of the project. Nothing was tuned "
        "or changed because of them. Brackets show 95% bootstrap intervals.",
        "",
        "## Detection",
        "",
        "| Metric | Champion | Notebook baseline* | Champion minus baseline |",
        "|---|---|---|---|",
        *(
            f"| {title} | {_with_interval(champion[key], champion['intervals'][key])} | "
            f"{_with_interval(baseline[key], baseline['intervals'][key])} | "
            f"{_with_interval(lead[key]['difference'], lead[key], 'signed')} |"
            for title, key in metrics
        ),
        "",
        f"\\* {BASELINE_LABEL[0].upper()}{BASELINE_LABEL[1:]}: its CatBoost parameters were chosen "
        "with month 5 and its 0.073 threshold with months 6-7, so this is not an equal comparison.",
        "",
        f"The champion found {champion['detected_fraud']:,} of {report['fraud']:,} fraud cases at a "
        f"5% false-positive rate. On month 5 its recall was {before['recall_at_fpr']:.4f} (a "
        "development estimate).",
        "",
        "| Threshold fixed on month 5 | Recall | False-positive rate |",
        "|---|---|---|",
        *(
            f"| {title} | "
            + _with_interval(
                model["month_5_threshold"]["recall"],
                model["intervals"]["fixed_threshold_recall"],
                "percent",
            )
            + " | "
            + _with_interval(
                model["month_5_threshold"]["fpr"],
                model["intervals"]["fixed_threshold_fpr"],
                "percent",
            )
            + " |"
            for title, model in (("Champion", champion), ("Notebook baseline*", baseline))
        ),
        "",
        "| Notebook's own threshold (baseline, secondary) | Recall | False-positive rate | Precision | Applications flagged |",
        "|---:|---:|---:|---:|---:|",
        *(
            f"| {row['threshold']:g} | {row['recall']:.2%} | {row['fpr']:.2%} | "
            f"{row['precision']:.2%} | {row['flagged_share']:.2%} |"
            for row in baseline["notebook_thresholds"]
        ),
        "",
        "| Champion by month | Applications | Fraud | Recall at 5% FPR | PR-AUC | ROC-AUC |",
        "|---:|---:|---:|---:|---:|---:|",
        *(
            f"| {month} | {row['rows']:,} | {row['fraud']:,} | {row['recall_at_fpr']:.4f} | "
            f"{row['pr_auc']:.4f} | {row['roc_auc']:.4f} |"
            for month, row in champion["by_month"].items()
        ),
        "",
        "## Calibration",
        "",
        f"Mean predicted probability {calibration['mean_predicted']:.4f}, observed fraud rate "
        f"{calibration['fraud_rate']:.4f}. Calibration error {calibration['calibration_error']:.4f} "
        f"(month 5: {before['calibration_error']:.4f}), slope {calibration['slope']:.3f}, intercept "
        f"{calibration['intercept']:.3f}, Brier score {calibration['brier_score']:.5f}, log loss "
        f"{calibration['log_loss']:.5f}.",
        "",
        "| Bin | Applications | Mean predicted | Observed fraud rate |",
        "|---:|---:|---:|---:|",
        *(
            f"| {i} | {row['rows']:,} | {row['mean_probability']:.4f} | {row['fraud_rate']:.4f} |"
            for i, row in enumerate(calibration["reliability"], start=1)
        ),
        "",
        "## Decision policy",
        "",
        f"All costs: {report['policy_label']}. Thresholds were frozen on month 5.",
        "",
        "| Headline policy | Months 6-7 | Month 5 (development estimate) |",
        "|---|---|---:|",
    ]
    names = {
        "review_share": "Applications reviewed",
        "decline_share": "Applications declined",
        "fraud_flagged": "Fraud reviewed or declined",
        "fraud_caught": "Fraud caught (expected, reviews catch the share r)",
        "policy_fpr": "Legitimate applications reviewed or declined",
        "legitimate_declined": "Legitimate applications declined",
        "decline_precision": "Fraud among declined applications",
    }
    for key, name in names.items():
        if headline[key] is None:
            continue
        old = before["headline"][key]
        lines.append(
            f"| {name} | {_with_interval(headline[key], headline['intervals'][key], 'percent')} | "
            f"{'-' if old is None else f'{old:.2%}'} |"
        )
    cost = headline["intervals"]["simulated_cost_per_1000"]
    simple = report["simple_baselines"]
    lines += [
        f"| Simulated cost per 1,000 applications ({money}) | "
        f"{headline['simulated_cost_per_1000']:,.0f} [{cost['low']:,.0f}, {cost['high']:,.0f}] | "
        f"{before['headline']['simulated_cost_per_1000']:,.0f} |",
        "",
        f"Review capacity is {headline['review_capacity']:.0%}; the frozen policy sent "
        f"{headline['review_share']:.2%} to review, "
        + ("within" if headline["within_capacity"] else "**above**")
        + " the capacity.",
        "",
        f"| Simple baseline | Fraud caught | Simulated cost per 1,000 ({money}) |",
        "|---|---:|---:|",
        f"| Approve everything | {simple['approve_all']['fraud_caught']:.2%} | "
        f"{simple['approve_all']['simulated_cost_per_1000']:,.0f} |",
        f"| Review the highest scores up to the capacity | "
        f"{simple['review_top_share']['fraud_caught']:.2%} | "
        f"{simple['review_top_share']['simulated_cost_per_1000']:,.0f} |",
        "",
        f"| Scenario | Reviewed | Capacity | Declined | Fraud caught | Cost per 1,000 ({money}) | Approve everything |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *(
            f"| `{name}` | {row['review_share']:.2%} | {row['review_capacity']:.0%} | "
            f"{row['decline_share']:.2%} | {row['fraud_caught']:.2%} | "
            f"{row['simulated_cost_per_1000']:,.0f} | "
            f"{row['simulated_cost_approve_all_per_1000']:,.0f} |"
            for name, row in report["policies"].items()
        ),
        "",
        "Costs can be compared with approving everything within a row, not between rows.",
        "",
        "## Fairness by age group",
        "",
        "| Age | Applications | Fraud | FPR at the 5% FPR threshold | Recall | Legitimate reviewed | Legitimate declined |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *(
            f"| {row['group']} | {row['rows']:,} | {row['fraud']:,} | {row['fpr']:.2%} | "
            f"{row['recall']:.2%} | {policy['legitimate_reviewed']:.2%} | "
            f"{policy['legitimate_declined']:.2%} |"
            for row, policy in zip(fairness["at_5pct_fpr"], fairness["policy"], strict=True)
        ),
        "",
        f"FPR ratio (lower / higher; 1 means equal): "
        f"{_with_interval(fairness['fpr_ratio'], fairness['fpr_ratio_interval'])}; month 5: "
        f"{before['fpr_ratio']:.4f}. {fairness['note'].split('. ')[0]}.",
        "",
        "## Drift",
        "",
        f"Score PSI against month 5: {report['score_drift']['psi']:.4f} "
        f"({report['score_drift']['band']}). Feature PSI against the training months:",
        "",
        "| Feature | PSI | Reading |",
        "|---|---:|---|",
        *(
            f"| `{row['feature']}` | {row['psi']:.4f} | {row['band']} |"
            for row in report["feature_drift"]["psi"][:10]
        ),
    ]
    return "\n".join(lines) + "\n"
