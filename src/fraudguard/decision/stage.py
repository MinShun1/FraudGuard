"""Roadmap R2: calibrate the champion on month 5, fit the policies, describe the result.

Reads month 5 only. Everything reported here is a DEVELOPMENT ESTIMATE: month 5 also selected
the champion, and the policy figures use the same out-of-fold probabilities that fitted the
capacity price (protocol A2.1). Months 6-7 stay the only independent evaluation.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from fraudguard.config import Project, load_project
from fraudguard.data.splits import load_development_frame
from fraudguard.decision.calibrator import cross_fit, fit_calibrator
from fraudguard.decision.explain import explain, global_importance
from fraudguard.decision.policy import (
    DECLINE,
    REVIEW,
    Assumptions,
    Policy,
    approve_all,
    decide,
    fit_policy,
    outcomes,
    outcomes_from_counts,
    review_top_share,
)
from fraudguard.evaluation.calibration import (
    brier_score,
    calibration_error,
    calibration_slope_intercept,
    log_loss,
    logit,
    reliability_table,
)
from fraudguard.evaluation.fairness import age_groups, fpr_ratio, group_rates
from fraudguard.evaluation.metrics import recall_at_fpr, top_share
from fraudguard.models.artifacts import load_pipeline
from fraudguard.models.orchestration import MODELS_DIR
from fraudguard.provenance import provenance
from fraudguard.training_config import load_policy_config, load_training_config

LABEL = "development estimates on month 5, not independent performance"
PACKAGE_DIR = Path("artifacts/decision")
CALIBRATOR_FILE, POLICY_FILE = "calibrator.json", "policy.json"
SCENARIO_FILE = "scenario_table.json"
REPORT_JSON = Path("reports/decision/decision.json")
REPORT_MD = Path("reports/decision/decision.md")
SELECTION = Path("reports/models/selection.json")
BASELINE = Path("reports/models/notebook_baseline.json")
HEADLINE = "headline"
TOP_SHARES = (0.01, 0.02, 0.05, 0.10)
MAX_ADDITIVITY_ERROR = 1e-3  # log-odds; float32 rounding stays well below
INTERVAL_KEYS = (
    "review_share",
    "decline_share",
    "fraud_flagged",
    "fraud_caught",
    "policy_fpr",
    "legitimate_declined",
    "decline_precision",
    "simulated_cost_per_1000",
)


class DecisionStageError(RuntimeError):
    """A consistency check failed; nothing was written."""


def champion_directory(champion: str) -> Path:
    return MODELS_DIR / champion.replace("/", "_")


def _percentiles(values: np.ndarray) -> dict[str, float]:
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return {"low": float(low), "high": float(high)}


def policy_intervals(
    result: dict[str, Any], assumptions: Assumptions, *, resamples: int, seed: int
) -> dict[str, dict[str, float]]:
    """95% bootstrap intervals with the calibrator and thresholds held fixed.

    With fixed actions, resampling fraud and legitimate rows separately only changes how many
    fall under each action, so the counts are drawn directly (multinomial), which is the same
    stratified bootstrap.
    """
    rng = np.random.default_rng(seed)
    counts = result["counts"].values()
    draws = []
    for name in ("fraud", "legitimate"):
        observed = np.array([row[name] for row in counts])
        draws.append(rng.multinomial(observed.sum(), observed / observed.sum(), size=resamples))
    samples = [outcomes_from_counts(f, g, assumptions) for f, g in zip(*draws, strict=True)]
    return {
        key: _percentiles(np.array([sample[key] for sample in samples], dtype=np.float64))
        for key in INTERVAL_KEYS
        if result[key] is not None
    }


def calibration_diagnostics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    fit = calibration_slope_intercept(labels, probabilities)
    return {
        "mean_predicted": float(probabilities.mean()),
        "fraud_rate": float(labels.mean()),
        "brier_score": brier_score(labels, probabilities),
        "log_loss": log_loss(labels, probabilities),
        "calibration_error": calibration_error(labels, probabilities),
        "slope": fit.slope,
        "intercept": fit.intercept,
        "reliability": [asdict(row) for row in reliability_table(labels, probabilities)],
    }


def fairness_report(
    labels: np.ndarray,
    raw: np.ndarray,
    actions: np.ndarray,
    groups: np.ndarray,
    threshold: float,
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Error rates by age group at the 5% FPR threshold and under the headline policy."""
    rates = group_rates(labels, raw, groups, threshold)
    rng = np.random.default_rng(seed)
    cells = np.array(
        [[round(r.fpr * r.legitimate), r.legitimate - round(r.fpr * r.legitimate)] for r in rates]
    )
    draws = rng.multinomial(cells.sum(), cells.ravel() / cells.sum(), size=resamples)
    draws = draws.reshape(resamples, len(rates), 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        fprs = draws[:, :, 0] / draws.sum(axis=2)
        ratios = fprs.min(axis=1) / fprs.max(axis=1)
    policy = []
    for rate in rates:
        member = groups == rate.group
        legitimate, fraud = member & (labels == 0), member & (labels == 1)
        policy.append(
            {
                "group": rate.group,
                "legitimate_reviewed": float((actions[legitimate] == REVIEW).mean()),
                "legitimate_declined": float((actions[legitimate] == DECLINE).mean()),
                "fraud_flagged": float((actions[fraud] != 0).mean()),
            }
        )
    return {
        "attribute": "customer_age",
        "at_5pct_fpr": [asdict(rate) for rate in rates],
        "fpr_ratio": fpr_ratio(rates),
        "fpr_ratio_interval": _percentiles(ratios),
        "policy": policy,
        "note": "The policy has no group-specific thresholds. Ratio: lower group rate / higher.",
    }


def compute_decision(root: str) -> dict[str, Any]:
    """The whole stage: returns the package files and the report (writes nothing)."""
    project = load_project(Path(root))
    config, policies = load_training_config(project), load_policy_config(project)
    selection = json.loads(project.path(SELECTION).read_text("utf-8"))
    baseline = json.loads(project.path(BASELINE).read_text("utf-8"))
    champion = selection["champion"]
    pipeline, metadata = load_pipeline(project.path(champion_directory(champion)))
    if metadata["name"] != champion or metadata["training"]["months"] != list(
        project.data.splits.train_months
    ):
        raise DecisionStageError("the saved champion is not the one Stage C selected")
    months = list(project.data.splits.validation_months)
    frame = load_development_frame(project, months=months)
    labels = frame[project.features.target.name].to_numpy(dtype=np.int64)
    features = pipeline.features(frame)
    raw = np.asarray(pipeline.raw_scores(features), dtype=np.float64)
    best = recall_at_fpr(labels, raw, config.metrics.max_fpr)
    if not np.isclose(best.recall, selection["recall_at_fpr"][champion], atol=1e-12):
        raise DecisionStageError("the champion's month-5 recall differs from the Stage C report")

    cross = cross_fit(raw, labels, folds=config.calibration.folds, seed=config.calibration.seed)
    final = fit_calibrator(raw, labels)
    in_sample = final.probabilities(raw)
    bootstrap = config.metrics.bootstrap
    options = {"resamples": bootstrap.resamples, "seed": bootstrap.seed}

    table: dict[str, Policy] = {}
    results: dict[str, dict[str, Any]] = {}
    scenarios = {HEADLINE: policies.assumptions.values()} | {
        scenario.name: policies.scenario_values(scenario.name) for scenario in policies.scenarios
    }
    for name, values in scenarios.items():
        assumptions = Assumptions(**values)
        policy = fit_policy(cross.probabilities, assumptions)
        table[name] = policy
        result = outcomes(labels, decide(cross.probabilities, policy), assumptions)
        results[name] = result | {
            "review_from": policy.review_from,
            "decline_from": policy.decline_from,
            "capacity_price": policy.capacity_price,
            "simulated_cost_approve_all_per_1000": outcomes(
                labels, approve_all(labels), assumptions
            )["simulated_cost_per_1000"],
            "in_sample_consistency_review_share": float(
                (decide(in_sample, policy) == REVIEW).mean()
            ),
        }
    headline = table[HEADLINE]
    actions = decide(cross.probabilities, headline)
    results[HEADLINE]["intervals"] = policy_intervals(
        results[HEADLINE], headline.assumptions, **options
    )
    capacity = headline.assumptions.review_capacity
    simple = {
        "approve_all": outcomes(labels, approve_all(labels), headline.assumptions),
        "review_top_share": outcomes(labels, review_top_share(raw, capacity), headline.assumptions),
    }

    explanation = explain(pipeline, final, features)
    error = float(np.abs(explanation.log_odds - final.log_odds(raw)).max())
    if error > MAX_ADDITIVITY_ERROR:
        raise DecisionStageError(f"contributions do not add up to the log-odds (error {error:.2g})")
    groups = age_groups(frame[project.data.fairness.attribute], project)

    thresholds = {
        "note": "Raw-score thresholds from month 5, applied unchanged on months 6-7 as a "
        "fixed-threshold view. The decision policy does not use them.",
        "max_fpr": config.metrics.max_fpr,
        "champion": best.threshold,
        "notebook_baseline": baseline["metrics"]["raw_score_threshold"],
    }
    package = {
        CALIBRATOR_FILE: final.as_dict() | {"champion": champion, "months": months},
        POLICY_FILE: {
            "label": policies.label,
            "currency": policies.currency,
            "champion": champion,
            "policy": headline.as_dict(),
            "comparison_thresholds": thresholds,
        },
        SCENARIO_FILE: {
            "label": policies.label,
            "currency": policies.currency,
            "scenarios": {name: policy.as_dict() for name, policy in table.items()},
        },
    }
    report = {
        "label": LABEL,
        "policy_label": policies.label,
        "currency": policies.currency,
        "champion": champion,
        "model_version": metadata["model_version"],
        "months": months,
        "rows": len(labels),
        "fraud": int(labels.sum()),
        "recall_at_fpr": best.recall,
        "comparison_thresholds": thresholds,
        "calibration": {
            "final_calibrator": final.as_dict(),
            "fold_calibrators": [calibrator.as_dict() for calibrator in cross.calibrators],
            "before": calibration_diagnostics(labels, raw),
            "out_of_fold": calibration_diagnostics(labels, cross.probabilities.values),
        },
        "scenarios": results,
        "assumptions": scenarios[HEADLINE],
        "simple_baselines": simple,
        "top_share": [
            {"share": share} | asdict(top_share(labels, raw, share)) for share in TOP_SHARES
        ],
        "explanations": {
            "method": "TreeSHAP built into XGBoost, on the calibrated log-odds scale",
            "note": "Contributions describe how the model used a feature, not causes of fraud.",
            "max_additivity_error": error,
            "base_log_odds": explanation.base,
            "global_importance": global_importance(explanation, features),
        },
        "fairness": fairness_report(labels, raw, actions, groups, best.threshold, **options),
        "score_log_odds_range": [float(logit(raw).min()), float(logit(raw).max())],
        "provenance": provenance(project),
    }
    return {"package": package, "report": report}


def write_package(project: Project, package: dict[str, Any]) -> list[Path]:
    """Write the package files; refused once a frozen manifest exists."""
    if project.path(project.data.test_lock.manifest_path).exists():
        raise DecisionStageError("the package is frozen; changing it needs a protocol amendment")
    directory = project.path(PACKAGE_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, content in package.items():
        path = directory / name
        path.write_text(
            json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
        paths.append(path)
    return paths


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.2%}"


def render_decision(report: dict[str, Any]) -> str:
    calibration, scenarios = report["calibration"], report["scenarios"]
    before, after = calibration["before"], calibration["out_of_fold"]
    headline, fairness = scenarios[HEADLINE], report["fairness"]
    money = report["currency"]
    lines = [
        "# Calibration and decision policy on month 5",
        "",
        f"**{report['label'][0].upper()}{report['label'][1:]}.** Champion `{report['champion']}`, "
        f"{report['rows']:,} applications, {report['fraud']:,} fraud. Month 5 also selected the "
        "champion, and the policy figures use the same out-of-fold probabilities that fitted the "
        "capacity price, so they can be slightly optimistic (protocol A2.1).",
        "",
        f"All costs: {report['policy_label']}.",
        "",
        "## Calibration (Platt, five-fold out-of-fold)",
        "",
        "| | Before | Out-of-fold |",
        "|---|---:|---:|",
        f"| Mean predicted probability | {before['mean_predicted']:.4f} | {after['mean_predicted']:.4f} |",
        f"| Observed fraud rate | {before['fraud_rate']:.4f} | {after['fraud_rate']:.4f} |",
        f"| Brier score | {before['brier_score']:.5f} | {after['brier_score']:.5f} |",
        f"| Log loss | {before['log_loss']:.5f} | {after['log_loss']:.5f} |",
        f"| Calibration error (10 bins) | {before['calibration_error']:.5f} | {after['calibration_error']:.5f} |",
        f"| Calibration slope | {before['slope']:.3f} | {after['slope']:.3f} |",
        "",
        "| Out-of-fold bin | Applications | Mean predicted | Observed fraud rate |",
        "|---:|---:|---:|---:|",
        *(
            f"| {i} | {row['rows']:,} | {row['mean_probability']:.4f} | {row['fraud_rate']:.4f} |"
            for i, row in enumerate(after["reliability"], start=1)
        ),
        "",
        "## Headline policy",
        "",
        f"Review from a fraud probability of {headline['review_from']:.4f}, decline from "
        f"{headline['decline_from']:.4f} (capacity price {money} {headline['capacity_price']:,.0f} "
        "per review).",
        "",
        "| Outcome | Value | 95% bootstrap interval |",
        "|---|---:|---|",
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
        interval = headline["intervals"].get(key)
        shown = f"[{interval['low']:.2%}, {interval['high']:.2%}]" if interval else "-"
        lines.append(f"| {name} | {_percent(headline[key])} | {shown} |")
    interval = headline["intervals"]["simulated_cost_per_1000"]
    lines += [
        f"| Simulated cost per 1,000 applications ({money}) | "
        f"{headline['simulated_cost_per_1000']:,.0f} | [{interval['low']:,.0f}, {interval['high']:,.0f}] |",
        "",
        "The intervals hold the calibrator and thresholds fixed; they do not cover refitting them.",
        "",
        f"| Simple baseline | Fraud caught | Simulated cost per 1,000 ({money}) |",
        "|---|---:|---:|",
        *(
            f"| {name} | {_percent(row['fraud_caught'])} | {row['simulated_cost_per_1000']:,.0f} |"
            for name, row in (
                ("Approve everything", report["simple_baselines"]["approve_all"]),
                (
                    "Review the highest scores up to the capacity",
                    report["simple_baselines"]["review_top_share"],
                ),
            )
        ),
        "",
        "## Sensitivity scenarios",
        "",
        "Each changes one simulated assumption. Review effectiveness is assumed, not measured. "
        "Costs can be compared with approving everything within a row, not between rows.",
        "",
        f"| Scenario | Review from | Decline from | Reviewed | Declined | Fraud caught | Cost per 1,000 ({money}) | Approve everything |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *(
            f"| `{name}` | {row['review_from']:.4f} | {row['decline_from']:.4f} | "
            f"{_percent(row['review_share'])} | {_percent(row['decline_share'])} | "
            f"{_percent(row['fraud_caught'])} | {row['simulated_cost_per_1000']:,.0f} | "
            f"{row['simulated_cost_approve_all_per_1000']:,.0f} |"
            for name, row in scenarios.items()
        ),
        "",
        "## Reviewing the highest scores",
        "",
        "| Share reviewed | Recall | Precision |",
        "|---:|---:|---:|",
        *(
            f"| {row['share']:.0%} | {_percent(row['recall'])} | {_percent(row['precision'])} |"
            for row in report["top_share"]
        ),
        "",
        "## What the model uses",
        "",
        f"{report['explanations']['method']}. {report['explanations']['note']}",
        "",
        "| Feature | Share of total contribution | Higher values push towards |",
        "|---|---:|---|",
    ]
    for row in report["explanations"]["global_importance"][:15]:
        direction = row["direction"]
        word = "-" if direction is None else "fraud" if direction > 0 else "legitimate"
        lines.append(f"| `{row['feature']}` | {row['share']:.1%} | {word} |")
    interval = fairness["fpr_ratio_interval"]
    lines += [
        "",
        "## Fairness by age group",
        "",
        "| Age | Applications | Fraud | FPR at the 5% FPR threshold | Recall |",
        "|---|---:|---:|---:|---:|",
        *(
            f"| {row['group']} | {row['rows']:,} | {row['fraud']:,} | {row['fpr']:.2%} | {row['recall']:.2%} |"
            for row in fairness["at_5pct_fpr"]
        ),
        "",
        f"FPR ratio (lower / higher; 1 means equal): {fairness['fpr_ratio']:.3f}, 95% interval "
        f"[{interval['low']:.3f}, {interval['high']:.3f}].",
        "",
        "| Age | Legitimate reviewed | Legitimate declined | Fraud reviewed or declined |",
        "|---|---:|---:|---:|",
        *(
            f"| {row['group']} | {row['legitimate_reviewed']:.2%} | {row['legitimate_declined']:.2%} | {row['fraud_flagged']:.2%} |"
            for row in fairness["policy"]
        ),
        "",
        fairness["note"],
    ]
    return "\n".join(lines) + "\n"
