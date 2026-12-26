"""Retrain the original notebook's recipe on months 0-4 and score it once on month 5.

Run from the repository root, after Stage C, from committed code:

    uv run python scripts/notebook_baseline.py

The result is a HISTORICAL BASELINE WITH KNOWN SELECTION LEAKAGE (roadmap R1, gate G1). Fitting
uses months 0-4 only, so no row of months 5-7 trains this model. Its settings are another
matter: the notebook tuned the CatBoost parameters on a sample that included month 5, and chose
the 0.073 threshold on a sample of months 6-7. That knowledge cannot be removed by retraining,
so the baseline is never a candidate and never an equal comparison with the champion.

The recipe is ``legacy_reference`` in ``configs/training.yaml``: legitimate applications
undersampled to twice the fraud count, target and one-hot encoding, RobustScaler, SMOTE and the
notebook's tuned CatBoost. The project's own training job, memory guard and committed-code check
are used unchanged. Months 6-7 are not requested.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from fraudguard.config import Project, load_project
from fraudguard.evaluation.bootstrap import metric_interval
from fraudguard.evaluation.metrics import pr_auc, rates_at_threshold, recall_at_fpr, roc_auc
from fraudguard.models.orchestration import MODELS_DIR, REPORTS, fit_and_score, monitored_runner
from fraudguard.models.strategies import fixed_choice
from fraudguard.provenance import provenance, require_committed_code, sha256_file
from fraudguard.reporting import write_report
from fraudguard.resources import MemoryBudgetError, MemoryPolicy
from fraudguard.tracking import Tracker
from fraudguard.training_config import TrainingConfig, load_training_config

NAME = "notebook_baseline"
LABEL = "historical baseline with known selection leakage"
EXIT_STOPPED = 3  # stop and ask, as in the command-line interface

CAVEATS = [
    "The CatBoost parameters come from the notebook's search, whose training sample included "
    "month 5 (all 1,411 fraud cases), the month scored here.",
    "The 0.073 threshold was chosen in the notebook on a sample of months 6-7, the final test "
    "months.",
    "The notebook's design choices followed an exploration of all eight months.",
    "The recipe keeps the notebook's SMOTE step on encoded data, which creates rows no real "
    "application can have.",
    "Retraining on months 0-4 removes the overlap between fitting and evaluation rows. It does "
    "not remove the influence of months 5-7 on these choices, which most likely favours the "
    "baseline.",
]


def job_spec(project: Project, config: TrainingConfig) -> dict[str, Any]:
    """The training job: months 0-4 to fit, month 5 to score, the notebook's fixed settings."""
    reference = config.legacy_reference
    return {
        "root": str(project.root),
        "model_type": reference.model_type,
        "choice": fixed_choice("legacy", config).as_dict(),
        "params": dict(reference.params),
        "fit_months": list(project.data.splits.train_months),
        "eval_months": list(project.data.splits.validation_months),
        "seed": config.seed,
        "save_dir": (MODELS_DIR.parent / "baseline" / NAME).as_posix(),
        "name": NAME,
        "stage": NAME,
        "return_scores": True,
    }


def build_report(
    project: Project, config: TrainingConfig, spec: dict[str, Any], payload: dict[str, Any]
) -> dict[str, Any]:
    labels, scores = np.asarray(payload["labels"]), np.asarray(payload["scores"])
    settings = config.metrics.bootstrap
    metrics = {
        "recall_at_fpr": lambda y, s: recall_at_fpr(y, s, config.metrics.max_fpr).recall,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
    }
    return {
        "stage": NAME,
        "label": LABEL,
        "config_label": config.legacy_reference.label,
        "candidate": False,
        "caveats": CAVEATS,
        "fit_months": spec["fit_months"],
        "eval_months": spec["eval_months"],
        "params": spec["params"],
        "metrics": payload["metrics"],
        "intervals": {
            name: asdict(
                metric_interval(
                    labels,
                    scores,
                    metric,
                    resamples=settings.resamples,
                    seed=settings.seed,
                    confidence=settings.confidence,
                )
            )
            for name, metric in metrics.items()
        },
        "notebook_thresholds": [
            asdict(rates_at_threshold(labels, scores, threshold))
            for threshold in config.legacy_reference.notebook_thresholds
        ],
        "training": {
            key: payload[key] for key in ("train_rows", "train_fraud", "iterations", "latency")
        },
        "estimate_label": "month-5 development estimates, not independent performance",
        "script_sha256": sha256_file(Path(__file__)),
        "provenance": provenance(project),
    }


def render(report: dict[str, Any]) -> str:
    names = {"recall_at_fpr": "Recall at 5% FPR", "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC"}
    lines = [
        "# Notebook baseline on month 5",
        "",
        f"**{report['label'].capitalize()}.** Never a candidate, and not an equal comparison "
        f"with the champion. The figures are {report['estimate_label']}.",
        "",
        "The original notebook's recipe, retrained on months 0-4 and scored once on month 5 "
        f"({report['metrics']['eval_rows']:,} applications, "
        f"{report['metrics']['eval_fraud']:,} fraud).",
        "",
        "| Metric | Value | 95% bootstrap interval |",
        "|---|---:|---|",
    ]
    for key, title in names.items():
        interval = report["intervals"][key]
        lines.append(
            f"| {title} | {interval['estimate']:.4f} | "
            f"[{interval['low']:.4f}, {interval['high']:.4f}] |"
        )
    lines += [
        "",
        "The notebook's two thresholds, applied unchanged (secondary: 0.073 was chosen on months "
        "6-7):",
        "",
        "| Threshold | Recall | False-positive rate | Precision | Applications flagged |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in report["notebook_thresholds"]:
        lines.append(
            f"| {row['threshold']:g} | {row['recall']:.4f} | {row['fpr']:.4f} | "
            f"{row['precision']:.4f} | {row['flagged_share']:.4f} |"
        )
    lines += ["", "## Known selection leakage", "", *[f"- {c}" for c in report["caveats"]], ""]
    return "\n".join(lines)


def main() -> int:
    project = load_project()
    commit = require_committed_code(project)
    config = load_training_config(project)
    if not project.path(REPORTS / "selection.json").is_file():
        print("Stage C has not run: the baseline is scored on month 5 only after it")
        return EXIT_STOPPED
    print(f"Code: commit {commit[:12]} (no uncommitted code or configuration)")
    spec = job_spec(project, config)
    try:
        payload = monitored_runner(MemoryPolicy.from_config(config.resources))(
            fit_and_score, spec, NAME
        )
    except MemoryBudgetError as exc:
        print(f"Stopped (stop and ask): {exc}", file=sys.stderr)
        return EXIT_STOPPED
    report = build_report(project, config, spec, payload) | {"resources": payload["resources"]}
    write_report(project, report, REPORTS / f"{NAME}.json", REPORTS / f"{NAME}.md", render(report))
    Tracker(project).log_run(
        NAME,
        tags={"stage": NAME, "model_type": spec["model_type"], "strategy": "legacy"},
        params=spec["params"],
        metrics=payload["metrics"],
    )
    print(json.dumps(report["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
