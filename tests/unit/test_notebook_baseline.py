"""Tests for scripts/notebook_baseline.py (no training, made-up scores)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from fraudguard.config import Project
from fraudguard.training_config import load_training_config

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "notebook_baseline", ROOT / "scripts" / "notebook_baseline.py"
)
assert _spec is not None and _spec.loader is not None
baseline = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = baseline
_spec.loader.exec_module(baseline)


def test_the_baseline_fits_months_0_to_4_and_never_asks_for_the_test_months(
    project: Project,
) -> None:
    spec = baseline.job_spec(project, load_training_config(project))
    assert spec["fit_months"] == [0, 1, 2, 3, 4]
    assert spec["eval_months"] == [5]
    assert spec["choice"] == {"strategy": "legacy", "legitimate_per_fraud": 2}
    assert "artifacts/models" not in spec["save_dir"]  # that folder holds the finalists only


def test_the_report_always_carries_the_leakage_label(project: Project) -> None:
    config = load_training_config(project)
    rng = np.random.default_rng(3)
    labels = np.r_[np.ones(60, int), np.zeros(1_940, int)]
    scores = np.clip(rng.normal(0.3 + 0.3 * labels, 0.15), 0, 1)
    payload = {
        "labels": labels.tolist(),
        "scores": scores.tolist(),
        "metrics": {"eval_rows": len(labels), "eval_fraud": int(labels.sum())},
        "train_rows": 10,
        "train_fraud": 5,
        "iterations": 500,
        "latency": {},
    }
    report = baseline.build_report(project, config, baseline.job_spec(project, config), payload)
    assert report["label"] == "historical baseline with known selection leakage"
    assert report["candidate"] is False
    assert [row["threshold"] for row in report["notebook_thresholds"]] == [0.5, 0.073]
    text = baseline.render(report)
    assert "Historical baseline with known selection leakage" in text
    assert "not an equal comparison" in text
    assert "0.073 threshold was chosen in the notebook on a sample of months 6-7" in text
