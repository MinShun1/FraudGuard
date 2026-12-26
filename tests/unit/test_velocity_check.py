"""M2 addendum: velocity variants, consistency with the raw-vs-mapped comparison, report."""

from __future__ import annotations

import math

import pytest

from fraudguard.config import Project
from fraudguard.features.missing_comparison import compute_missing_comparison
from fraudguard.features.velocity_check import (
    VELOCITY,
    compute_velocity_check,
    render_velocity_check,
    rough_recall_margin,
    variant_inputs,
)
from fraudguard.training_config import load_training_config

SHARED_KEYS = (
    "fit_rows",
    "eval_rows",
    "recall_at_fpr",
    "threshold",
    "achieved_fpr",
    "roc_auc",
    "pr_auc",
)


def test_variants_drop_exactly_the_velocity_columns(project: Project, applications) -> None:
    config = load_training_config(project)
    full, _ = variant_inputs(applications, project, config, "all_features")
    no_4w, _ = variant_inputs(applications, project, config, "without_velocity_4w")
    none, _ = variant_inputs(applications, project, config, "without_velocity")
    assert full.shape[1] == 29 and set(VELOCITY) <= set(full.columns)
    assert set(full.columns) - set(no_4w.columns) == {"velocity_4w"}
    assert set(full.columns) - set(none.columns) == set(VELOCITY)
    with pytest.raises(ValueError, match="unknown variant"):
        variant_inputs(applications, project, config, "without_income")


def test_all_features_reproduces_the_raw_vs_mapped_baseline(data_project: Project) -> None:
    """Consistency: same folds, rows, model, preprocessing and metrics as that comparison."""
    velocity = compute_velocity_check(str(data_project.root))
    missing = compute_missing_comparison(str(data_project.root))
    assert velocity["model"] == missing["model"]
    assert velocity["scope"]["months_loaded"] == [0, 1, 2, 3, 4]
    baseline = {r["fold"]: r for r in velocity["results"] if r["variant"] == "all_features"}
    mapped = {r["fold"]: r for r in missing["results"] if r["variant"] == "mapped"}
    assert baseline.keys() == mapped.keys() == {1, 2}
    for fold in baseline:
        for key in SHARED_KEYS:
            assert baseline[fold][key] == mapped[fold][key], (fold, key)
        assert baseline[fold]["recall_change"] == 0.0
    for row in velocity["results"]:
        assert (
            row["n_features"]
            == {
                "all_features": 29,
                "without_velocity_4w": 28,
                "without_velocity": 26,
            }[row["variant"]]
        )
        assert sum(row["gain_share"].values()) == pytest.approx(1.0)
    markdown = render_velocity_check(velocity)
    assert "Descriptive only" in markdown
    assert "## Limitations" in markdown


def test_rough_recall_margin() -> None:
    assert rough_recall_margin(0.5, 1_400) == pytest.approx(1.96 * math.sqrt(0.25 / 1_400))
