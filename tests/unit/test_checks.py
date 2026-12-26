"""Feature validity checks: single-feature AUC, duplicates, and the end-to-end report."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraudguard.config import Project
from fraudguard.features.checks import (
    compute_feature_checks,
    duplicate_summary,
    render_feature_checks,
    screening_statement,
    single_feature_auc,
)


def test_a_perfect_single_feature_is_flagged() -> None:
    rng = np.random.default_rng(0)
    labels = np.r_[np.zeros(900, np.int8), np.ones(100, np.int8)]
    frame = pd.DataFrame(
        {
            "perfect": labels * 10.0,
            "inverted": -labels.astype(float),
            "noise": rng.normal(size=1000),
            "category": pd.Categorical(np.where(labels == 1, "x", "y")),
        }
    )
    table = single_feature_auc(frame, labels, categorical=["category"]).set_index("feature")
    assert table.loc["perfect", "strength"] == 1.0 and table.loc["perfect", "above_limit"]
    assert table.loc["inverted", "strength"] == 1.0
    assert not table.loc["inverted", "higher_means_more_fraud"]
    assert table.loc["category", "strength"] == 1.0
    assert table.loc["noise", "strength"] < 0.6 and not table.loc["noise", "above_limit"]


def test_duplicates_are_counted_exactly() -> None:
    training = pd.DataFrame({"a": [1, 1, 2, 3, 3, 4], "b": [5, 5, 6, 7, 7, 8]})
    labels = np.array([0, 1, 0, 0, 0, 1])  # the (1, 5) pair disagrees; the (3, 7) pair agrees
    validation = pd.DataFrame({"a": [4, 9, 9, 10], "b": [8, 1, 1, 2]})
    assert duplicate_summary(training, validation, labels) == {
        "training_rows_duplicated": 4,
        "training_label_conflicts": 2,
        "validation_rows_duplicated": 2,
        "validation_rows_also_in_training": 1,
    }


def test_no_duplicates_gives_zeros() -> None:
    training = pd.DataFrame({"a": [1, 2, 3]})
    validation = pd.DataFrame({"a": [4, 5]})
    assert set(duplicate_summary(training, validation, np.array([0, 1, 0])).values()) == {0}


def test_feature_checks_never_read_month_5_labels(data_project: Project, applications) -> None:
    report = compute_feature_checks(str(data_project.root))
    assert report["scope"]["month_5_labels_read"] is False
    assert report["rows"] == {
        "training": int((applications["month"] <= 4).sum()),
        "validation": int((applications["month"] == 5).sum()),
    }
    assert len(report["single_feature_auc"]) == len(report["features"]) == 29
    assert set(report["invalid_missing_codes"]["validation"]) == {
        "prev_address_months_count",
        "current_address_months_count",
        "bank_months_count",
        "session_length_in_minutes",
        "device_distinct_emails_8w",
    }
    markdown = render_feature_checks(report)
    assert "no month-5 labels are read" in markdown
    # The screen's limits are stated next to its result.
    assert "does not rule out multivariate or pipeline-related leakage" in markdown


def test_screening_statement_names_the_top_feature_and_its_limits() -> None:
    report = {
        "auc_limit": 0.8,
        "single_feature_auc": [
            {"feature": "housing_status", "strength": 0.717, "above_limit": False},
            {"feature": "device_os", "strength": 0.69, "above_limit": False},
        ],
    }
    assert screening_statement(report) == (
        "The single-feature leakage screening did not identify an obvious leakage signal. The "
        "highest individual feature AUC was 0.717 (housing_status). This does not rule out "
        "multivariate or pipeline-related leakage."
    )
    report["single_feature_auc"][0]["above_limit"] = True
    assert "flagged housing_status for investigation" in screening_statement(report)
