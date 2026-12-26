from __future__ import annotations

import numpy as np
import pandas as pd

from fraudguard.config import Project
from fraudguard.data.schema import validate_frame


def test_valid_synthetic_data_passes(project: Project, applications: pd.DataFrame) -> None:
    result = validate_frame(applications, project.features)
    assert result.passed, result.hard_errors
    assert result.range_flags == []
    assert result.n_rows == len(applications)


def test_missing_column_is_a_hard_error(project: Project, applications: pd.DataFrame) -> None:
    result = validate_frame(applications.drop(columns=["income"]), project.features)
    assert not result.passed
    assert any("missing columns" in error and "income" in error for error in result.hard_errors)


def test_unexpected_column_is_a_hard_error(project: Project, applications: pd.DataFrame) -> None:
    frame = applications.assign(customer_name="x")
    result = validate_frame(frame, project.features)
    assert any("unexpected columns" in error for error in result.hard_errors)


def test_wrong_dtype_is_a_hard_error(project: Project, applications: pd.DataFrame) -> None:
    frame = applications.astype({"credit_risk_score": "object"})
    frame.loc[0, "credit_risk_score"] = "high"
    result = validate_frame(frame, project.features)
    assert any(error.startswith("credit_risk_score") for error in result.hard_errors)


def test_empty_cell_is_a_hard_error(project: Project, applications: pd.DataFrame) -> None:
    frame = applications.copy()
    frame.loc[3, "velocity_6h"] = np.nan
    result = validate_frame(frame, project.features)
    assert any(error.startswith("velocity_6h") for error in result.hard_errors)


def test_unknown_category_is_a_hard_error(project: Project, applications: pd.DataFrame) -> None:
    frame = applications.copy()
    frame.loc[5, "device_os"] = "android"
    result = validate_frame(frame, project.features)
    messages = [error for error in result.hard_errors if error.startswith("device_os")]
    assert messages and "android" in messages[0]


def test_invalid_binary_and_month_values(project: Project, applications: pd.DataFrame) -> None:
    frame = applications.copy()
    frame.loc[0, "email_is_free"] = 2
    frame.loc[1, "month"] = 9
    result = validate_frame(frame, project.features)
    failed = {error.split(":")[0] for error in result.hard_errors}
    assert {"email_is_free", "month"} <= failed


def test_out_of_range_value_is_only_a_soft_flag(
    project: Project, applications: pd.DataFrame
) -> None:
    frame = applications.copy()
    frame.loc[0, "proposed_credit_limit"] = 2100.0  # documented maximum is 2000
    frame.loc[1, "proposed_credit_limit"] = 190.0  # documented minimum is 200
    result = validate_frame(frame, project.features)
    assert result.passed
    flags = {flag.column: flag for flag in result.range_flags}
    assert flags["proposed_credit_limit"].n_above == 1
    assert flags["proposed_credit_limit"].n_below == 1


def test_empty_frame_is_rejected(project: Project, applications: pd.DataFrame) -> None:
    result = validate_frame(applications.iloc[0:0], project.features)
    assert result.hard_errors == ["the dataset has no rows"]
