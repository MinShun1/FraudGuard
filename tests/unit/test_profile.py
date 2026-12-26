from __future__ import annotations

import json

import pandas as pd
import pytest

from fraudguard.config import Project
from fraudguard.data.profile import build_profile, render_markdown, write_profile


@pytest.fixture
def development(applications: pd.DataFrame) -> pd.DataFrame:
    frame = applications[applications["month"] <= 5].copy()
    frame["device_fraud_count"] = 0  # constant, as in the real Base dataset
    return frame


def test_profile_reports_test_months_as_row_counts_only(
    project: Project, development: pd.DataFrame
) -> None:
    profile = build_profile(project, development, {6: 120, 7: 80})
    assert profile["splits"]["test"] == {"months": [6, 7], "rows": 200}
    assert {month["month"] for month in profile["months"]} == {0, 1, 2, 3, 4, 5}


def test_profile_refuses_test_rows(project: Project, applications: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="outside the development months"):
        build_profile(project, applications, {})


def test_profile_contents(project: Project, development: pd.DataFrame) -> None:
    profile = build_profile(project, development, {})
    train = profile["splits"]["train"]
    assert train["rows"] == int((development["month"] <= 4).sum())
    assert profile["constant_columns"] == ["device_fraud_count"]
    assert set(profile["missing_codes_by_month"]) == {
        "prev_address_months_count",
        "current_address_months_count",
        "intended_balcon_amount",
        "bank_months_count",
        "session_length_in_minutes",
        "device_distinct_emails_8w",
    }
    groups = profile["fairness_groups"]["train"]
    assert pytest.approx(sum(group["share"] for group in groups.values())) == 1.0


def test_markdown_has_no_test_labels(project: Project, development: pd.DataFrame) -> None:
    text = render_markdown(build_profile(project, development, {6: 10, 7: 5}), project)
    assert "| test | 6, 7 | 15 | not read | not read |" in text
    assert "## Fairness groups" in text


def test_write_profile_reads_parquet(sandbox: Project, applications: pd.DataFrame) -> None:
    path = sandbox.path(sandbox.data.dataset.processed_path)
    path.parent.mkdir(parents=True)
    applications.to_parquet(path, index=False)
    markdown_path, json_path = write_profile(sandbox)
    profile = json.loads(json_path.read_text("utf-8"))
    test_rows = int((applications["month"] >= 6).sum())
    assert profile["splits"]["test"]["rows"] == test_rows
    assert markdown_path.read_text("utf-8").startswith("# Data profile")
    for path in (markdown_path, json_path):
        assert b"\r\n" not in path.read_bytes()  # LF keeps DVC hashes portable
