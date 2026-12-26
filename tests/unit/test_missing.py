from __future__ import annotations

import pandas as pd

from fraudguard.config import Project
from fraudguard.data.missing import apply_missing_codes, invalid_codes, missing_mask, missing_rates

# The datasheet's coded columns (BAF datasheet, answer A7); plan section 3.1.
DATASHEET_CODED = {
    "prev_address_months_count",
    "current_address_months_count",
    "intended_balcon_amount",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
}
MINUS_ONE_COLUMNS = DATASHEET_CODED - {"intended_balcon_amount"}


def test_mapped_columns_match_the_datasheet(project: Project, applications) -> None:
    assert set(missing_mask(applications, project.features).columns) == DATASHEET_CODED


def test_zero_is_kept_in_every_coded_column(project: Project, applications) -> None:
    frame = applications.copy()
    frame.loc[0, list(DATASHEET_CODED)] = 0
    result = apply_missing_codes(frame, project.features)
    assert (result.loc[0, list(DATASHEET_CODED)] == 0).all()


def test_minus_one_becomes_missing_only_where_it_is_the_code(project: Project, applications):
    frame = applications.copy()
    frame.loc[0, list(MINUS_ONE_COLUMNS)] = -1
    frame.loc[0, ["velocity_6h", "credit_risk_score"]] = [-1.0, -1]
    result = apply_missing_codes(frame, project.features)
    assert result.loc[0, list(MINUS_ONE_COLUMNS)].isna().all()
    assert result.loc[0, "velocity_6h"] == -1.0
    assert result.loc[0, "credit_risk_score"] == -1


def test_small_negative_balcon_is_missing_but_zero_is_not(project: Project, applications):
    frame = applications.copy()
    frame.loc[0, "intended_balcon_amount"] = -0.5
    frame.loc[1, "intended_balcon_amount"] = 0.0
    result = apply_missing_codes(frame, project.features)
    assert pd.isna(result.loc[0, "intended_balcon_amount"])
    assert result.loc[1, "intended_balcon_amount"] == 0.0


def test_invalid_codes_are_kept_and_reported(project: Project, applications) -> None:
    frame = applications.copy()
    frame.loc[0, "bank_months_count"] = -2
    result = apply_missing_codes(frame, project.features)
    assert result.loc[0, "bank_months_count"] == -2
    counts = invalid_codes(frame, project.features)
    assert counts["bank_months_count"] == 1
    assert set(counts) == MINUS_ONE_COLUMNS  # "any negative" leaves nothing invalid
    assert sum(counts.values()) == 1


def test_minus_one_codes_become_nan(project: Project, applications: pd.DataFrame) -> None:
    coded = applications["bank_months_count"] == -1
    assert coded.any()
    result = apply_missing_codes(applications, project.features)
    assert result.loc[coded, "bank_months_count"].isna().all()
    untouched = ~coded
    pd.testing.assert_series_equal(
        result.loc[untouched, "bank_months_count"],
        applications.loc[untouched, "bank_months_count"].astype("float64"),
    )


def test_negative_balcon_amount_is_missing_but_other_negatives_are_not(
    project: Project, applications: pd.DataFrame
) -> None:
    frame = applications.copy()
    frame.loc[0, "velocity_6h"] = -100.0  # documented range allows negative velocity
    result = apply_missing_codes(frame, project.features)
    negatives = frame["intended_balcon_amount"] < 0
    assert negatives.any()
    assert result.loc[negatives, "intended_balcon_amount"].isna().all()
    assert result.loc[0, "velocity_6h"] == -100.0


def test_indicators_count_the_codes(project: Project, applications: pd.DataFrame) -> None:
    result = apply_missing_codes(applications, project.features, add_indicators=True)
    indicator = result["session_length_in_minutes__missing"]
    assert indicator.dtype == "int8"
    assert indicator.sum() == (applications["session_length_in_minutes"] == -1).sum()


def test_input_frame_is_not_modified(project: Project, applications: pd.DataFrame) -> None:
    before = applications.copy()
    apply_missing_codes(applications, project.features, add_indicators=True)
    pd.testing.assert_frame_equal(applications, before)


def test_mask_and_rates_cover_only_coded_columns(
    project: Project, applications: pd.DataFrame
) -> None:
    mask = missing_mask(applications, project.features)
    assert len(mask.columns) == 6
    rates = missing_rates(applications, project.features)
    assert ((rates >= 0) & (rates <= 1)).all()
