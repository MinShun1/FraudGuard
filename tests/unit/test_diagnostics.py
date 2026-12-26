"""Shift diagnostics on synthetic shifts, and the end-to-end month-5 report."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraudguard.config import Project
from fraudguard.data.diagnostics import (
    compute_shift_report,
    missingness_by_month,
    psi_band,
    psi_categorical,
    psi_numeric,
    render_shift_report,
    separability,
)


def test_psi_is_near_zero_without_shift_and_large_with_shift() -> None:
    rng = np.random.default_rng(0)
    reference = rng.normal(size=20_000)
    assert psi_numeric(reference, rng.normal(size=20_000)) < 0.01
    assert psi_numeric(reference, rng.normal(1.0, 1.0, size=20_000)) > 0.25


def test_psi_gives_missing_values_their_own_bin() -> None:
    rng = np.random.default_rng(1)
    reference = rng.normal(size=10_000)
    target = reference.copy()
    target[:3_000] = np.nan
    assert psi_numeric(reference, target) > 0.25


def test_categorical_psi() -> None:
    reference = pd.Series(list("aabbcc") * 1000)
    assert psi_categorical(reference, reference.copy()) == pytest.approx(0.0)
    assert psi_categorical(reference, pd.Series(list("aaaabc") * 1000)) > 0.1


@pytest.mark.parametrize(
    ("value", "band"), [(0.05, "stable"), (0.1, "moderate"), (0.2, "moderate"), (0.3, "large")]
)
def test_psi_bands(value: float, band: str) -> None:
    assert psi_band(value) == band


def test_separability_is_near_half_without_shift_and_high_with_shift() -> None:
    rng = np.random.default_rng(2)

    def sample(shift: float) -> pd.DataFrame:
        return pd.DataFrame({"x": rng.normal(shift, 1, 3000), "y": rng.normal(size=3000)})

    reference = sample(0.0)
    assert 0.4 < separability(reference, sample(0.0), seed=0, threads=2)["mean_auc"] < 0.6
    shifted = separability(reference, sample(3.0), seed=0, threads=2)
    assert shifted["mean_auc"] > 0.9
    assert shifted["top_features"][0]["feature"] == "x"


def test_missingness_by_month_counts_codes_and_fraud(project: Project, applications) -> None:
    rows = missingness_by_month(applications, project)
    month0 = applications[applications["month"] == 0]
    coded = month0["bank_months_count"] == -1
    row = next(r for r in rows if r["column"] == "bank_months_count" and r["month"] == 0)
    assert row["rows"] == len(month0)
    assert row["coded_share"] == pytest.approx(coded.mean())
    assert row["fraud_rate_coded"] == pytest.approx(month0.loc[coded, "fraud_bool"].mean())
    assert len(rows) == 6 * applications["month"].nunique()


def test_shift_report_reads_development_months_only(data_project: Project) -> None:
    report = compute_shift_report(str(data_project.root))
    assert report["scope"]["months_loaded"] == [0, 1, 2, 3, 4, 5]
    assert set(report["comparisons"]) == {"month_5_vs_months_0_4", "month_4_vs_months_0_3"}
    for result in report["comparisons"].values():
        assert len(result["psi"]) == 29
        assert 0 <= result["separability"]["mean_auc"] <= 1
    assert len(report["medians_by_month"]) == 3
    for values in report["medians_by_month"].values():
        assert set(values) == {"0", "1", "2", "3", "4", "5"}
    markdown = render_shift_report(report)
    assert "Descriptive only" in markdown
    assert "Median by month" in markdown
