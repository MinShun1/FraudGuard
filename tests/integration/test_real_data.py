"""Checks on the real Base.csv. Skipped automatically when the file is absent (e.g. in CI)."""

from __future__ import annotations

import pytest

from fraudguard.config import Project
from fraudguard.data.ingest import ingest
from fraudguard.data.splits import count_rows_by_month, load_development_frame
from tests.conftest import ROOT

RAW = ROOT / "1_Data" / "raw" / "Base.csv"
PROCESSED = ROOT / "1_Data" / "processed" / "base_validated.parquet"

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not RAW.is_file(), reason="Base.csv is not in 1_Data/raw"),
]


def test_real_file_matches_the_original_notebook_counts(project: Project) -> None:
    result = ingest(project, write=False)
    assert (result.n_rows, result.n_columns, result.n_fraud) == (1_000_000, 32, 11_029)
    assert result.validation.passed


@pytest.mark.skipif(not PROCESSED.is_file(), reason="run `dvc repro` first")
def test_month_partition_is_complete_and_disjoint(project: Project) -> None:
    counts = count_rows_by_month(project)
    assert set(counts) == set(range(8))
    assert sum(counts.values()) == 1_000_000
    development = load_development_frame(project)
    assert set(development["month"]) == {0, 1, 2, 3, 4, 5}
    assert len(development) == sum(counts[month] for month in range(6))
