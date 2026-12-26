from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from fraudguard.config import Project
from fraudguard.data.ingest import ingest, read_raw_csv, sha256_file
from fraudguard.data.schema import DataValidationError
from tests.conftest import with_expected_counts


def _write_raw(project: Project, frame: pd.DataFrame) -> Path:
    raw = project.path(project.data.dataset.raw_path)
    raw.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(raw, index=False)
    return raw


def test_sha256_matches_hashlib(tmp_path: Path) -> None:
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"fraudguard" * 1000)
    assert sha256_file(sample) == hashlib.sha256(b"fraudguard" * 1000).hexdigest()


def test_successful_ingest_writes_parquet_and_summary(
    sandbox: Project, applications: pd.DataFrame
) -> None:
    project = with_expected_counts(sandbox, applications)
    raw = _write_raw(project, applications)

    result = ingest(project)

    assert result.n_rows == len(applications)
    assert result.sha256 == sha256_file(raw)
    stored = pd.read_parquet(result.processed_path)
    pd.testing.assert_frame_equal(stored, applications, check_dtype=False)
    summary = json.loads(result.summary_path.read_text("utf-8"))
    assert summary["counts"]["rows"] == len(applications)
    assert summary["validation"]["passed"] is True
    assert summary["raw_file"] == "1_Data/raw/Base.csv"
    assert b"\r\n" not in result.summary_path.read_bytes()  # LF keeps DVC hashes portable


def test_missing_file_gives_download_hint(sandbox: Project) -> None:
    with pytest.raises(FileNotFoundError, match=r"1_Data/README\.md"):
        ingest(sandbox)


def test_empty_file_is_rejected(sandbox: Project) -> None:
    raw = sandbox.path(sandbox.data.dataset.raw_path)
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"")
    with pytest.raises(DataValidationError, match="empty"):
        read_raw_csv(raw)


def test_header_only_file_is_rejected(sandbox: Project, applications: pd.DataFrame) -> None:
    _write_raw(sandbox, applications.iloc[0:0])
    with pytest.raises(DataValidationError, match="no rows"):
        ingest(sandbox)


def test_schema_failure_writes_nothing(sandbox: Project, applications: pd.DataFrame) -> None:
    project = with_expected_counts(sandbox, applications)
    _write_raw(project, applications.drop(columns=["device_os"]))
    with pytest.raises(DataValidationError, match="missing columns"):
        ingest(project)
    assert not project.path(project.data.dataset.processed_path).exists()


def test_count_mismatch_is_rejected(sandbox: Project, applications: pd.DataFrame) -> None:
    _write_raw(sandbox, applications)  # sandbox still expects 1,000,000 rows
    with pytest.raises(DataValidationError, match="expected 1,000,000 rows"):
        ingest(sandbox)


def test_pinned_checksum_mismatch_is_rejected(sandbox: Project, applications: pd.DataFrame) -> None:
    project = with_expected_counts(sandbox, applications)
    dataset = project.data.dataset.model_copy(update={"sha256": "0" * 64})
    pinned = project.data.model_copy(update={"dataset": dataset})
    project = type(project)(root=project.root, data=pinned, features=project.features)
    _write_raw(project, applications)
    with pytest.raises(DataValidationError, match="SHA-256 mismatch"):
        ingest(project)
