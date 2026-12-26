"""Load the raw BAF CSV, verify its integrity and write a validated Parquet copy.

Integrity is checked three ways before anything is written:

1. Hard schema checks (see :mod:`fraudguard.data.schema`).
2. Row, column and fraud counts against the values printed by the original notebook.
3. The file's SHA-256, once it has been pinned in ``configs/data.yaml``.

The Parquet copy keeps every value exactly as in the CSV (only the file format changes);
missing-value codes are handled later, inside the model pipeline.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import pandas as pd

from fraudguard.config import Project
from fraudguard.data.schema import DataValidationError, ValidationResult, validate_frame

_CHUNK_BYTES = 1 << 20
SUMMARY_FILENAME = "validation_summary.json"


@dataclass(frozen=True)
class IngestResult:
    """What :func:`ingest` verified and wrote."""

    raw_path: Path
    processed_path: Path | None
    summary_path: Path | None
    sha256: str
    n_rows: int
    n_columns: int
    n_fraud: int
    validation: ValidationResult


def sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_raw_csv(path: Path) -> pd.DataFrame:
    """Read the raw CSV with pandas' type inference; validation happens afterwards."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Download Base.csv from Kaggle and place it "
            "there; see 1_Data/README.md."
        )
    if path.stat().st_size == 0:
        raise DataValidationError([f"{path.name} is empty"])
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError([f"{path.name} contains no data"]) from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataValidationError([f"{path.name} is not a readable CSV file: {exc}"]) from exc


def check_expected_counts(frame: pd.DataFrame, project: Project) -> list[str]:
    """Compare row, column and fraud counts with the configured expectations."""
    expected = project.data.dataset
    target = project.features.target.name
    errors: list[str] = []
    if len(frame) != expected.expected_rows:
        errors.append(f"expected {expected.expected_rows:,} rows, found {len(frame):,}")
    if frame.shape[1] != expected.expected_columns:
        errors.append(f"expected {expected.expected_columns} columns, found {frame.shape[1]}")
    n_fraud = int(frame[target].sum())
    if n_fraud != expected.expected_fraud:
        errors.append(f"expected {expected.expected_fraud:,} fraud cases, found {n_fraud:,}")
    return errors


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in ("fraudguard", "pandas", "pandera", "pyarrow"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:  # pragma: no cover - package not installed
            versions[package] = "unknown"
    return versions


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _write_parquet_atomically(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(destination)  # atomic rename on the same volume


def build_summary(result: IngestResult, project: Project) -> dict[str, Any]:
    """Aggregate, licence-safe summary of an ingest run (no row-level data)."""
    expected = project.data.dataset
    return {
        "dataset": expected.name,
        "raw_file": _relative(result.raw_path, project.root),
        "sha256": result.sha256,
        "sha256_pinned": expected.sha256 is not None,
        "counts": {
            "rows": result.n_rows,
            "columns": result.n_columns,
            "fraud": result.n_fraud,
        },
        "expected_counts": {
            "rows": expected.expected_rows,
            "columns": expected.expected_columns,
            "fraud": expected.expected_fraud,
        },
        "validation": result.validation.to_dict(),
        "package_versions": _package_versions(),
    }


def ingest(project: Project, *, write: bool = True) -> IngestResult:
    """Validate the raw CSV and, if every hard check passes, write the Parquet copy.

    Raises:
        FileNotFoundError: the raw CSV is missing.
        DataValidationError: any hard check, count check or pinned checksum fails.
    """
    raw_path = project.path(project.data.dataset.raw_path)
    frame = read_raw_csv(raw_path)
    digest = sha256_file(raw_path)

    errors: list[str] = []
    pinned = project.data.dataset.sha256
    if pinned is not None and digest != pinned.lower():
        errors.append(f"SHA-256 mismatch: configs/data.yaml pins {pinned}, file is {digest}")

    validation = validate_frame(frame, project.features)
    errors.extend(validation.hard_errors)
    if validation.passed:
        errors.extend(check_expected_counts(frame, project))
    if errors:
        raise DataValidationError(errors)

    processed_path = project.path(project.data.dataset.processed_path) if write else None
    summary_path = project.path(project.data.reports.data_dir) / SUMMARY_FILENAME if write else None
    result = IngestResult(
        raw_path=raw_path,
        processed_path=processed_path,
        summary_path=summary_path,
        sha256=digest,
        n_rows=len(frame),
        n_columns=frame.shape[1],
        n_fraud=int(frame[project.features.target.name].sum()),
        validation=validation,
    )
    if processed_path is not None and summary_path is not None:
        _write_parquet_atomically(frame, processed_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary = build_summary(result, project)
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )  # LF on every OS so DVC hashes match across platforms
    return result
