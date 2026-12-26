"""Temporal splits and the test lock.

Pre-registered protocol (``configs/data.yaml``): train on months 0-4, validate on month 5,
final test on months 6-7.

Development code reads the validated Parquet file through :func:`load_development_frame`,
which filters on ``month`` while reading, so test rows are never returned to development code.
The filter does not keep them out of memory: the reader can decode rows and then discard them.
Months 6-7 are only reachable through :func:`load_test_frame`, which requires an explicit
unlock and appends an entry to the access log.

The test lock is a procedural safeguard against accidental use of the test months. It is
not a security boundary: anyone can read the raw file directly. Its limitations are listed
in ``docs/methodology/evaluation_protocol.md``.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from fraudguard.config import Project

UNLOCK_VALUE = "1"


class TestSetLockedError(RuntimeError):
    """Raised when months 6-7 are requested without satisfying the test lock."""

    __test__: ClassVar[bool] = False  # not a pytest test class


@dataclass(frozen=True)
class DevelopmentFold:
    """Rows of one forward-in-time development fold."""

    index: int
    fit_months: tuple[int, ...]
    eval_months: tuple[int, ...]
    fit: pd.DataFrame
    evaluate: pd.DataFrame


def _processed_path(project: Project, path: Path | None) -> Path:
    return path if path is not None else project.path(project.data.dataset.processed_path)


def assign_split(months: pd.Series, project: Project) -> pd.Series:
    """Label each row 'train', 'validation', 'test' or 'unassigned' by its month."""
    splits = project.data.splits
    labels = pd.Series("unassigned", index=months.index, dtype="object")
    for name in ("train", "validation", "test"):
        labels[months.isin(splits.months(name))] = name
    return labels


def _development_months(project: Project, months: Sequence[int] | None) -> list[int]:
    """``months`` checked against the development months (all of them if ``None``)."""
    allowed = project.data.splits.development_months
    if months is None:
        return list(allowed)
    selected = sorted({int(month) for month in months})
    outside = sorted(set(selected) - set(allowed))
    if not selected or outside:
        raise ValueError(
            f"months must be a non-empty subset of the development months {list(allowed)}; "
            f"got {list(months)}. Use load_test_frame() for the test months."
        )
    return selected


def load_development_frame(
    project: Project,
    path: Path | None = None,
    *,
    months: Sequence[int] | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load the training and validation months only (test rows are never returned).

    ``months`` narrows the read to a subset of the development months, for example the
    training months 0-4 in work that may not use month 5 yet. A month outside the development
    months raises ``ValueError``: the test months are reachable only through
    :func:`load_test_frame`. ``columns`` reads only those columns (the time column is always
    included), for example features without labels. Rows come in file order.
    """
    selected = _development_months(project, months)
    time_column = project.features.time.name
    wanted = None if columns is None else list(dict.fromkeys([*columns, time_column]))
    frame = pd.read_parquet(
        _processed_path(project, path), columns=wanted, filters=[(time_column, "in", selected)]
    )
    return frame.reset_index(drop=True)


def development_row_ids(
    project: Project, path: Path | None = None, *, months: Sequence[int] | None = None
) -> np.ndarray:
    """Stable identifiers of the rows :func:`load_development_frame` returns, row for row.

    A row's identifier is its position among the development months' rows in file order. The
    validated file is ordered by month (checked here on the development months), so the
    identifier is also the row's data-row number in ``Base.csv``. Only the ``month`` column is
    read.
    """
    selected = _development_months(project, months)
    time_column = project.features.time.name
    table = pq.read_table(
        _processed_path(project, path),
        columns=[time_column],
        filters=[(time_column, "in", list(project.data.splits.development_months))],
    )
    development_months = table.column(time_column).to_numpy()
    if np.any(np.diff(development_months) < 0):
        raise ValueError("the validated file is not ordered by month; row identifiers would shift")
    return np.flatnonzero(np.isin(development_months, selected)).astype(np.int64)


def select_split(frame: pd.DataFrame, split: str, project: Project) -> pd.DataFrame:
    """Rows of the training or validation split. The test split is refused here."""
    if split == "test":
        raise ValueError("Use load_test_frame() for the test months; it enforces the test lock.")
    months = project.data.splits.months(split)
    return frame[frame[project.features.time.name].isin(months)].reset_index(drop=True)


def iter_development_folds(frame: pd.DataFrame, project: Project) -> Iterator[DevelopmentFold]:
    """Yield the forward-in-time folds defined inside the training months."""
    time_column = project.features.time.name
    for index, fold in enumerate(project.data.development_folds):
        yield DevelopmentFold(
            index=index,
            fit_months=fold.fit_months,
            eval_months=fold.eval_months,
            fit=frame[frame[time_column].isin(fold.fit_months)].reset_index(drop=True),
            evaluate=frame[frame[time_column].isin(fold.eval_months)].reset_index(drop=True),
        )


def count_rows_by_month(project: Project, path: Path | None = None) -> dict[int, int]:
    """Row counts per month, reading only the ``month`` column (no labels or features)."""
    time_column = project.features.time.name
    table = pq.read_table(_processed_path(project, path), columns=[time_column])
    counts = table.column(time_column).to_pandas().value_counts().sort_index()
    return {int(month): int(count) for month, count in counts.items()}


def _current_commit(root: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() or None


def unlock_test(project: Project, *, reason: str) -> dict[str, Any]:
    """Check the test-lock conditions and append an entry to the access log.

    Conditions: the unlock environment variable is set to ``"1"``, a frozen manifest exists
    (written once the model, calibrator and decision policy are frozen), every file it lists
    still has its frozen SHA-256 (a changed or missing file blocks the unlock), and a non-empty
    reason is given. The log entry records the manifest's hash and every verified file's hash.
    """
    from fraudguard.freeze import FrozenManifestError, verify_manifest

    lock = project.data.test_lock
    if not reason.strip():
        raise ValueError("A reason is required to unlock the test months.")
    if os.environ.get(lock.unlock_env_var) != UNLOCK_VALUE:
        raise TestSetLockedError(
            f"The test months are locked. Set {lock.unlock_env_var}={UNLOCK_VALUE} only for "
            "the final evaluation of a frozen model."
        )
    manifest = project.path(lock.manifest_path)
    if not manifest.is_file():
        raise TestSetLockedError(
            f"No frozen manifest at {lock.manifest_path.as_posix()}. Freeze the model, "
            "calibrator and decision policy before evaluating on the test months."
        )
    try:
        verified = verify_manifest(project)
    except FrozenManifestError as exc:
        raise TestSetLockedError(f"The frozen package failed its hash check: {exc}") from exc
    entry = {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "reason": reason.strip(),
        "manifest": lock.manifest_path.as_posix(),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "verified_files": [
            {"role": item["role"], "path": item["path"], "sha256": item["sha256"]}
            for item in verified["files"]
        ],
        "git_commit": _current_commit(project.root),
    }
    log_path = project.path(lock.access_log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def load_test_frame(project: Project, *, reason: str, path: Path | None = None) -> pd.DataFrame:
    """Load months 6-7 after :func:`unlock_test` succeeds."""
    unlock_test(project, reason=reason)
    months = list(project.data.splits.test_months)
    time_column = project.features.time.name
    frame = pd.read_parquet(_processed_path(project, path), filters=[(time_column, "in", months)])
    return frame.reset_index(drop=True)
