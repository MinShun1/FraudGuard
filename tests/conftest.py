"""Shared fixtures. Unit tests use synthetic data only; nothing here reads the real dataset."""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import pandas as pd
import pytest

from fraudguard.config import Project, load_project
from tests.synthetic import make_applications

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def project() -> Project:
    """The real project configuration (configs/*.yaml)."""
    return load_project(ROOT)


@pytest.fixture
def applications(project: Project) -> pd.DataFrame:
    """2,000 synthetic applications spread over months 0-7."""
    return make_applications(project.features)


@pytest.fixture
def sandbox(project: Project, tmp_path: Path) -> Project:
    """The real configuration, but with every relative path resolved inside ``tmp_path``."""
    return dataclasses.replace(project, root=tmp_path)


@pytest.fixture
def data_project(project: Project, applications: pd.DataFrame, tmp_path: Path) -> Project:
    """The real configs copied into ``tmp_path``, with the synthetic applications as the
    validated Parquet, ordered by month like the real file."""
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    sandboxed = dataclasses.replace(project, root=tmp_path)
    path = sandboxed.path(sandboxed.data.dataset.processed_path)
    path.parent.mkdir(parents=True)
    ordered = applications.sort_values("month", kind="stable").reset_index(drop=True)
    ordered.to_parquet(path, index=False)
    return sandboxed


@pytest.fixture
def frozen_package(data_project: Project) -> dict[str, Path]:
    """Stand-in files for every required role of a frozen package, plus the provenance files
    the manifest hashes (configs are already copied into ``data_project``)."""
    from fraudguard.freeze import PROVENANCE_FILES, REQUIRED_ROLES

    root = data_project.root
    for relative in PROVENANCE_FILES.values():
        path = root / relative
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("stand-in\n", encoding="utf-8")
    package = {}
    for role in REQUIRED_ROLES:
        path = root / "artifacts" / "frozen" / f"{role}.bin"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"frozen {role}".encode())
        package[role] = path
    return package


def with_expected_counts(project: Project, frame: pd.DataFrame) -> Project:
    """Copy of ``project`` whose expectations match ``frame`` (for synthetic ingests).

    The pinned SHA-256 belongs to the real Base.csv, so it is cleared for synthetic data.
    """
    dataset = project.data.dataset.model_copy(
        update={
            "expected_rows": len(frame),
            "expected_columns": frame.shape[1],
            "expected_fraud": int(frame[project.features.target.name].sum()),
            "sha256": None,
        }
    )
    data = project.data.model_copy(update={"dataset": dataset})
    return dataclasses.replace(project, data=data)
