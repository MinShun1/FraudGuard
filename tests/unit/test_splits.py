from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from fraudguard.config import Project
from fraudguard.data.splits import (
    TestSetLockedError,
    assign_split,
    count_rows_by_month,
    iter_development_folds,
    load_development_frame,
    load_test_frame,
    select_split,
)
from fraudguard.freeze import build_manifest, write_manifest


@pytest.fixture
def parquet(sandbox: Project, applications: pd.DataFrame) -> Path:
    path = sandbox.path(sandbox.data.dataset.processed_path)
    path.parent.mkdir(parents=True)
    applications.to_parquet(path, index=False)
    return path


def test_every_month_gets_exactly_one_split(project: Project, applications: pd.DataFrame) -> None:
    labels = assign_split(applications["month"], project)
    expected = {0: "train", 1: "train", 2: "train", 3: "train", 4: "train"}
    expected |= {5: "validation", 6: "test", 7: "test"}
    for month, label in expected.items():
        assert set(labels[applications["month"] == month]) == {label}


def test_development_frame_never_contains_test_months(
    sandbox: Project, parquet: Path, applications: pd.DataFrame
) -> None:
    development = load_development_frame(sandbox)
    assert set(development["month"]) == {0, 1, 2, 3, 4, 5}
    assert len(development) == int((applications["month"] <= 5).sum())


def test_development_frame_can_be_narrowed_to_training_months(
    sandbox: Project, parquet: Path, applications: pd.DataFrame
) -> None:
    training = load_development_frame(sandbox, months=sandbox.data.splits.train_months)
    assert set(training["month"]) == {0, 1, 2, 3, 4}
    assert len(training) == int((applications["month"] <= 4).sum())


@pytest.mark.parametrize("months", [[6], [4, 7], []])
def test_narrowing_cannot_reach_the_test_months(
    sandbox: Project, parquet: Path, months: list[int]
) -> None:
    with pytest.raises(ValueError, match="load_test_frame"):
        load_development_frame(sandbox, months=months)


def test_select_split_refuses_the_test_months(project: Project, applications) -> None:
    validation = select_split(applications, "validation", project)
    assert set(validation["month"]) == {5}
    with pytest.raises(ValueError, match="load_test_frame"):
        select_split(applications, "test", project)


def test_development_folds_move_forward_in_time(project: Project, applications) -> None:
    folds = list(iter_development_folds(applications, project))
    assert [fold.eval_months for fold in folds] == [(3,), (4,)]
    for fold in folds:
        assert fold.fit["month"].max() < fold.evaluate["month"].min()
        assert set(fold.evaluate["month"]) <= {0, 1, 2, 3, 4}


def test_row_counts_by_month(sandbox: Project, parquet: Path, applications) -> None:
    counts = count_rows_by_month(sandbox)
    assert counts == applications["month"].value_counts().sort_index().to_dict()


def test_test_months_stay_locked_without_unlock(
    sandbox: Project, parquet: Path, monkeypatch
) -> None:
    monkeypatch.delenv("FRAUDGUARD_UNLOCK_TEST", raising=False)
    with pytest.raises(TestSetLockedError, match="locked"):
        load_test_frame(sandbox, reason="final evaluation")


def test_test_months_stay_locked_without_frozen_manifest(
    sandbox: Project, parquet: Path, monkeypatch
) -> None:
    monkeypatch.setenv("FRAUDGUARD_UNLOCK_TEST", "1")
    with pytest.raises(TestSetLockedError, match="manifest"):
        load_test_frame(sandbox, reason="final evaluation")


def test_reason_is_required(sandbox: Project, parquet: Path, monkeypatch) -> None:
    monkeypatch.setenv("FRAUDGUARD_UNLOCK_TEST", "1")
    with pytest.raises(ValueError, match="reason"):
        load_test_frame(sandbox, reason="  ")


def test_unlocked_access_returns_test_months_and_is_logged(
    data_project: Project, frozen_package, monkeypatch
) -> None:
    write_manifest(data_project, build_manifest(data_project, frozen_package, git_commit=None))
    monkeypatch.setenv("FRAUDGUARD_UNLOCK_TEST", "1")

    test = load_test_frame(data_project, reason="final evaluation of frozen model")

    assert set(test["month"]) == {6, 7}
    log_path = data_project.path(data_project.data.test_lock.access_log_path)
    entry = json.loads(log_path.read_text("utf-8").splitlines()[-1])
    assert entry["reason"] == "final evaluation of frozen model"
    assert len(entry["manifest_sha256"]) == 64
    assert {item["role"] for item in entry["verified_files"]} >= {
        "champion_pipeline",
        "baseline_model",
        "calibrator",
        "policy",
    }
    assert b"\r\n" not in log_path.read_bytes()


def test_a_file_changed_after_the_freeze_blocks_the_unlock(
    data_project: Project, frozen_package, monkeypatch
) -> None:
    write_manifest(data_project, build_manifest(data_project, frozen_package, git_commit=None))
    frozen_package["calibrator"].write_bytes(b"refitted after the freeze")
    monkeypatch.setenv("FRAUDGUARD_UNLOCK_TEST", "1")
    with pytest.raises(TestSetLockedError, match="hash check"):
        load_test_frame(data_project, reason="final evaluation")
    assert not data_project.path(data_project.data.test_lock.access_log_path).exists()
