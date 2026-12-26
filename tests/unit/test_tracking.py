"""Local MLflow tracking: runs land in the project's SQLite store with every required tag."""

from __future__ import annotations

import os

import pytest

from fraudguard.config import Project
from fraudguard.tracking import REQUIRED_TAGS, Tracker


def test_runs_are_stored_with_every_required_tag(data_project: Project) -> None:
    tracker = Tracker(data_project)
    run_id = tracker.log_run(
        "lightgbm/s2/trial0",
        tags={"stage": "stage_b", "model_type": "lightgbm", "strategy": "s2"},
        params={"num_leaves": 31, "choice": {"class_weighting": "balanced"}},
        metrics={"mean_recall_at_fpr": 0.55, "missing": None},
    )
    run = tracker.client.get_run(run_id)
    assert set(REQUIRED_TAGS) <= set(run.data.tags)
    assert run.data.params["choice.class_weighting"] == "balanced"
    assert run.data.metrics == {"mean_recall_at_fpr": 0.55}
    assert data_project.path("artifacts/mlflow/mlflow.db").is_file()
    assert os.environ.get("MLFLOW_DISABLE_TELEMETRY", "").lower() in {"true", "1"}
    # A second tracker reuses the same experiment.
    assert Tracker(data_project).experiment_id == tracker.experiment_id


def test_a_run_without_its_stage_is_refused(data_project: Project) -> None:
    tracker = Tracker(data_project)
    with pytest.raises(ValueError, match="stage"):
        tracker.log_run("untagged", tags={"model_type": "knn", "strategy": "s1"})
