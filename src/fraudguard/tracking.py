"""Local experiment tracking with MLflow (Phase 2 plan, section 5).

Runs go to a SQLite database under ``artifacts/mlflow/`` (git-ignored); there is no server.
Usage telemetry is switched off when ``fraudguard`` is imported. Every run carries the required
tags: its stage, model type and strategy, the git commit, the pinned data SHA-256 and the
training-configuration and lockfile hashes. The MLflow server, PostgreSQL, aliases and the
promotion workflow come in Phase 3.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from fraudguard.config import Project
from fraudguard.provenance import provenance

DEFAULT_ROOT = Path("artifacts/mlflow")
EXPERIMENT = "fraudguard-phase2"
REQUIRED_TAGS: tuple[str, ...] = (
    "stage",
    "model_type",
    "strategy",
    "git_commit",
    "dataset_sha256",
    "training_config_sha256",
    "uv_lock_sha256",
)


def _flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat |= _flatten(value, f"{name}.")
        else:
            flat[name] = str(value)
    return flat


class Tracker:
    """Logs finished jobs as MLflow runs in the project's local store."""

    def __init__(
        self, project: Project, *, root: Path = DEFAULT_ROOT, experiment: str = EXPERIMENT
    ) -> None:
        from mlflow.tracking import MlflowClient

        directory = project.path(root)
        directory.mkdir(parents=True, exist_ok=True)
        self.uri = f"sqlite:///{(directory / 'mlflow.db').as_posix()}"
        self.client = MlflowClient(tracking_uri=self.uri)
        existing = self.client.get_experiment_by_name(experiment)
        self.experiment_id = (
            existing.experiment_id
            if existing is not None
            else self.client.create_experiment(
                experiment, artifact_location=(directory / "artifacts").as_uri()
            )
        )
        record = provenance(project)
        self.base_tags = {
            "git_commit": str(record["git_commit"]),
            "uncommitted_changes": str(record["uncommitted_changes"]),
            "dataset_sha256": str(record["dataset_sha256"]),
            "training_config_sha256": str(record["training_config_sha256"]),
            "uv_lock_sha256": str(record["uv_lock_sha256"]),
        }

    def log_run(
        self,
        name: str,
        *,
        tags: Mapping[str, Any],
        params: Mapping[str, Any] | None = None,
        metrics: Mapping[str, float | None] | None = None,
        artifacts: Iterable[Path] = (),
    ) -> str:
        """Record one finished job; returns the run id."""
        from mlflow.entities import Metric, Param, RunTag

        all_tags = self.base_tags | {key: str(value) for key, value in tags.items()}
        missing = [tag for tag in REQUIRED_TAGS if tag not in all_tags]
        if missing:
            raise ValueError(f"run {name!r} lacks required tags {missing}")
        run = self.client.create_run(
            self.experiment_id,
            run_name=name,
            tags=all_tags,
        )
        run_id = run.info.run_id
        flat_params = _flatten(params or {})
        clean_metrics = {
            key: float(value)
            for key, value in (metrics or {}).items()
            if value is not None and not math.isnan(float(value))
        }
        self.client.log_batch(
            run_id,
            params=[Param(key, value) for key, value in flat_params.items()],
            metrics=[Metric(key, value, 0, 0) for key, value in clean_metrics.items()],
            tags=[RunTag("mlflow.source.name", "fraudguard")],
        )
        for path in artifacts:
            self.client.log_artifact(run_id, str(path))
        self.client.set_terminated(run_id)
        return run_id
