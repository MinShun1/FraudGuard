"""Saved pipelines with metadata (Phase 2 plan, section 5; milestone M4).

Only the finalists and the champion are saved. CatBoost models use their own format
(``model.cbm``); everything else, including the preprocessor and any prior correction, is
saved with joblib (``pipeline.joblib``). Each saved pipeline has a ``metadata.json``: version,
timestamps, model type and strategy, parameters, features, preprocessing recipe and its
pre-registered step count, the probability label, the measured inference latency, training
rows, metrics, and provenance. Loading re-checks every file's SHA-256 against the metadata.

joblib files are Python pickles: load only files this project saved locally.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudguard.config import Project
from fraudguard.features.pipeline import SYNTHETIC_OVERSAMPLING, pipeline_steps, recipe_for
from fraudguard.models.families import threads_only
from fraudguard.models.strategies import StrategyChoice, TrainedPipeline
from fraudguard.provenance import provenance
from fraudguard.training_config import LatencyConfig, TrainingConfig

METADATA_FILE = "metadata.json"
PIPELINE_FILE = "pipeline.joblib"
CATBOOST_FILE = "model.cbm"
METADATA_FORMAT = 1


class ArtifactIntegrityError(RuntimeError):
    """A saved pipeline's files do not match the hashes in its metadata."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure_latency(
    pipeline: TrainedPipeline, frame: pd.DataFrame, settings: LatencyConfig, *, threads: int
) -> dict[str, Any]:
    """Median end-to-end scoring time of a fixed, seeded sample (protocol A1.10)."""
    rows = min(settings.rows, len(frame))
    rng = np.random.default_rng(settings.seed)
    sample = frame.iloc[np.sort(rng.choice(len(frame), size=rows, replace=False))]
    timings = []
    with threads_only(threads):
        for _ in range(settings.warmup):
            pipeline.predict_scores(sample)
        for _ in range(settings.repeats):
            started = time.perf_counter()
            pipeline.predict_scores(sample)
            timings.append(time.perf_counter() - started)
    median = statistics.median(timings)
    return {
        "ms_per_1000_rows": median * 1000 / rows * 1000,
        "rows": rows,
        "repeats": settings.repeats,
        "warmup": settings.warmup,
        "seed": settings.seed,
        "threads": threads,
    }


def build_metadata(
    pipeline: TrainedPipeline,
    *,
    name: str,
    stage: str,
    choice: StrategyChoice,
    params: dict[str, Any],
    project: Project,
    config: TrainingConfig,
    training: dict[str, Any],
    metrics: dict[str, Any],
    latency: dict[str, Any],
) -> dict[str, Any]:
    """The metadata of one saved pipeline (JSON-ready)."""
    created = datetime.now(UTC)
    _, recipe = recipe_for(pipeline.model_type, pipeline.strategy, config)
    return {
        "format": METADATA_FORMAT,
        "name": name,
        "model_version": f"{name}-{created:%Y%m%dT%H%M%SZ}",
        "created_utc": created.isoformat(timespec="seconds"),
        "stage": stage,
        "model_type": pipeline.model_type,
        "strategy": pipeline.strategy,
        "choice": choice.as_dict(),
        "params": params,
        "probability_label": pipeline.probability_label,
        "log_beta": pipeline.log_beta,
        "features": pipeline.columns,
        "missing_codes": pipeline.missing_codes,
        "recipe": recipe,
        "preprocessing_steps": pipeline_steps(pipeline.model_type, pipeline.strategy, config),
        "synthetic_oversampling": pipeline.strategy in SYNTHETIC_OVERSAMPLING,
        "latency": latency,
        "training": training,
        "metrics": metrics,
        "provenance": provenance(project),
    }


def save_pipeline(directory: Path, pipeline: TrainedPipeline, metadata: dict[str, Any]) -> Path:
    """Save the pipeline and its metadata (with file hashes) into ``directory``."""
    import joblib

    directory.mkdir(parents=True, exist_ok=True)
    stored = pipeline
    files = []
    if pipeline.model_type == "catboost":
        pipeline.model.save_model(str(directory / CATBOOST_FILE))
        stored = dataclasses.replace(pipeline, model=None)
        files.append(CATBOOST_FILE)
    joblib.dump(stored, directory / PIPELINE_FILE)
    files.append(PIPELINE_FILE)
    record = metadata | {"files": {name: _sha256(directory / name) for name in files}}
    path = directory / METADATA_FILE
    path.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return path


def load_pipeline(directory: Path) -> tuple[TrainedPipeline, dict[str, Any]]:
    """Load a saved pipeline after checking its files against the metadata's hashes."""
    import joblib

    metadata = json.loads((directory / METADATA_FILE).read_text("utf-8"))
    for name, expected in metadata["files"].items():
        if not (directory / name).is_file() or _sha256(directory / name) != expected:
            raise ArtifactIntegrityError(f"{name} in {directory.name} does not match its metadata")
    pipeline: TrainedPipeline = joblib.load(directory / PIPELINE_FILE)
    if pipeline.model_type == "catboost":
        from catboost import CatBoostClassifier

        model = CatBoostClassifier()
        model.load_model(str(directory / CATBOOST_FILE))
        pipeline = dataclasses.replace(pipeline, model=model)
    return pipeline, metadata
