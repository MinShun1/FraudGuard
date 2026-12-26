"""Timing pilot: planned sizes, jobs, projections, budget rules and runs on synthetic data."""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fraudguard.config import Project
from fraudguard.models import pilot
from fraudguard.models.pilot import (
    Curve,
    Measurement,
    MonthCounts,
    compute_budget,
    pilot_jobs,
    pilot_months,
    planned_sizes,
    project_jobs,
    run_pilot,
    run_pilot_job,
    search_estimate,
    stratified_sample,
    training_month_counts,
)
from fraudguard.resources import MIB, STATUS_OK, StartDecision
from fraudguard.training_config import MODEL_TYPES, load_training_config
from tests.conftest import ROOT

EXPECTED_DETAILS = {
    "train_rows",
    "train_fraud",
    "eval_rows",
    "n_features",
    "fit_seconds",
    "predict_seconds",
    "iterations",
    "load_seconds",
    "rss_after_load",
    "rows_loaded",
    "load_peak_bytes",
    "model_peak_bytes",
}


@pytest.fixture
def pilot_project(project: Project, applications: pd.DataFrame, tmp_path: Path) -> Project:
    """The real configs (pilot sizes shrunk) under tmp_path, with synthetic data as Parquet."""
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    training_path = tmp_path / "configs" / "training.yaml"
    raw = yaml.safe_load(training_path.read_text("utf-8"))
    raw["pilot"]["stage_a_sizes"] = [100, 200]
    raw["pilot"]["worst_case_sizes"] = [100, 200]
    training_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    sandbox = dataclasses.replace(project, root=tmp_path)
    path = sandbox.path(sandbox.data.dataset.processed_path)
    path.parent.mkdir(parents=True)
    applications.to_parquet(path, index=False)
    return sandbox


def _uniform_counts(rows: int, fraud: int) -> dict[int, MonthCounts]:
    return {month: MonthCounts(rows=rows, fraud=fraud) for month in range(5)}


def test_counts_cover_the_training_months_only(pilot_project: Project, applications) -> None:
    counts = training_month_counts(pilot_project)
    assert set(counts) == {0, 1, 2, 3, 4}
    for month, value in counts.items():
        rows = applications[applications["month"] == month]
        assert value == MonthCounts(rows=len(rows), fraud=int(rows["fraud_bool"].sum()))


def test_planned_sizes_follow_the_approved_rules(project: Project) -> None:
    config = load_training_config(project)
    sizes = planned_sizes(config, project, _uniform_counts(1000, 20), dict.fromkeys(range(8), 1000))
    # Fold 1 fits months 0-2 (3,000 rows, 60 fraud); fold 2 fits months 0-3 (4,000, 80).
    assert sizes["stage_a_fold1"] == 60 + 735
    assert sizes["stage_a_fold2"] == 80 + 980
    assert (sizes["s1_fold1"], sizes["s2_fold1"], sizes["s3_fold1"]) == (180, 3000, 60 * 21)
    assert (sizes["s1_fold2"], sizes["s2_fold2"], sizes["s3_fold2"]) == (240, 4000, 80 * 21)
    assert sizes["stability"] == 4000
    assert (sizes["stage_c_s1"], sizes["stage_c_s2"], sizes["stage_c_s3"]) == (300, 5000, 2100)
    assert sizes["legacy_months_0_4"] == 400  # 2x legitimate, SMOTE doubles the fraud
    assert sizes["eval_fold1"] == sizes["eval_fold2"] == sizes["eval_validation"] == 1000
    # Rows each job loads: months 0-3 (fold 1), 0-4 (fold 2), 0-5 (Stage C).
    assert (sizes["loaded_fold1"], sizes["loaded_fold2"], sizes["loaded_stage_c"]) == (
        4000,
        5000,
        6000,
    )


def test_pilot_loads_fold_2_and_never_month_5(project: Project) -> None:
    assert pilot_months(project, 2) == (0, 1, 2, 3, 4)


def test_pilot_jobs_cover_every_type(project: Project) -> None:
    config = load_training_config(project)
    jobs = pilot_jobs(config, project, _uniform_counts(150_000, 1_500))
    assert len(jobs) == 2 * 2 * len(MODEL_TYPES) + 1
    configurations = {job["configuration"] for job in jobs}
    for model_type in MODEL_TYPES:
        assert {f"stage_a/{model_type}", f"worst_case/{model_type}"} <= configurations
    worst_lightgbm = next(j for j in jobs if j["configuration"] == "worst_case/lightgbm")
    assert worst_lightgbm["eval_every_round"] and worst_lightgbm["sample_weight"]
    assert worst_lightgbm["fraud_share"] == pytest.approx(0.01)
    stage_a = next(j for j in jobs if j["configuration"] == "stage_a/knn")
    assert stage_a["fraud_share"] == pytest.approx(6_000 / (6_000 + 148_500))
    assert stage_a["params"] == {"n_neighbors": 5, "weights": "distance"}


def test_pilot_sizes_must_fit_the_fold(project: Project) -> None:
    config = load_training_config(project)
    with pytest.raises(ValueError, match="Stage A sample"):
        pilot_jobs(config, project, _uniform_counts(10_000, 100))


def test_stratified_sample_is_exact_and_reproducible() -> None:
    labels = np.array([1] * 50 + [0] * 950)
    first = stratified_sample(labels, 200, 0.1, np.random.default_rng(3))
    second = stratified_sample(labels, 200, 0.1, np.random.default_rng(3))
    np.testing.assert_array_equal(first, second)
    assert len(first) == 200 and labels[first].sum() == 20
    with pytest.raises(ValueError, match="cannot draw"):
        stratified_sample(labels, 200, 0.5, np.random.default_rng(3))


def test_search_budget_rules(project: Project) -> None:
    tuning = load_training_config(project).tuning
    fast = search_estimate(60, tuning)  # 45 trials would start within 45 minutes: capped at 25
    assert (fast["trials"], fast["search_seconds"], fast["limit_extended"]) == (25, 1500, False)
    medium = search_estimate(200, tuning)  # 14 trials start before the limit; the last finishes
    assert (medium["trials"], medium["limit_extended"]) == (14, False)
    slow = search_estimate(600, tuning)  # only 5 would start: the limit extends to 10 trials
    assert (slow["trials"], slow["search_seconds"], slow["limit_extended"]) == (10, 6000, True)


def _measurement(configuration: str, rows: int, peak_mb: float, fit: float) -> Measurement:
    return Measurement(
        configuration=configuration,
        kind=configuration.split("/")[0],
        model_type=configuration.split("/")[-1],
        requested_rows=rows,
        status=STATUS_OK,
        wall_seconds=fit + 3,
        peak_bytes=int(peak_mb * MIB),
        sampled_peak_bytes=int(peak_mb * MIB),
        os_peak_bytes=int(peak_mb * MIB),
        budget_bytes=0,
        available_before=0,
        details={
            "train_rows": rows,
            "train_fraud": rows // 100,
            "eval_rows": 1000,
            "n_features": 30,
            "fit_seconds": fit,
            "predict_seconds": 1.0,
            "iterations": None,
            "load_seconds": 2.0,
            "rss_after_load": int(300 * MIB),
            "rows_loaded": 5000,
            "load_peak_bytes": int(300 * MIB),
            "model_peak_bytes": int(peak_mb * MIB),
        },
        error=None,
    )


def test_job_peak_is_the_larger_phase() -> None:
    curve = Curve(
        rows=[100, 300],
        model_peaks=[int(400 * MIB), int(420 * MIB)],
        fit=[1.0, 3.0],
        predict=[1.0, 1.0],
        load=2.0,
        load_peak=int(1000 * MIB),
        rows_loaded=5000,
        eval_rows=1000,
        base=int(300 * MIB),
    )
    # Loading dominates at small sizes and scales with the rows loaded.
    assert curve.peak(300, 6000, 1.0) == pytest.approx(1200 * MIB, rel=1e-6)
    # Far beyond the measured sizes the model phase dominates: 390 + 0.1 x 20,000 MB.
    assert curve.peak(20_000, 5000, 1.3) == pytest.approx(2390 * MIB * 1.3, rel=1e-6)


def test_projections_and_budget(project: Project) -> None:
    config = load_training_config(project)
    sizes = planned_sizes(config, project, _uniform_counts(1000, 20), dict.fromkeys(range(8), 1000))
    measurements = []
    for model_type in MODEL_TYPES:
        for kind in ("stage_a", "worst_case"):
            # Peak 400 MB + 0.1 MB per row; fit 0.01 s per row.
            for rows in (100, 300):
                measurements.append(
                    _measurement(f"{kind}/{model_type}", rows, 400 + 0.1 * rows, 0.01 * rows)
                )
    measurements.append(_measurement("legacy_reference", 200, 500, 4.0))
    projections = project_jobs(config, sizes, measurements, factor=1.3)
    knn = projections["types"]["knn"]
    # Stage C S2 trains on 5,000 rows: (400 + 500) MB x 1.3.
    assert knn["stage_c"]["s2"]["peak"] == pytest.approx(900 * 1.3 * MIB)
    # One S2 trial = both folds: (2 + 30 + 1) + (2 + 40 + 1) seconds.
    assert knn["stage_b"]["s2"]["trial_seconds"] == pytest.approx(76)
    assert knn["max_peak"] == pytest.approx(knn["stage_c"]["s2"]["peak"])
    budget = compute_budget(config, projections)
    for low, high in budget["ranges_seconds"].values():
        assert 0 < low <= high
    assert budget["total_seconds"][0] <= budget["total_seconds"][1]


@pytest.mark.parametrize(
    ("configuration", "params"),
    [
        ("stage_a/logistic_regression", {"max_iter": 200, "class_weight": "balanced"}),
        ("stage_a/knn", {"n_neighbors": 5, "weights": "distance"}),
        ("worst_case/lightgbm", {"n_estimators": 20, "num_leaves": 15, "subsample_freq": 1}),
        ("worst_case/catboost", {"iterations": 20, "depth": 4, "eval_metric": "AUC"}),
        ("legacy_reference", {"iterations": 20, "depth": 4, "class_weights": [1, 10]}),
    ],
)
def test_a_job_returns_timings_and_sizes_only(
    pilot_project: Project, configuration: str, params: dict
) -> None:
    config = load_training_config(pilot_project)
    counts = training_month_counts(pilot_project)
    job = next(
        j for j in pilot_jobs(config, pilot_project, counts) if j["configuration"] == configuration
    )
    details = run_pilot_job(job | {"params": params, "threads": 1})
    assert set(details) == EXPECTED_DETAILS
    assert details["train_rows"] > 0 and details["eval_rows"] > 0
    assert details["fit_seconds"] >= 0 and details["predict_seconds"] >= 0


def test_a_memory_refusal_stops_the_pilot_and_is_reported(
    pilot_project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    refusal = StartDecision(False, "projected peak 9.00 GB exceeds the memory budget", 0, 0, None)
    monkeypatch.setattr(pilot, "check_can_start", lambda *args, **kwargs: refusal)

    def never(*args, **kwargs):
        raise AssertionError("no job may start after a refusal")

    monkeypatch.setattr(pilot, "run_monitored", never)
    report = run_pilot(pilot_project, log=lambda line: None)

    assert report["status"] == "stopped"
    assert "exceeds the memory budget" in report["stop_reason"]
    assert report["measurements"] == []
    markdown = (pilot_project.path("reports/models/timing_pilot.md")).read_text("utf-8")
    assert "stop and ask" in markdown
    assert "Month 5 and the test months 6-7 were not loaded" in markdown
    assert "No model performance" in markdown
    assert b"\r\n" not in pilot_project.path("reports/models/timing_pilot.json").read_bytes()
