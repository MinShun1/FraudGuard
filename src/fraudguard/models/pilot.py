"""Timing and peak-memory pilot (milestone M1 of the Phase 2 plan).

The pilot measures how long each model type takes to train and how much memory it needs, so
that every planned Phase 2 job can be checked against the memory budget before it runs and the
compute budget can be set. It reads development fold 2 only (fit months 0-3, evaluation month
4): month 5 and the test months 6-7 are never returned to its code. Models are fitted and asked
for scores only to time those steps. No score or metric leaves the job process, so the report
contains no model performance.

Three configurations are measured:

- ``stage_a/<type>``: the notebook's settings at the Stage A class mix (all fraud plus 25% of the
  legitimate rows), at two training sizes;
- ``worst_case/<type>``: the most expensive point of the type's search space at the natural
  class mix, with balanced weights and, for the boosting libraries, a full evaluation set scored
  every round without early stopping, at two training sizes;
- ``legacy_reference``: the original recipe (undersampling, encoders, SMOTE, CatBoost depth 10)
  at its own size on fold 2.

Every job runs in its own child process under the memory watchdog (``fraudguard.resources``).
Memory is measured per phase (loading the data; sampling, fitting and scoring), because at small
sizes the loading peak hides the model's growth. A planned job's projected peak is the larger
phase, each scaled linearly (loading by rows loaded, the model phase by training rows), times
the configured safety factor; times use straight lines in training rows, without the factor. A
memory
refusal, a memory abort or a failure stops the pilot (stop and ask). A job that exceeds the time
limit is recorded, and the larger size of that configuration is not attempted.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from fraudguard.config import Project, load_project
from fraudguard.data.lean import to_lean_dtypes
from fraudguard.data.splits import count_rows_by_month, load_development_frame
from fraudguard.models.families import (
    accepts_sample_weight,
    build_estimator,
    predict_scores,
    threads_only,
)
from fraudguard.resources import (
    MIB,
    STATUS_ABORTED_TIME,
    STATUS_OK,
    MemoryPolicy,
    PeakSampler,
    available_memory,
    check_can_start,
    gib,
    memory_budget,
    own_peak_bytes,
    project_linear,
    run_monitored,
)
from fraudguard.training_config import (
    MODEL_TYPES,
    NATIVE_TYPES,
    TrainingConfig,
    TuningConfig,
    load_training_config,
)

REPORT_DIR = Path("reports/models")
LOG_PATH = Path("artifacts/pilot/pilot.log")
STRATEGIES: tuple[str, ...] = ("s1", "s2", "s3")
STRATEGY_NAMES = {"s1": "S1 original recipe", "s2": "S2 full data", "s3": "S3 undersampled"}
NOT_RUN = "not run: a smaller size exceeded the time limit"
LIBRARIES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scikit-learn",
    "catboost",
    "lightgbm",
    "xgboost",
    "imbalanced-learn",
    "category-encoders",
    "psutil",
)


# ------------------------------------------------------------------------- sizes and jobs


@dataclass(frozen=True)
class MonthCounts:
    rows: int
    fraud: int


def training_month_counts(project: Project) -> dict[int, MonthCounts]:
    """Rows and fraud cases per training month, reading only the month and label columns."""
    time_column, target = project.features.time.name, project.features.target.name
    frame = load_development_frame(
        project, months=project.data.splits.train_months, columns=[target]
    )
    grouped = frame.groupby(time_column)[target].agg(["size", "sum"])
    return {
        int(month): MonthCounts(rows=int(row["size"]), fraud=int(row["sum"]))
        for month, row in grouped.iterrows()
    }


def _total(counts: dict[int, MonthCounts], months: tuple[int, ...], field: str) -> int:
    return sum(getattr(counts[month], field) for month in months)


def planned_sizes(
    config: TrainingConfig,
    project: Project,
    counts: dict[int, MonthCounts],
    month_rows: dict[int, int],
) -> dict[str, int]:
    """Training and evaluation rows of every planned Phase 2 job (worst case where tuned)."""
    s1 = config.strategies.s1_original_corrected
    largest_s3 = 1 + max(config.strategies.s3_undersampled_corrected.legitimate_per_fraud_options)
    fraction = config.stage_a.sample.legitimate_fraction
    sizes: dict[str, int] = {}
    for number, fold in enumerate(project.data.development_folds, start=1):
        rows = _total(counts, fold.fit_months, "rows")
        fraud = _total(counts, fold.fit_months, "fraud")
        sizes[f"stage_a_fold{number}"] = fraud + round(fraction * (rows - fraud))
        sizes[f"s1_fold{number}"] = fraud * (1 + s1.legitimate_per_fraud)
        sizes[f"s2_fold{number}"] = rows
        sizes[f"s3_fold{number}"] = fraud * largest_s3
        sizes[f"eval_fold{number}"] = sum(month_rows[month] for month in fold.eval_months)
        sizes[f"loaded_fold{number}"] = sum(
            month_rows[month] for month in {*fold.fit_months, *fold.eval_months}
        )
    stability = project.data.development_folds[config.stage_a.stability_check.fold - 1]
    sizes["stability"] = _total(counts, stability.fit_months, "rows")
    train = project.data.splits.train_months
    rows, fraud = _total(counts, train, "rows"), _total(counts, train, "fraud")
    sizes["stage_c_s1"] = fraud * (1 + s1.legitimate_per_fraud)
    sizes["stage_c_s2"] = rows
    sizes["stage_c_s3"] = fraud * largest_s3
    # After SMOTE the legacy recipe holds 2x fraud legitimate rows and as many (partly synthetic)
    # fraud rows.
    sizes["legacy_months_0_4"] = 2 * fraud * config.legacy_reference.legitimate_per_fraud
    sizes["eval_validation"] = sum(month_rows[m] for m in project.data.splits.validation_months)
    # Stage C and the legacy reference train on months 0-4 and score month 5.
    sizes["loaded_stage_c"] = sum(month_rows[m] for m in project.data.splits.development_months)
    return sizes


def pilot_months(project: Project, fold_number: int) -> tuple[int, ...]:
    """Months the pilot loads: the fit and evaluation months of one development fold."""
    fold = project.data.development_folds[fold_number - 1]
    return tuple(sorted({*fold.fit_months, *fold.eval_months}))


def pilot_jobs(
    config: TrainingConfig, project: Project, counts: dict[int, MonthCounts]
) -> list[dict[str, Any]]:
    """Every pilot measurement, smallest size first within each configuration."""
    fold = project.data.development_folds[config.pilot.fold - 1]
    rows = _total(counts, fold.fit_months, "rows")
    fraud = _total(counts, fold.fit_months, "fraud")
    stage_a_rows = fraud + round(config.stage_a.sample.legitimate_fraction * (rows - fraud))
    if max(config.pilot.stage_a_sizes) > stage_a_rows:
        raise ValueError(f"pilot.stage_a_sizes exceed the fold's Stage A sample ({stage_a_rows})")
    if max(config.pilot.worst_case_sizes) > rows:
        raise ValueError(f"pilot.worst_case_sizes exceed the fold's fit rows ({rows})")
    shared = {
        "root": str(project.root),
        "fold": config.pilot.fold,
        "seed": config.pilot.seed,
        "threads": config.threads,
        "working_memory_mb": config.resources.sklearn_working_memory_mb,
    }
    jobs: list[dict[str, Any]] = []
    for model_type in MODEL_TYPES:
        settings = config.model_types[model_type]
        for size in config.pilot.stage_a_sizes:
            jobs.append(
                shared
                | {
                    "configuration": f"stage_a/{model_type}",
                    "kind": "stage_a",
                    "model_type": model_type,
                    "params": dict(settings.stage_a_params),
                    "preprocessing": settings.preprocessing,
                    "missing_codes": config.stage_a.missing_codes,
                    "train_rows": size,
                    "fraud_share": fraud / stage_a_rows,
                    "sample_weight": False,
                    "eval_every_round": False,
                }
            )
    for model_type in MODEL_TYPES:
        settings = config.model_types[model_type]
        for size in config.pilot.worst_case_sizes:
            jobs.append(
                shared
                | {
                    "configuration": f"worst_case/{model_type}",
                    "kind": "worst_case",
                    "model_type": model_type,
                    "params": dict(settings.worst_case_params),
                    "preprocessing": settings.preprocessing,
                    "missing_codes": "mapped",
                    "train_rows": size,
                    "fraud_share": fraud / rows,
                    "sample_weight": True,
                    "eval_every_round": model_type in NATIVE_TYPES,
                }
            )
    legacy = config.legacy_reference
    jobs.append(
        shared
        | {
            "configuration": "legacy_reference",
            "kind": "legacy_reference",
            "model_type": legacy.model_type,
            "params": dict(legacy.params),
            "preprocessing": "legacy",
            "missing_codes": legacy.missing_codes,
            "train_rows": None,
            "fraud_share": None,
            "sample_weight": False,
            "eval_every_round": False,
        }
    )
    return jobs


def stratified_sample(
    labels: np.ndarray, n_rows: int, fraud_share: float, rng: np.random.Generator
) -> np.ndarray:
    """Sorted row positions: ``round(n_rows * fraud_share)`` fraud rows, the rest legitimate."""
    fraud = np.flatnonzero(labels == 1)
    legitimate = np.flatnonzero(labels == 0)
    n_fraud = round(n_rows * fraud_share)
    n_legitimate = n_rows - n_fraud
    if not (1 <= n_fraud <= len(fraud) and 1 <= n_legitimate <= len(legitimate)):
        raise ValueError(
            f"cannot draw {n_fraud} fraud and {n_legitimate} legitimate rows from "
            f"{len(fraud)} and {len(legitimate)}"
        )
    chosen = np.concatenate(
        [
            rng.choice(fraud, n_fraud, replace=False),
            rng.choice(legitimate, n_legitimate, replace=False),
        ]
    )
    return np.sort(chosen)


# ------------------------------------------------------------------- child-process work


def _sklearn_preprocessor(kind: str, numeric: list[str], categorical: list[str]) -> Any:
    """Median imputation with missing flags, one-hot categories, optional RobustScaler."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, RobustScaler

    steps: list[Any] = [SimpleImputer(strategy="median", add_indicator=True)]
    if kind == "impute_onehot_scale":
        steps.append(RobustScaler())
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    return ColumnTransformer(
        [("numeric", make_pipeline(*steps), numeric), ("categorical", encoder, categorical)],
        sparse_threshold=0.0,
    )


def _eval_every_round(model_type: str, features: pd.DataFrame, labels: np.ndarray) -> dict:
    """Fit arguments that score an evaluation set every round, with no early stopping."""
    if model_type == "catboost":
        return {"eval_set": (features, labels), "use_best_model": False}
    if model_type == "lightgbm":
        return {"eval_set": [(features, labels)], "eval_metric": "auc"}
    return {"eval_set": [(features, labels)], "verbose": False}


def _iterations(model_type: str, model: Any) -> int | None:
    if model_type == "catboost":
        return int(model.tree_count_)
    if model_type == "lightgbm":
        return int(model.booster_.current_iteration())
    if model_type == "xgboost":
        return int(model.get_booster().num_boosted_rounds())
    return None


def _fit_and_score(
    spec: dict[str, Any],
    train_features: pd.DataFrame,
    train_labels: np.ndarray,
    eval_features: pd.DataFrame,
    eval_labels: np.ndarray,
) -> dict[str, Any]:
    model_type = spec["model_type"]
    native = spec["preprocessing"] == "native"
    categorical = [
        name
        for name in train_features.columns
        if isinstance(train_features[name].dtype, pd.CategoricalDtype)
    ]
    begin = time.perf_counter()
    transformer = None
    if native:
        train_inputs: Any = train_features
    else:
        numeric = [name for name in train_features.columns if name not in categorical]
        transformer = _sklearn_preprocessor(spec["preprocessing"], numeric, categorical)
        train_inputs = transformer.fit_transform(train_features)
    model = build_estimator(
        model_type, spec["params"], seed=int(spec["seed"]), threads=int(spec["threads"])
    )
    fit_kwargs: dict[str, Any] = {}
    if spec["sample_weight"] and accepts_sample_weight(model_type):
        from sklearn.utils.class_weight import compute_sample_weight

        fit_kwargs["sample_weight"] = compute_sample_weight("balanced", train_labels)
    if native and model_type == "catboost":
        fit_kwargs["cat_features"] = categorical
    if native and spec["eval_every_round"]:
        fit_kwargs |= _eval_every_round(model_type, eval_features, eval_labels)
    model.fit(train_inputs, train_labels, **fit_kwargs)
    fitted = time.perf_counter()
    eval_inputs = eval_features if transformer is None else transformer.transform(eval_features)
    predict_scores(model_type, model, eval_inputs)
    scored = time.perf_counter()
    return {
        "train_rows": len(train_labels),
        "train_fraud": int(train_labels.sum()),
        "eval_rows": len(eval_labels),
        "n_features": int(train_inputs.shape[1]),
        "fit_seconds": fitted - begin,
        "predict_seconds": scored - fitted,
        "iterations": _iterations(model_type, model),
    }


def _as_text(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return frame.astype(dict.fromkeys(columns, "object"))


def _fit_and_score_legacy(
    spec: dict[str, Any],
    config: TrainingConfig,
    fit_features: pd.DataFrame,
    fit_labels: np.ndarray,
    eval_features: pd.DataFrame,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """The original recipe: undersample, encode, scale, SMOTE, CatBoost (timing only)."""
    from category_encoders import TargetEncoder
    from imblearn.over_sampling import SMOTE
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, RobustScaler

    legacy = config.legacy_reference
    fraud = np.flatnonzero(fit_labels == 1)
    legitimate = rng.choice(
        np.flatnonzero(fit_labels == 0), legacy.legitimate_per_fraud * len(fraud), replace=False
    )
    chosen = np.sort(np.concatenate([fraud, legitimate]))
    target_columns = list(legacy.target_encoded_columns)
    one_hot_columns = list(legacy.one_hot_columns)
    encoded = target_columns + one_hot_columns
    begin = time.perf_counter()
    encoder = make_pipeline(
        ColumnTransformer(
            [
                ("target", TargetEncoder(cols=target_columns), target_columns),
                (
                    "one_hot",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    one_hot_columns,
                ),
            ],
            remainder="passthrough",
            sparse_threshold=0.0,
        ),
        RobustScaler(),
    )
    train_inputs = encoder.fit_transform(
        _as_text(fit_features.iloc[chosen], encoded), fit_labels[chosen]
    )
    rows, labels = SMOTE(random_state=legacy.smote_seed).fit_resample(
        train_inputs, fit_labels[chosen]
    )
    model = build_estimator(
        "catboost", legacy.params, seed=int(spec["seed"]), threads=int(spec["threads"])
    )
    model.fit(rows, labels)
    fitted = time.perf_counter()
    predict_scores("catboost", model, encoder.transform(_as_text(eval_features, encoded)))
    scored = time.perf_counter()
    return {
        "train_rows": len(labels),
        "train_fraud": int(np.asarray(labels).sum()),
        "eval_rows": len(eval_features),
        "n_features": int(rows.shape[1]),
        "fit_seconds": fitted - begin,
        "predict_seconds": scored - fitted,
        "iterations": int(model.tree_count_),
    }


def run_pilot_job(spec: dict[str, Any]) -> dict[str, Any]:
    """Child-process entry point for one measurement. Returns timings and sizes only.

    Memory is recorded per phase: ``load_peak_bytes`` is the process's peak once the data is
    loaded and split; ``model_peak_bytes`` is its peak while sampling, fitting and scoring. At
    small sizes the loading phase usually dominates, so only the model phase shows how memory
    grows with training rows.
    """
    import sklearn

    started = time.perf_counter()
    sklearn.set_config(working_memory=int(spec["working_memory_mb"]))
    project = load_project(Path(spec["root"]))
    config = load_training_config(project)
    fold = project.data.development_folds[int(spec["fold"]) - 1]
    time_column, target = project.features.time.name, project.features.target.name
    raw = load_development_frame(project, months=pilot_months(project, int(spec["fold"])))
    rows_loaded = len(raw)
    frame = to_lean_dtypes(raw, project.features, map_missing=spec["missing_codes"] == "mapped")
    del raw
    excluded = {target, *config.data.excluded_columns, *config.data.dropped_features}
    columns = [name for name in frame.columns if name not in excluded]
    in_fit = frame[time_column].isin(fold.fit_months).to_numpy()
    labels = frame[target].to_numpy()
    fit_features, fit_labels = frame.loc[in_fit, columns], labels[in_fit]
    eval_features, eval_labels = frame.loc[~in_fit, columns], labels[~in_fit]
    del frame
    rng = np.random.default_rng([int(spec["seed"]), int(spec["train_rows"] or 0)])
    loaded = time.perf_counter()
    rss_after_load = int(psutil.Process().memory_info().rss)
    load_peak = own_peak_bytes() or rss_after_load

    with threads_only(int(spec["threads"])), PeakSampler() as sampler:
        if spec["kind"] == "legacy_reference":
            details = _fit_and_score_legacy(
                spec, config, fit_features, fit_labels, eval_features, rng
            )
        else:
            chosen = stratified_sample(
                fit_labels, int(spec["train_rows"]), float(spec["fraud_share"]), rng
            )
            train_features, train_labels = fit_features.iloc[chosen], fit_labels[chosen]
            del fit_features, fit_labels
            details = _fit_and_score(spec, train_features, train_labels, eval_features, eval_labels)
    final_peak = own_peak_bytes()
    # Above the loading peak, the operating system's peak is exact; otherwise the model phase
    # stayed below it and the sampled value is the best available measurement.
    model_peak = (
        final_peak if final_peak is not None and final_peak > load_peak else sampler.peak_bytes
    )
    return details | {
        "load_seconds": loaded - started,
        "rss_after_load": rss_after_load,
        "rows_loaded": rows_loaded,
        "load_peak_bytes": int(load_peak),
        "model_peak_bytes": int(model_peak),
    }


# ------------------------------------------------------------------------ orchestration


@dataclass
class Measurement:
    configuration: str
    kind: str
    model_type: str
    requested_rows: int | None
    status: str
    wall_seconds: float
    peak_bytes: int
    sampled_peak_bytes: int
    os_peak_bytes: int | None
    budget_bytes: int
    available_before: int
    details: dict[str, Any] | None
    error: str | None


def _completed(measurements: list[Measurement], configuration: str) -> list[Measurement]:
    return [
        m
        for m in measurements
        if m.configuration == configuration and m.status == STATUS_OK and m.details
    ]


@dataclass(frozen=True)
class Curve:
    """Measurements of one configuration, as straight lines in training rows."""

    rows: list[int]
    model_peaks: list[int]
    fit: list[float]
    predict: list[float]
    load: float
    load_peak: int
    rows_loaded: int
    eval_rows: int
    base: int

    def seconds(self, rows: int, eval_rows: int) -> float:
        line_base = 0.0 if len(self.rows) == 1 else None
        fit = project_linear(self.rows, self.fit, rows, base=line_base)
        predict = project_linear(self.rows, self.predict, rows, base=line_base)
        return self.load + fit + predict * eval_rows / self.eval_rows

    def peak(self, rows: int, rows_loaded: int, factor: float) -> float:
        """Projected job peak: the larger phase, each scaled linearly, times ``factor``.

        The loading phase scales with the rows a job loads; the model phase is a straight line
        in training rows (through the memory held after loading if only one size was measured).
        """
        loading = self.load_peak * rows_loaded / self.rows_loaded
        model = project_linear(self.rows, self.model_peaks, rows, base=self.base)
        return max(loading, model) * factor


def curve_of(measurements: list[Measurement], configuration: str) -> Curve | None:
    done = _completed(measurements, configuration)
    details = [m.details for m in done if m.details]
    if not details:
        return None
    return Curve(
        rows=[d["train_rows"] for d in details],
        model_peaks=[d["model_peak_bytes"] for d in details],
        fit=[d["fit_seconds"] for d in details],
        predict=[d["predict_seconds"] for d in details],
        load=sum(d["load_seconds"] for d in details) / len(details),
        load_peak=max(d["load_peak_bytes"] for d in details),
        rows_loaded=details[0]["rows_loaded"],
        eval_rows=details[0]["eval_rows"],
        base=min(d["rss_after_load"] for d in details),
    )


def start_projection(
    job: dict[str, Any], measurements: list[Measurement], factor: float
) -> int | None:
    """Projected peak of a job from earlier sizes of its configuration (None if no data yet)."""
    curve = curve_of(measurements, job["configuration"])
    if curve is None or job["train_rows"] is None:
        return None
    return int(curve.peak(job["train_rows"], curve.rows_loaded, factor))


def search_estimate(trial_seconds: float, tuning: TuningConfig) -> dict[str, Any]:
    """Trials and duration of one search under the approved budget rules.

    No new trial starts after ``max_trials`` or the time limit; a running trial always
    finishes; if fewer than ``min_trials`` would complete, the limit is extended to fit them.
    """
    limit = tuning.time_limit_minutes * 60
    trials = min(tuning.max_trials, math.ceil(limit / max(trial_seconds, 1e-9)))
    extended = trials < tuning.min_trials
    if extended:
        trials = tuning.min_trials
    return {
        "trials": trials,
        "search_seconds": trials * trial_seconds,
        "limit_extended": extended,
    }


def project_jobs(
    config: TrainingConfig, sizes: dict[str, int], measurements: list[Measurement], factor: float
) -> dict[str, Any]:
    """Projected time and peak memory of every planned job, per model type."""
    stability_fold = config.stage_a.stability_check.fold
    stage_c_loaded = sizes["loaded_stage_c"]
    types: dict[str, Any] = {}
    for model_type in MODEL_TYPES:
        stage_a = curve_of(measurements, f"stage_a/{model_type}")
        worst = curve_of(measurements, f"worst_case/{model_type}")
        if stage_a is None or worst is None:
            continue
        entry: dict[str, Any] = {
            "stage_a": {
                "seconds": stage_a.seconds(sizes["stage_a_fold1"], sizes["eval_fold1"])
                + stage_a.seconds(sizes["stage_a_fold2"], sizes["eval_fold2"]),
                "peak": max(
                    stage_a.peak(sizes["stage_a_fold1"], sizes["loaded_fold1"], factor),
                    stage_a.peak(sizes["stage_a_fold2"], sizes["loaded_fold2"], factor),
                ),
            },
            "stability": {
                "seconds": stage_a.seconds(sizes["stability"], sizes[f"eval_fold{stability_fold}"]),
                "peak": stage_a.peak(
                    sizes["stability"], sizes[f"loaded_fold{stability_fold}"], factor
                ),
            },
            "stage_b": {},
            "stage_c": {},
        }
        for strategy in STRATEGIES:
            trial = worst.seconds(sizes[f"{strategy}_fold1"], sizes["eval_fold1"]) + worst.seconds(
                sizes[f"{strategy}_fold2"], sizes["eval_fold2"]
            )
            entry["stage_b"][strategy] = {
                "trial_seconds": trial,
                "peak": max(
                    worst.peak(sizes[f"{strategy}_fold1"], sizes["loaded_fold1"], factor),
                    worst.peak(sizes[f"{strategy}_fold2"], sizes["loaded_fold2"], factor),
                ),
            } | search_estimate(trial, config.tuning)
            entry["stage_c"][strategy] = {
                "seconds": worst.seconds(sizes[f"stage_c_{strategy}"], sizes["eval_validation"]),
                "peak": worst.peak(sizes[f"stage_c_{strategy}"], stage_c_loaded, factor),
            }
        peaks = [entry["stage_a"]["peak"], entry["stability"]["peak"]]
        peaks += [entry[stage][s]["peak"] for stage in ("stage_b", "stage_c") for s in STRATEGIES]
        entry["max_peak"] = max(peaks)
        types[model_type] = entry
    result: dict[str, Any] = {"types": types, "legacy_reference": None}
    legacy = curve_of(measurements, "legacy_reference")
    if legacy is not None:
        result["legacy_reference"] = {
            "seconds_months_0_4": legacy.seconds(
                sizes["legacy_months_0_4"], sizes["eval_validation"]
            ),
            "peak": legacy.peak(sizes["legacy_months_0_4"], stage_c_loaded, factor),
        }
    return result


def compute_budget(config: TrainingConfig, projections: dict[str, Any]) -> dict[str, Any]:
    """Machine-time ranges: the shortlisted types are not known before Stage A."""
    types = projections["types"]
    if len(types) < len(MODEL_TYPES) or projections["legacy_reference"] is None:
        return {}
    k = config.stage_a.stability_check.top_k
    n = config.stage_a.shortlist_size
    stage_a = sum(t["stage_a"]["seconds"] for t in types.values())
    stability = sorted(t["stability"]["seconds"] for t in types.values())
    stage_b = sorted(
        sum(s["search_seconds"] for s in t["stage_b"].values()) for t in types.values()
    )
    stage_c = sorted(sum(s["seconds"] for s in t["stage_c"].values()) for t in types.values())
    legacy_fits = 1 + len(config.leakage_diagnostic.split_seeds)  # rung 2 + one D1 model per seed
    legacy = legacy_fits * projections["legacy_reference"]["seconds_months_0_4"]
    ranges = {
        "stage_a": (stage_a, stage_a),
        "stability_check": (sum(stability[:k]), sum(stability[-k:])),
        "stage_b": (sum(stage_b[:n]), sum(stage_b[-n:])),
        "stage_c": (sum(stage_c[:n]), sum(stage_c[-n:])),
        "legacy_reference_and_diagnostic": (legacy, legacy),
    }
    total = (sum(low for low, _ in ranges.values()), sum(high for _, high in ranges.values()))
    return {
        "ranges_seconds": {name: list(pair) for name, pair in ranges.items()},
        "total_seconds": list(total),
        "stage_b_per_type_seconds": {
            name: sum(s["search_seconds"] for s in t["stage_b"].values())
            for name, t in types.items()
        },
    }


def _version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _git(root: Path, *args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def _environment(config: TrainingConfig) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "system": f"{platform.system()} {platform.release()}",
        "processor": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "total_ram_bytes": int(psutil.virtual_memory().total),
        "threads_per_job": config.threads,
        "libraries": {name: _version(name) for name in LIBRARIES},
    }


def _provenance(project: Project, config: TrainingConfig) -> dict[str, Any]:
    status = _git(project.root, "status", "--porcelain")
    return {
        "git_commit": _git(project.root, "rev-parse", "HEAD"),
        "uncommitted_changes": bool(status),
        "training_config_sha256": _sha256(project.path("configs/training.yaml")),
        "uv_lock_sha256": _sha256(project.path("uv.lock")),
        "dataset_sha256_pinned": project.data.dataset.sha256,
        "months_loaded": list(pilot_months(project, config.pilot.fold)),
    }


def run_pilot(project: Project, *, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Run every pilot job in turn, then write the Markdown and JSON reports."""
    config = load_training_config(project)
    policy = MemoryPolicy.from_config(config.resources)
    counts = training_month_counts(project)
    month_rows = count_rows_by_month(project)
    sizes = planned_sizes(config, project, counts, month_rows)
    jobs = pilot_jobs(config, project, counts)
    provenance = _provenance(project, config)
    started_at = datetime.now(UTC)
    available_at_start = available_memory()
    measurements: list[Measurement] = []
    stop_reason: str | None = None
    timed_out: set[str] = set()
    log_path = project.path(LOG_PATH)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    clock = time.perf_counter()
    with log_path.open("w", encoding="utf-8", newline="\n") as log_file:

        def say(message: str) -> None:
            line = f"{datetime.now(UTC):%H:%M:%S} {message}"
            log(line)
            log_file.write(line + "\n")
            log_file.flush()

        say(f"Pilot: {len(jobs)} jobs; months loaded {provenance['months_loaded']}")
        for index, job in enumerate(jobs, start=1):
            label = f"{job['configuration']} @ {job['train_rows'] or 'recipe size'}"
            prefix = f"[{index}/{len(jobs)}] {label}"
            if job["configuration"] in timed_out:
                say(f"{prefix}: {NOT_RUN}")
                measurements.append(
                    Measurement(
                        configuration=job["configuration"],
                        kind=job["kind"],
                        model_type=job["model_type"],
                        requested_rows=job["train_rows"],
                        status=NOT_RUN,
                        wall_seconds=0.0,
                        peak_bytes=0,
                        sampled_peak_bytes=0,
                        os_peak_bytes=None,
                        budget_bytes=0,
                        available_before=0,
                        details=None,
                        error=None,
                    )
                )
                continue
            projected = start_projection(job, measurements, policy.safety_factor)
            decision = check_can_start(policy, projected)
            if not decision.ok:
                stop_reason = f"{label} did not start: {decision.reason}"
                say(f"STOP (stop and ask): {stop_reason}")
                break
            note = f", projected peak {gib(projected)}" if projected is not None else ""
            say(
                f"{prefix}: start; available {gib(decision.available_bytes)}, "
                f"budget {gib(decision.budget_bytes)}{note}"
            )
            result = run_monitored(
                run_pilot_job,
                args=(job,),
                budget_bytes=decision.budget_bytes,
                policy=policy,
                time_limit_seconds=config.pilot.job_time_limit_minutes * 60,
            )
            measurements.append(
                Measurement(
                    configuration=job["configuration"],
                    kind=job["kind"],
                    model_type=job["model_type"],
                    requested_rows=job["train_rows"],
                    status=result.status,
                    wall_seconds=result.wall_seconds,
                    peak_bytes=result.peak_bytes,
                    sampled_peak_bytes=result.sampled_peak_bytes,
                    os_peak_bytes=result.os_peak_bytes,
                    budget_bytes=result.budget_bytes,
                    available_before=decision.available_bytes,
                    details=result.payload,
                    error=result.error,
                )
            )
            say(
                f"    {result.status} after {result.wall_seconds:.0f} s, peak {gib(result.peak_bytes)}"
            )
            if result.status == STATUS_ABORTED_TIME:
                timed_out.add(job["configuration"])
                continue
            if result.status != STATUS_OK:
                first_line = (result.error or "").strip().splitlines()[:1]
                stop_reason = f"{label}: {result.status}" + (
                    f" ({first_line[0]})" if first_line else ""
                )
                say(f"STOP (stop and ask): {stop_reason}")
                break
        say("Pilot finished" if stop_reason is None else "Pilot stopped")

    projections = project_jobs(config, sizes, measurements, policy.safety_factor)
    report = {
        "status": "complete" if stop_reason is None else "stopped",
        "stop_reason": stop_reason,
        "started_utc": started_at.isoformat(timespec="seconds"),
        "duration_seconds": time.perf_counter() - clock,
        "available_at_start_bytes": available_at_start,
        "budget_at_start_bytes": memory_budget(policy, available_at_start),
        "available_at_end_bytes": available_memory(),
        "memory_policy": asdict(policy),
        "time_limit_minutes": config.pilot.job_time_limit_minutes,
        "sizes": sizes,
        "jobs_planned": len(jobs),
        "measurements": [asdict(m) for m in measurements],
        "projections": projections,
        "budget": compute_budget(config, projections) if stop_reason is None else {},
        "tuning": {
            "max_trials": config.tuning.max_trials,
            "min_trials": config.tuning.min_trials,
            "time_limit_minutes": config.tuning.time_limit_minutes,
        },
        "environment": _environment(config),
        "provenance": provenance,
    }
    write_reports(project, report)
    return report


# ------------------------------------------------------------------------------ reports


def _mb(value: float | None) -> str:
    return "-" if value is None else f"{value / MIB:,.0f}"


def _minutes(seconds: float) -> str:
    return f"{seconds / 60:,.1f}"


def _hours(seconds: float) -> str:
    return f"{seconds / 3600:,.1f}"


def render_markdown(report: dict[str, Any]) -> str:
    """The human-readable pilot report."""
    sizes = report["sizes"]
    env = report["environment"]
    prov = report["provenance"]
    policy = report["memory_policy"]
    budget_start = report["budget_at_start_bytes"]
    lines = [
        "# Timing and peak-memory pilot (Phase 2, milestone M1)",
        "",
        f"**Status:** {report['status']}"
        + (f" (stop and ask): {report['stop_reason']}" if report["stop_reason"] else ""),
        f"**Run:** {report['started_utc']} UTC, {_minutes(report['duration_seconds'])} min, "
        f"{len(report['measurements'])} of {report['jobs_planned']} jobs",
        f"**Data:** development fold 2 only (fit months 0-3, evaluation month 4); loaded months "
        f"{prov['months_loaded']}. Month 5 and the test months 6-7 were not loaded. Evaluation "
        "row counts come from the `month` column alone.",
        "**No model performance:** models were fitted and scored only to time those steps. No "
        "score or metric left the job processes, and none is reported.",
        "",
        "## Conditions",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Processor | {env['processor']} ({env['physical_cores']} cores, "
        f"{env['logical_cores']} threads) |",
        f"| RAM | {env['total_ram_bytes'] / 1024**3:.1f} GB total; "
        f"{gib(report['available_at_start_bytes'])} available at the start, "
        f"{gib(report['available_at_end_bytes'])} at the end |",
        f"| Memory budget B at the start | {gib(budget_start)} (available minus "
        f"{gib(policy['margin_bytes'])}, capped at {gib(policy['cap_bytes'])}) |",
        f"| Watchdog limit | B + {gib(policy['watchdog_tolerance_bytes'])} |",
        f"| Threads per job | {env['threads_per_job']} |",
        f"| Python and libraries | Python {env['python']}; "
        + ", ".join(f"{name} {ver}" for name, ver in env["libraries"].items())
        + " |",
        f"| Code | commit `{(prov['git_commit'] or 'unknown')[:7]}`"
        + (" with uncommitted changes" if prov["uncommitted_changes"] else "")
        + f"; `configs/training.yaml` SHA-256 `{(prov['training_config_sha256'] or '')[:12]}...` |",
        "",
        "## What was measured",
        "",
        "- `stage_a/<type>`: the notebook's settings at the Stage A class mix (all fraud plus 25% "
        "of legitimate rows), mapped missing codes, preprocessing suited to the type.",
        "- `worst_case/<type>`: the most expensive point of the type's search space at the natural "
        "class mix, with balanced weights; CatBoost, LightGBM and XGBoost also score the full "
        "evaluation month every round, with no early stopping.",
        "- `legacy_reference`: the original recipe (2x legitimate undersampling, target and one-hot "
        "encoding, RobustScaler, SMOTE, tuned CatBoost with depth 10) at its own size on fold 2.",
        "- Each job ran alone in a child process with the data loaded as in a real job (lean data "
        "types). The job peak is the larger of the sampled process-tree memory (every "
        f"{policy['sample_interval']:g} s) and the peak the operating system reports. Inside the "
        "job, memory is also recorded per phase: the loading phase (reading and preparing the "
        "data) and the model phase (sampling, fitting and scoring). At small sizes the loading "
        "phase dominates, so only the model phase shows how memory grows with training rows.",
        "",
        "## Measurements",
        "",
        "| Configuration | Training rows | Fraud | Features | Load (s) | Fit (s) | Score (s) "
        "| Loading peak (MB) | Model peak (MB) | Job peak (MB) | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for m in report["measurements"]:
        d = m["details"]
        if d:
            lines.append(
                f"| {m['configuration']} | {d['train_rows']:,} | {d['train_fraud']:,} | "
                f"{d['n_features']} | {d['load_seconds']:.1f} | {d['fit_seconds']:.1f} | "
                f"{d['predict_seconds']:.1f} | {_mb(d['load_peak_bytes'])} | "
                f"{_mb(d['model_peak_bytes'])} | {_mb(m['peak_bytes'])} | {m['status']} |"
            )
        else:
            requested = m["requested_rows"]
            lines.append(
                f"| {m['configuration']} | {f'{requested:,}' if requested else '-'} | - | - | - "
                f"| - | - | - | - | {_mb(m['peak_bytes'] or None)} | {m['status']} |"
            )
    lines += [
        "",
        "## Planned job sizes",
        "",
        "Training rows of the planned jobs, from the training months' counts. Tuned strategies use "
        "their largest setting (S3 at 1:20).",
        "",
        "| Job | Rows |",
        "|---|---:|",
    ]
    lines += [f"| {name} | {value:,} |" for name, value in sizes.items()]

    projections = report["projections"]
    types = projections["types"]
    factor = policy["safety_factor"]
    if types:
        lines += [
            "",
            "## Projected peak memory per planned job (MB)",
            "",
            f"A straight line in training rows through the measurements, times {factor:g}. Stage "
            "B and Stage C use the worst-case configuration. The last column compares the largest "
            f"projection with the budget at the start ({gib(budget_start)}).",
            "",
            "| Type | Stage A | Stability | S1 | S2 | S3 | Stage C S1 | Stage C S2 | Stage C S3 "
            "| Fits B now |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for name, t in types.items():
            fits = (
                "yes"
                if t["max_peak"] <= budget_start
                else (f"no: needs {gib(t['max_peak'] + policy['margin_bytes'])} free")
            )
            lines.append(
                f"| {name} | {_mb(t['stage_a']['peak'])} | {_mb(t['stability']['peak'])} | "
                + " | ".join(_mb(t["stage_b"][s]["peak"]) for s in STRATEGIES)
                + " | "
                + " | ".join(_mb(t["stage_c"][s]["peak"]) for s in STRATEGIES)
                + f" | {fits} |"
            )
        lines += [
            "",
            "## Projected time per planned job",
            "",
            "Stage B: worst-case seconds per trial (both folds) and the resulting search, under "
            f"the approved rules ({report['tuning']['max_trials']} trials or "
            f"{report['tuning']['time_limit_minutes']:g} minutes, at least "
            f"{report['tuning']['min_trials']} trials; * = the time limit is extended to reach "
            "the minimum). These are upper bounds: early stopping and the sampled settings make "
            "most trials cheaper.",
            "",
            "| Type | Stage A, both folds (min) | Stability (min) | S1 trial (min) / search (h) "
            "| S2 trial / search | S3 trial / search | Stage C, 3 strategies (min) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, t in types.items():
            cells = []
            for s in STRATEGIES:
                b = t["stage_b"][s]
                star = "*" if b["limit_extended"] else ""
                cells.append(
                    f"{_minutes(b['trial_seconds'])} / {_hours(b['search_seconds'])}{star} "
                    f"({b['trials']})"
                )
            stage_c = sum(t["stage_c"][s]["seconds"] for s in STRATEGIES)
            lines.append(
                f"| {name} | {_minutes(t['stage_a']['seconds'])} | "
                f"{_minutes(t['stability']['seconds'])} | "
                + " | ".join(cells)
                + f" | {_minutes(stage_c)} |"
            )
    legacy = projections.get("legacy_reference")
    if legacy:
        lines += [
            "",
            f"Legacy reference on months 0-4: about {_minutes(legacy['seconds_months_0_4'])} min "
            f"and {_mb(legacy['peak'])} MB projected peak per fit.",
        ]
    budget = report.get("budget") or {}
    if budget:
        names = {
            "stage_a": "Stage A (10 types, 2 folds)",
            "stability_check": "Shortlist stability check (4 types, full fold 2)",
            "stage_b": "Stage B (2 types x 3 strategies, worst-case trials)",
            "stage_c": "Stage C (6 finalists on months 0-4)",
            "legacy_reference_and_diagnostic": "Legacy reference and leakage diagnostic",
        }
        lines += [
            "",
            "## Compute budget",
            "",
            "Which types reach Stage B is unknown until Stage A, so ranges run from the fastest to "
            "the slowest possible choice. Times are machine time with one job at a time.",
            "",
            "| Stage | Low (h) | High (h) |",
            "|---|---:|---:|",
        ]
        for key, (low, high) in budget["ranges_seconds"].items():
            lines.append(f"| {names[key]} | {_hours(low)} | {_hours(high)} |")
        low, high = budget["total_seconds"]
        lines += [
            f"| **Total measured stages** | **{_hours(low)}** | **{_hours(high)}** |",
            "",
            "Not included (small, not measured): data diagnostics, bootstrap intervals, "
            "calibration, policy fitting and explanations.",
        ]
    lines += [
        "",
        "## Method and limitations",
        "",
        f"- Memory: projected job peak = the larger of two phases, each scaled linearly, x "
        f"{factor:g}. The loading phase scales with the rows a job loads (months 0-3 for fold 1, "
        "0-4 for fold 2, 0-5 for Stage C). The model phase is a straight line in training rows "
        "through the measurements, never below a value measured at a smaller size and, below the "
        "smallest measured size, the value measured there; with one measurement (legacy "
        "reference) the line runs through the memory held after loading.",
        "- Time: load time plus straight lines for fitting and scoring; scoring is scaled by the "
        "evaluation month's rows. No safety factor; treat times as estimates.",
        "- The budget check runs again before each real job, with that job's own projection.",
        "- Projections far beyond the measured sizes (S2 and Stage C at 0.4-0.7 million rows) are "
        "extrapolations. Phase 2 jobs measure themselves, and the watchdog stops any job that "
        "exceeds its limit.",
        "- Background load from other applications affects both time and available memory.",
        "",
    ]
    return "\n".join(lines)


def write_reports(project: Project, report: dict[str, Any]) -> tuple[Path, Path]:
    """Write ``reports/models/timing_pilot.{md,json}`` with LF line endings."""
    directory = project.path(REPORT_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "timing_pilot.json"
    markdown_path = directory / "timing_pilot.md"
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8", newline="\n")
    return markdown_path, json_path
