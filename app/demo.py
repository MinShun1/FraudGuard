"""Demo mode: made-up applications and a small model trained on them, in memory.

Nothing here comes from the BAF dataset. Values are drawn within the ranges that its public
datasheet documents (``configs/features.yaml``), and the fraud pattern is invented so that the
screens have something to show. The model, calibrator and policy use the project's own code, so
the demo shows how FraudGuard works, not how well it performs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fraudguard.config import FeatureSpecs, Project
from fraudguard.decision.calibrator import CrossFit, cross_fit, fit_calibrator
from fraudguard.decision.package import DecisionPackage
from fraudguard.decision.policy import Assumptions, fit_policy
from fraudguard.features.pipeline import model_inputs
from fraudguard.models.strategies import StrategyChoice, fit_pipeline
from fraudguard.training_config import load_policy_config, load_training_config

FRAUD_RATE = 0.02
TRAIN_ROWS, CALIBRATION_ROWS, QUEUE_ROWS = 24_000, 12_000, 400
PARAMS = {"n_estimators": 120, "max_depth": 3, "learning_rate": 0.1}
#: Invented effects on the log-odds of fraud, per standard deviation or when the flag is 1.
NUMERIC_EFFECTS = {"name_email_similarity": -0.7, "velocity_24h": 0.4, "session_length_in_minutes": 0.3}  # fmt: skip
FLAG_EFFECTS = {"foreign_request": 1.4, "email_is_free": 0.8, "phone_home_valid": -0.8, "keep_alive_session": -0.6}  # fmt: skip
CATEGORY_EFFECTS = {"payment_type": {"AE": 1.0}, "device_os": {"x11": 0.9}}


def synthetic_applications(specs: FeatureSpecs, rows: int, *, seed: int) -> pd.DataFrame:
    """Random applications within the documented ranges, with an invented fraud pattern."""
    rng = np.random.default_rng(seed)
    columns: dict[str, np.ndarray] = {}
    for spec in specs.columns:
        if spec.kind == "target":
            continue
        if spec.kind == "time":
            columns[spec.name] = np.zeros(rows, dtype="int64")
        elif spec.kind == "binary":
            columns[spec.name] = (rng.random(rows) < 0.35).astype("int64")
        elif spec.kind == "categorical":
            columns[spec.name] = rng.choice(np.array(spec.categories, dtype=object), size=rows)
        else:
            low, high = spec.range
            if spec.missing is not None:
                low = max(low, 0.0)
            values = low + (high - low) * rng.beta(2, 3, size=rows)
            if spec.name == "customer_age":
                values = np.round(values / 10) * 10
            if spec.kind == "integer":
                values = np.round(values).astype("int64")
            if spec.missing is not None and spec.missing.equals is not None:
                values = np.where(rng.random(rows) < 0.1, spec.missing.equals, values)
            columns[spec.name] = values
    log_odds = rng.normal(0, 0.6, rows)
    for name, effect in NUMERIC_EFFECTS.items():
        value = columns[name].astype(float)
        log_odds += effect * (value - value.mean()) / value.std()
    for name, effect in FLAG_EFFECTS.items():
        log_odds += effect * columns[name]
    for name, effects in CATEGORY_EFFECTS.items():
        for category, effect in effects.items():
            log_odds += effect * (columns[name] == category)
    # Sharpen the pattern, then shift it to the chosen fraud rate.
    log_odds *= 1.6
    low, high = -30.0, 30.0
    for _ in range(60):
        shift = (low + high) / 2
        rate = (1 / (1 + np.exp(-(log_odds + shift)))).mean()
        low, high = (low, shift) if rate > FRAUD_RATE else (shift, high)
    fraud = rng.random(rows) < 1 / (1 + np.exp(-(log_odds + shift)))
    columns[specs.target.name] = fraud.astype("int64")
    return pd.DataFrame(columns)[specs.names]


@dataclass(frozen=True)
class Demo:
    package: DecisionPackage
    calibration: CrossFit  # out-of-fold probabilities of the synthetic calibration set
    labels: np.ndarray  # its labels
    queue: pd.DataFrame  # new synthetic applications to screen


def build_demo(project: Project) -> Demo:
    """Train, calibrate and fit the policies on synthetic data (a few seconds)."""
    config, policies = load_training_config(project), load_policy_config(project)
    train = synthetic_applications(project.features, TRAIN_ROWS, seed=1)
    calibration = synthetic_applications(project.features, CALIBRATION_ROWS, seed=2)
    queue = synthetic_applications(project.features, QUEUE_ROWS, seed=3)
    queue.insert(0, "application", [f"DEMO-{i:04d}" for i in range(1, QUEUE_ROWS + 1)])
    features, labels = model_inputs(train, project, config, missing_codes="mapped")
    choice = StrategyChoice("s2", class_weighting="sqrt_balanced")
    pipeline = fit_pipeline(
        "xgboost", choice, PARAMS, features, labels, project, config, seed=config.seed
    ).pipeline
    raw = np.asarray(pipeline.raw_scores(pipeline.features(calibration)), dtype=np.float64)
    target = calibration[project.features.target.name].to_numpy()
    cross = cross_fit(raw, target, folds=config.calibration.folds, seed=config.calibration.seed)
    values = {"headline": policies.assumptions.values()} | {
        scenario.name: policies.scenario_values(scenario.name) for scenario in policies.scenarios
    }
    package = DecisionPackage(
        pipeline=pipeline,
        metadata={"name": "demo model (synthetic data)"},
        calibrator=fit_calibrator(raw, target),
        policies={
            name: fit_policy(cross.probabilities, Assumptions(**v)) for name, v in values.items()
        },
        comparison_thresholds={},
    )
    return Demo(package, cross, target, queue)
