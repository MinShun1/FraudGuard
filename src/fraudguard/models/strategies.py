"""Training strategies and the fitted scoring pipeline (Phase 2 plan, section 1.2; milestone M4).

A pipeline turns raw applications into fraud scores: lean data types and missing-code handling,
the fitted preprocessor of its recipe, the model, and for S3 the prior correction. Strategies
differ only in the rows and weights a model is trained on:

- ``stage_a``: the fold's Stage A sample (all fraud + 25% of legitimate rows) with the
  notebook's settings, class weights included;
- ``s1``: legitimate rows undersampled to 2x fraud; fraud class weight tuned over 10, 15, 20;
- ``s2``: every fit row; class weighting tuned: none, balanced or square-root balanced;
- ``s3``: legitimate rows undersampled to 5x, 10x or 20x fraud and no class weights; scores are
  corrected by logit(p) = logit(p_s) + ln(beta), beta = legitimate rows kept / available,
  applied exactly once inside the pipeline and labelled "prior-corrected, uncalibrated".
  Rank-based metrics and the tie rule use the raw scores, so the correction never reaches a
  selection;
- ``legacy``: the original recipe (2x undersampling, encoders, SMOTE, tuned CatBoost), labelled
  invalid and never a candidate.

Class weights are applied as per-row weights (1 for legitimate rows, w for fraud), which is what
the libraries' class-weight options do internally. KNN and BalancedBagging take no weights.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from fraudguard.config import FeatureSpecs, Project
from fraudguard.data.lean import to_lean_dtypes
from fraudguard.evaluation.calibration import (
    LogisticFitError,
    brier_score,
    calibration_slope_intercept,
    reliability_table,
)
from fraudguard.features.pipeline import (
    SYNTHETIC_OVERSAMPLING,
    categorical_columns,
    preprocessor_for,
    recipe_for,
)
from fraudguard.features.sampling import undersample
from fraudguard.models.families import (
    accepts_sample_weight,
    build_estimator,
    predict_scores,
    threads_only,
)
from fraudguard.training_config import TrainingConfig

UNCALIBRATED = "uncalibrated"
PRIOR_CORRECTED = "prior-corrected, uncalibrated"
SIZE_PARAMETER = {"catboost": "iterations", "lightgbm": "n_estimators", "xgboost": "n_estimators"}


@dataclass(frozen=True)
class StrategyChoice:
    """A strategy with its tuned or fixed settings."""

    strategy: str
    fraud_weight: float | None = None  # s1: 10, 15 or 20
    class_weighting: str | None = None  # s2: none, balanced or sqrt_balanced
    legitimate_per_fraud: int | None = None  # s1 and legacy: 2; s3: 5, 10 or 20

    def as_dict(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> StrategyChoice:
        return cls(**values)


def fixed_choice(strategy: str, config: TrainingConfig) -> StrategyChoice:
    """The choice of a strategy that is not tuned (Stage A and the legacy reference)."""
    if strategy == "stage_a":
        return StrategyChoice("stage_a")
    if strategy == "legacy":
        return StrategyChoice(
            "legacy", legitimate_per_fraud=config.legacy_reference.legitimate_per_fraud
        )
    raise ValueError(f"{strategy!r} is tuned in Stage B; it has no fixed choice")


def fraud_weight(choice: StrategyChoice, labels: np.ndarray) -> float:
    """Weight of each fraud row relative to a legitimate row (1 means unweighted)."""
    if choice.strategy == "s1":
        return float(choice.fraud_weight or 1.0)
    if choice.strategy == "s2":
        ratio = float((labels == 0).sum()) / max(int((labels == 1).sum()), 1)
        weights = {"none": 1.0, "balanced": ratio, "sqrt_balanced": math.sqrt(ratio)}
        return weights[choice.class_weighting or "none"]
    if choice.strategy == "s3" and (choice.fraud_weight or choice.class_weighting):
        raise ValueError("S3 takes no class weights: the prior correction would be wrong")
    return 1.0


@dataclass(frozen=True)
class TrainingRows:
    positions: np.ndarray  # positions within the fit rows
    beta: float | None  # S3: legitimate rows kept / legitimate rows available


def training_rows(
    choice: StrategyChoice,
    labels: np.ndarray,
    *,
    seed: int,
    stage_a_positions: np.ndarray | None = None,
) -> TrainingRows:
    """The fit rows a strategy trains on (never new rows; SMOTE comes after encoding)."""
    if choice.strategy == "stage_a":
        if stage_a_positions is None:
            raise ValueError("Stage A trains on its saved sample, which was not given")
        return TrainingRows(np.sort(np.asarray(stage_a_positions)), None)
    positions = np.arange(len(labels))
    if choice.strategy == "s2":
        return TrainingRows(positions, None)
    if choice.legitimate_per_fraud is None:
        raise ValueError(f"{choice.strategy} needs legitimate_per_fraud")
    chosen = undersample(
        positions, labels, legitimate_per_fraud=choice.legitimate_per_fraud, seed=seed
    )
    beta = None
    if choice.strategy == "s3":
        beta = int((labels[chosen] == 0).sum()) / int((labels == 0).sum())
    return TrainingRows(chosen, beta)


def prior_corrected(probabilities: np.ndarray, log_beta: float) -> np.ndarray:
    """The S3 prior correction, logit(p) = logit(p_s) + ln(beta), in its exact odds form.

    ``p = beta * p_s / (beta * p_s + 1 - p_s)``: no clipping, exact at 0 and 1, and strictly
    increasing in exact arithmetic. Rankings never use it (see ``TrainedPipeline.raw_scores``).
    """
    p = np.asarray(probabilities, dtype=np.float64)
    beta = math.exp(log_beta)
    return beta * p / (beta * p + (1.0 - p))


@dataclass
class TrainedPipeline:
    """Raw applications in, fraud scores out. Never calibrated: Platt scaling comes in M6."""

    model_type: str
    strategy: str
    missing_codes: str
    columns: list[str]
    specs: FeatureSpecs
    preprocessor: Any
    model: Any
    log_beta: float = 0.0  # S3 only: ln(beta), added to the log-odds exactly once
    probability_label: str = UNCALIBRATED

    def features(self, frame: pd.DataFrame) -> pd.DataFrame:
        lean = to_lean_dtypes(
            frame[self.columns], self.specs, map_missing=self.missing_codes == "mapped"
        )
        return lean[self.columns]

    def raw_scores(self, features: pd.DataFrame) -> np.ndarray:
        """The model's own scores for prepared features, before any correction.

        Every rank-based metric and the tie rule use these, so S3's correction (a constant
        shift of the log-odds) cannot change a ranking, a threshold choice or a selection.
        """
        return predict_scores(self.model_type, self.model, self.preprocessor.transform(features))

    def corrected(self, raw: np.ndarray) -> np.ndarray:
        """Probabilities from raw scores: S3's prior correction, applied exactly once."""
        return prior_corrected(raw, self.log_beta) if self.log_beta else raw

    def score_features(self, features: pd.DataFrame) -> np.ndarray:
        """Probabilities for features already prepared as in training (lean, codes handled)."""
        return self.corrected(self.raw_scores(features))

    def predict_scores(self, frame: pd.DataFrame) -> np.ndarray:
        """Scores for raw applications, end to end."""
        return self.score_features(self.features(frame))


@dataclass
class FitResult:
    pipeline: TrainedPipeline
    rows: int  # rows the model saw (after SMOTE for the legacy recipe)
    fraud: int
    beta: float | None
    fraud_weight: float
    iterations: int | None  # boosting rounds used (best round with early stopping)


def _early_stopping(
    model_type: str, estimator: Any, features: Any, labels: np.ndarray, patience: int
) -> dict[str, Any]:
    """Fit arguments that stop boosting on ROC-AUC of the given rows (protocol A1.1)."""
    if model_type == "lightgbm":
        import lightgbm

        estimator.set_params(metric="auc")
        return {
            "eval_set": [(features, labels)],
            "eval_metric": "auc",
            "callbacks": [lightgbm.early_stopping(patience, first_metric_only=True, verbose=False)],
        }
    if model_type == "xgboost":
        estimator.set_params(early_stopping_rounds=patience, eval_metric="auc")
        return {"eval_set": [(features, labels)], "verbose": False}
    if model_type == "catboost":
        estimator.set_params(eval_metric="AUC")
        return {
            "eval_set": (features, labels),
            "early_stopping_rounds": patience,
            "use_best_model": True,
        }
    raise ValueError(f"{model_type} has no early stopping here")


def _iterations_used(model_type: str, estimator: Any) -> int | None:
    """The best iteration COUNT: boosting rounds up to and including the best-scoring round.

    The libraries report the best round differently; all three are converted to the same
    count, which is also the number of rounds the fitted model predicts with:
    CatBoost ``get_best_iteration()`` is a 0-based index (``use_best_model`` keeps index + 1
    trees); LightGBM ``best_iteration`` already counts from 1; XGBoost ``best_iteration`` is
    a 0-based index. Without early stopping, the count is every round fitted.
    """
    if model_type == "catboost":
        best = estimator.get_best_iteration()
        return int(best) + 1 if best is not None else int(estimator.tree_count_)
    if model_type == "lightgbm":
        best = int(estimator.booster_.best_iteration)
        return best if best > 0 else int(estimator.booster_.current_iteration())
    if model_type == "xgboost":
        try:
            return int(estimator.best_iteration) + 1
        except AttributeError:
            return int(estimator.get_booster().num_boosted_rounds())
    return None


def refit_rounds(counts: Sequence[int | None]) -> int:
    """Stage C boosting size: the mean of the folds' best iteration counts, rounded to the
    nearest integer with halves rounded up (100.5 -> 101).

    Computed with integers only, floor(sum / n + 1/2) = (2 * sum + n) // (2 * n), so no
    floating-point step can move a value across a half. The same function serves every type
    with early stopping (CatBoost, LightGBM, XGBoost).
    """
    if not counts or any(
        not isinstance(count, int) or isinstance(count, bool) or count < 1 for count in counts
    ):
        raise ValueError(f"best iteration counts must be positive integers, got {list(counts)}")
    total, n = sum(counts), len(counts)  # type: ignore[arg-type]
    return (2 * total + n) // (2 * n)


def with_iterations(model_type: str, params: dict[str, Any], iterations: int) -> dict[str, Any]:
    """Parameters with the boosting size set (Stage C refits with the folds' mean best round)."""
    if model_type not in SIZE_PARAMETER:
        return dict(params)
    return dict(params) | {SIZE_PARAMETER[model_type]: int(iterations)}


def fit_pipeline(
    model_type: str,
    choice: StrategyChoice,
    params: dict[str, Any],
    features: pd.DataFrame,
    labels: np.ndarray,
    project: Project,
    config: TrainingConfig,
    *,
    seed: int,
    stage_a_positions: np.ndarray | None = None,
    early_stopping_data: tuple[pd.DataFrame, np.ndarray] | None = None,
) -> FitResult:
    """Fit one pipeline on the fit rows a strategy selects (features prepared by the caller)."""
    missing_codes, preprocessor = preprocessor_for(model_type, choice.strategy, project, config)
    _, recipe = recipe_for(model_type, choice.strategy, config)
    rows = training_rows(choice, labels, seed=seed, stage_a_positions=stage_a_positions)
    train_labels = labels[rows.positions]
    transformed = preprocessor.fit_transform(features.iloc[rows.positions], train_labels)
    if choice.strategy in SYNTHETIC_OVERSAMPLING:
        from imblearn.over_sampling import SMOTE

        transformed, train_labels = SMOTE(
            random_state=config.legacy_reference.smote_seed
        ).fit_resample(transformed, train_labels)
    estimator = build_estimator(model_type, params, seed=seed, threads=config.threads)
    weight = fraud_weight(choice, train_labels)
    fit_kwargs: dict[str, Any] = {}
    if weight != 1.0 and accepts_sample_weight(model_type):
        fit_kwargs["sample_weight"] = np.where(train_labels == 1, weight, 1.0)
    if model_type == "catboost" and recipe == "native":
        fit_kwargs["cat_features"] = categorical_columns(project, list(features.columns))
    if early_stopping_data is not None and model_type in config.tuning.early_stopping.applies_to:
        eval_features, eval_labels = early_stopping_data
        fit_kwargs |= _early_stopping(
            model_type,
            estimator,
            preprocessor.transform(eval_features),
            eval_labels,
            config.tuning.early_stopping.patience,
        )
    with threads_only(config.threads):
        estimator.fit(transformed, train_labels, **fit_kwargs)
    pipeline = TrainedPipeline(
        model_type=model_type,
        strategy=choice.strategy,
        missing_codes=missing_codes,
        columns=list(features.columns),
        specs=project.features,
        preprocessor=preprocessor,
        model=estimator,
        log_beta=math.log(rows.beta) if rows.beta else 0.0,
        probability_label=PRIOR_CORRECTED if choice.strategy == "s3" else UNCALIBRATED,
    )
    return FitResult(
        pipeline=pipeline,
        rows=len(train_labels),
        fraud=int(np.asarray(train_labels).sum()),
        beta=rows.beta,
        fraud_weight=weight,
        iterations=_iterations_used(model_type, estimator),
    )


def natural_rate_diagnostics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    """How S3's prior-corrected (uncalibrated) probabilities fare at the natural fraud rate."""
    try:
        fit = calibration_slope_intercept(labels, probabilities)
        slope, intercept = fit.slope, fit.intercept
    except LogisticFitError:
        slope = intercept = None
    return {
        "label": PRIOR_CORRECTED,
        "mean_predicted": float(np.mean(probabilities)),
        "observed_rate": float(np.mean(labels)),
        "brier_score": brier_score(labels, probabilities),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "reliability": [asdict(row) for row in reliability_table(labels, probabilities)],
    }
