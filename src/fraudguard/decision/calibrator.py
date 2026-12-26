"""Platt calibration of the champion's raw log-odds (protocol section 7, A1.3 and A2.1).

The calibrator is an unpenalised logistic fit ``p = sigma(slope * z + intercept)`` on month 5.
Five-fold cross-fitting gives every month-5 row a probability from a calibrator that never saw
it; only those out-of-fold probabilities are used for diagnostics and to fit the capacity price.
The final calibrator is refitted on all of month 5 and frozen.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from fraudguard.evaluation.calibration import LogisticFit, fit_logistic_1d, logit

OUT_OF_FOLD = "out_of_fold"
FINAL = "final_calibrator"


@dataclass(frozen=True)
class CalibratedProbabilities:
    """Probabilities that say where they come from. The policy refuses anything else."""

    values: np.ndarray
    source: Literal["out_of_fold", "final_calibrator"]


@dataclass(frozen=True)
class PlattCalibrator:
    slope: float
    intercept: float
    rows: int
    fraud: int

    def __post_init__(self) -> None:
        if not self.slope > 0:
            raise ValueError("a calibrator with a slope of 0 or less would reverse the ranking")

    def log_odds(self, raw_scores: ArrayLike) -> np.ndarray:
        return self.intercept + self.slope * logit(raw_scores)

    def probabilities(self, raw_scores: ArrayLike) -> CalibratedProbabilities:
        fit = LogisticFit(intercept=self.intercept, slope=self.slope, iterations=0)
        return CalibratedProbabilities(fit.predict(logit(raw_scores)), FINAL)

    def as_dict(self) -> dict[str, Any]:
        return {"method": "platt", "input": "raw_log_odds"} | asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> PlattCalibrator:
        if values["method"] != "platt" or values["input"] != "raw_log_odds":
            raise ValueError("not a Platt calibrator on raw log-odds")
        return cls(**{name: values[name] for name in ("slope", "intercept", "rows", "fraud")})


def fit_calibrator(raw_scores: ArrayLike, labels: ArrayLike) -> PlattCalibrator:
    """Platt scaling on the raw log-odds (raw scores are the model's probabilities)."""
    y = np.asarray(labels)
    fit = fit_logistic_1d(logit(raw_scores), y)
    return PlattCalibrator(
        slope=fit.slope, intercept=fit.intercept, rows=len(y), fraud=int(y.sum())
    )


@dataclass(frozen=True)
class CrossFit:
    probabilities: CalibratedProbabilities  # row i comes from calibrators[fold[i]]
    fold: np.ndarray  # the fold that holds each row out
    calibrators: tuple[PlattCalibrator, ...]


def cross_fit(raw_scores: ArrayLike, labels: ArrayLike, *, folds: int, seed: int) -> CrossFit:
    """Out-of-fold probabilities from ``folds`` stratified folds."""
    from sklearn.model_selection import StratifiedKFold

    scores, y = np.asarray(raw_scores, dtype=np.float64), np.asarray(labels)
    fold = np.full(len(y), -1)
    values = np.empty(len(y))
    calibrators = []
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for index, (fit_rows, held_out) in enumerate(splitter.split(scores.reshape(-1, 1), y)):
        calibrator = fit_calibrator(scores[fit_rows], y[fit_rows])
        values[held_out] = calibrator.probabilities(scores[held_out]).values
        fold[held_out] = index
        calibrators.append(calibrator)
    return CrossFit(CalibratedProbabilities(values, OUT_OF_FOLD), fold, tuple(calibrators))
