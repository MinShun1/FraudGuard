"""Calibration diagnostics and the one-dimensional logistic fit (Phase 2 plan, sections 2.2-2.3).

Diagnostics for predicted fraud probabilities: Brier score, log loss, a reliability table and
calibration error over 10 equal-size bins, and the calibration slope and intercept (a logistic
fit of the label on the logit of the probability; slope 1 and intercept 0 mean calibrated).

The logistic fit is an exact, unpenalised Newton-Raphson fit with one input. It is implemented
here rather than through scikit-learn, whose ``penalty`` argument is deprecated (scikit-learn
1.8) and removed in 1.10; tests compare it with scikit-learn's ``C=inf`` fit. Platt scaling in
milestone M6 uses the same fit: p = sigma(a z + b) on the model's raw log-odds z.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

PROBABILITY_FLOOR = 1e-15  # clip for logarithms, so p = 0 or 1 stays finite
CALIBRATION_BINS = 10


class LogisticFitError(RuntimeError):
    """The logistic fit did not converge (for example, perfectly separated data)."""


@dataclass(frozen=True)
class LogisticFit:
    """``logit(P(y = 1)) = intercept + slope * x``."""

    intercept: float
    slope: float
    iterations: int

    def predict(self, x: ArrayLike) -> np.ndarray:
        return _sigmoid(self.intercept + self.slope * np.asarray(x, dtype=np.float64))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * values))


def fit_logistic_1d(
    x: ArrayLike, labels: ArrayLike, *, max_iterations: int = 100, tolerance: float = 1e-10
) -> LogisticFit:
    """Unpenalised maximum-likelihood logistic regression with one input (Newton-Raphson)."""
    values = np.asarray(x, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if values.shape != y.shape or values.ndim != 1:
        raise ValueError("x and labels must be one-dimensional and the same length")
    if not np.isfinite(values).all():
        raise ValueError("x must be finite")
    if y.min() == y.max():
        raise ValueError("labels need both classes")
    design = np.column_stack([np.ones_like(values), values])
    beta = np.zeros(2)
    for iteration in range(1, max_iterations + 1):
        p = _sigmoid(design @ beta)
        weights = p * (1 - p)
        hessian = design.T @ (design * weights[:, None])
        gradient = design.T @ (y - p)
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError as exc:
            raise LogisticFitError("singular Hessian: the data may be separable") from exc
        beta = beta + step
        if np.max(np.abs(step)) < tolerance:
            return LogisticFit(intercept=float(beta[0]), slope=float(beta[1]), iterations=iteration)
        if not np.isfinite(beta).all() or np.max(np.abs(beta)) > 1e6:
            break
    raise LogisticFitError("the logistic fit did not converge (data may be separable)")


def _probabilities(labels: ArrayLike, probabilities: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.ndim != 1 or p.shape != y.shape:
        raise ValueError("labels and probabilities must be one-dimensional and the same length")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")
    if np.isnan(p).any() or (p < 0).any() or (p > 1).any():
        raise ValueError("probabilities must lie in [0, 1]")
    return y.astype(np.float64), p


def brier_score(labels: ArrayLike, probabilities: ArrayLike) -> float:
    """Mean squared difference between the probability and the label."""
    y, p = _probabilities(labels, probabilities)
    return float(np.mean((p - y) ** 2))


def log_loss(labels: ArrayLike, probabilities: ArrayLike) -> float:
    """Mean negative log-likelihood, with probabilities clipped to [1e-15, 1 - 1e-15]."""
    y, p = _probabilities(labels, probabilities)
    p = np.clip(p, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


@dataclass(frozen=True)
class ReliabilityBin:
    rows: int
    mean_probability: float
    fraud_rate: float
    lowest: float
    highest: float


def reliability_table(
    labels: ArrayLike, probabilities: ArrayLike, bins: int = CALIBRATION_BINS
) -> list[ReliabilityBin]:
    """Equal-size bins by predicted probability (sorted; sizes differ by at most one row)."""
    y, p = _probabilities(labels, probabilities)
    if not 1 <= bins <= len(p):
        raise ValueError("bins must be between 1 and the number of rows")
    order = np.argsort(p, kind="stable")
    table = []
    for part in np.array_split(order, bins):
        table.append(
            ReliabilityBin(
                rows=len(part),
                mean_probability=float(p[part].mean()),
                fraud_rate=float(y[part].mean()),
                lowest=float(p[part].min()),
                highest=float(p[part].max()),
            )
        )
    return table


def calibration_error(
    labels: ArrayLike, probabilities: ArrayLike, bins: int = CALIBRATION_BINS
) -> float:
    """Expected calibration error: row-weighted mean |fraud rate - mean probability| per bin."""
    table = reliability_table(labels, probabilities, bins)
    total = sum(row.rows for row in table)
    return float(
        sum(row.rows * abs(row.fraud_rate - row.mean_probability) for row in table) / total
    )


def calibration_slope_intercept(labels: ArrayLike, probabilities: ArrayLike) -> LogisticFit:
    """Logistic fit of the label on logit(probability): slope 1 and intercept 0 = calibrated."""
    y, p = _probabilities(labels, probabilities)
    p = np.clip(p, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    return fit_logistic_1d(np.log(p / (1 - p)), y)


def logit(probabilities: ArrayLike) -> np.ndarray:
    """Log-odds of probabilities, clipped away from 0 and 1."""
    p = np.clip(
        np.asarray(probabilities, dtype=np.float64), PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR
    )
    return np.log(p / (1 - p))
