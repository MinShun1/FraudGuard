"""Calibration diagnostics and the exact one-dimensional logistic fit."""

from __future__ import annotations

import numpy as np
import pytest

from fraudguard.evaluation.calibration import (
    LogisticFitError,
    brier_score,
    calibration_error,
    calibration_slope_intercept,
    fit_logistic_1d,
    log_loss,
    reliability_table,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def test_logistic_fit_matches_scikit_learn_unpenalised() -> None:
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    x = rng.normal(size=3000)
    labels = (rng.random(3000) < _sigmoid(-1 + 2 * x)).astype(int)
    fit = fit_logistic_1d(x, labels)
    reference = LogisticRegression(C=np.inf, tol=1e-12, max_iter=10_000).fit(x[:, None], labels)
    assert fit.slope == pytest.approx(reference.coef_[0, 0], rel=1e-5)
    assert fit.intercept == pytest.approx(reference.intercept_[0], rel=1e-5)
    assert np.allclose(fit.predict(x), reference.predict_proba(x[:, None])[:, 1], atol=1e-6)


def test_logistic_fit_refuses_separable_or_single_class_data() -> None:
    with pytest.raises(LogisticFitError):
        fit_logistic_1d(np.array([0.0, 1.0, 2.0, 3.0]), np.array([0, 0, 1, 1]))
    with pytest.raises(ValueError, match="both classes"):
        fit_logistic_1d(np.array([0.0, 1.0]), np.array([1, 1]))


def test_brier_and_log_loss_match_scikit_learn() -> None:
    from sklearn.metrics import brier_score_loss
    from sklearn.metrics import log_loss as sk_log_loss

    rng = np.random.default_rng(1)
    probabilities = rng.uniform(0.01, 0.99, 2000)
    labels = (rng.random(2000) < probabilities).astype(int)
    assert brier_score(labels, probabilities) == pytest.approx(
        brier_score_loss(labels, probabilities)
    )
    assert log_loss(labels, probabilities) == pytest.approx(sk_log_loss(labels, probabilities))


def test_calibrated_probabilities_look_calibrated() -> None:
    rng = np.random.default_rng(2)
    probabilities = rng.uniform(0.01, 0.99, 50_000)
    labels = (rng.random(50_000) < probabilities).astype(int)
    fit = calibration_slope_intercept(labels, probabilities)
    assert fit.slope == pytest.approx(1.0, abs=0.05)
    assert fit.intercept == pytest.approx(0.0, abs=0.05)
    assert calibration_error(labels, probabilities) < 0.01


def test_overconfident_probabilities_have_a_slope_below_one() -> None:
    rng = np.random.default_rng(3)
    true_log_odds = rng.normal(-2, 1.5, 50_000)
    labels = (rng.random(50_000) < _sigmoid(true_log_odds)).astype(int)
    overconfident = _sigmoid(2 * true_log_odds)  # log-odds doubled
    assert calibration_slope_intercept(labels, overconfident).slope == pytest.approx(0.5, abs=0.05)
    assert calibration_error(labels, overconfident) > 0.02


def test_reliability_table_uses_equal_size_bins() -> None:
    rng = np.random.default_rng(4)
    probabilities = rng.uniform(size=1003)
    labels = (rng.random(1003) < probabilities).astype(int)
    table = reliability_table(labels, probabilities, bins=10)
    assert sum(row.rows for row in table) == 1003
    assert {row.rows for row in table} <= {100, 101}
    means = [row.mean_probability for row in table]
    assert means == sorted(means)


@pytest.mark.parametrize("bad", [1.5, -0.1, float("nan")])
def test_invalid_probabilities_are_refused(bad: float) -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        brier_score([0, 1], [0.5, bad])
